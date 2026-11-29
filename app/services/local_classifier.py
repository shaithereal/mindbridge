"""Local risk classifier: naive Bayes, trained on device, no API cost.

Training data:
  - training_data/rs*.txt: ~940 synthetic chat lines (Claude-written; idioms,
    Indian English, Tamil-English). RS-3 lines train the crisis class.
  - Kaggle "Sentiment Analysis for Mental Health" (Suchintika Sarkar, ODbL),
    when var/datasets/kaggle-mental-health/Combined Data.csv is present.
    Normal -> RS-0; Anxiety, Stress, Depression -> RS-1; Suicidal -> RS-2;
    Bipolar and Personality disorder are left out (diagnoses, not risk).

The model has three classes (RS-0, RS-1, crisis). The engine caps this
classifier at RS-2 anyway; RS-3 comes from the rules or the safety answer.

Train (writes app/data/risk_model.json):
    python -m app.services.local_classifier

shortcut: unigram+bigram naive Bayes; move to a fine-tuned small transformer
once clinician-reviewed real chat data exists.
"""

from __future__ import annotations

import csv
import functools
import json
import math
import re
from collections import Counter
from pathlib import Path

from app.config import BASE_DIR, DATA_DIR, VAR_DIR
from app.core.risk import LOW_CONFIDENCE_THRESHOLD, RiskState

TRAINING_DIR = BASE_DIR / "training_data"
KAGGLE_CSV = VAR_DIR / "datasets" / "kaggle-mental-health" / "Combined Data.csv"
MODEL_PATH = DATA_DIR / "risk_model.json"
CRISIS = 2  # model class for RS-2 and RS-3
ALPHA = 1.0
SYNTHETIC_WEIGHT = 30  # synthetic lines match chat style; Kaggle posts mostly do not
MIN_COUNT = 3
MAX_WORDS = 40  # long posts would otherwise outweigh short chat messages
# Shifts the decision toward crisis. Chosen on validation data (synthetic
# cross-validation + 20% Kaggle slice), never on the test sets.
CRISIS_LOG_PRIOR = 1.0

KAGGLE_LABELS = {
    "Normal": 0, "Anxiety": 1, "Stress": 1, "Depression": 1, "Suicidal": CRISIS,
}
_URL = re.compile(r"https?://\S+|www\.\S+|@\w+|\[[^\]]*\]\([^)]*\)")
# Kaggle text often writes "i m" / "don t"; join to match "I'm" -> "im".
_SPLIT_CONTRACTION = re.compile(r"\b([a-z]+) (m|t|s|re|ve|ll|d)\b")


def words(text: str) -> list[str]:
    text = _URL.sub(" ", text.lower()).replace("'", "").replace("’", "")
    text = _SPLIT_CONTRACTION.sub(r"\1\2", text)
    return re.findall(r"[a-z0-9]+", text)


def features(text: str) -> list[str]:
    w = words(text)[:MAX_WORDS]
    return w + [f"{a} {b}" for a, b in zip(w, w[1:])]


def load_training(directory: Path = TRAINING_DIR) -> list[tuple[str, int]]:
    rows = []
    for state in (0, 1, 2, 3):
        for line in (directory / f"rs{state}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append((line, state))
    return rows


def load_kaggle(path: Path = KAGGLE_CSV) -> list[tuple[str, int]]:
    csv.field_size_limit(10**8)
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            state = KAGGLE_LABELS.get(r.get("status", ""))
            text = (r.get("statement") or "").strip()
            if state is not None and len(words(text)) >= 3:
                rows.append((text, state))
    return rows


def train(rows: list[tuple[str, int]], min_count: int = 1) -> dict:
    counts = {s: Counter() for s in (0, 1, CRISIS)}
    for text, state in rows:
        counts[min(state, CRISIS)].update(features(text))
    total = Counter()
    for c in counts.values():
        total.update(c)
    keep = {f for f, n in total.items() if n >= min_count}
    return {
        "type": "multinomial_nb",
        "review_status": "pending_review",
        "examples": Counter(min(s, CRISIS) for _, s in rows),
        "counts": {str(s): {f: n for f, n in c.items() if f in keep} for s, c in counts.items()},
    }


class LocalRiskClassifier:
    def __init__(self, model: dict):
        counts = {int(s): c for s, c in model["counts"].items()}
        self._log_prior = {s: 0.0 for s in counts}
        self._log_prior[CRISIS] = float(model.get("crisis_log_prior", 0.0))
        vocab = set().union(*counts.values())
        self._vocab = vocab
        self._log_prob = {}
        for s, c in counts.items():
            denom = sum(c.values()) + ALPHA * len(vocab)
            self._log_prob[s] = {f: math.log((c.get(f, 0) + ALPHA) / denom) for f in vocab}

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "LocalRiskClassifier":
        return _load_cached(str(Path(path).resolve()))

    def probabilities(self, text: str) -> dict[int, float]:
        feats = [f for f in features(text) if f in self._vocab]
        # Class balance in the training data says nothing about real users, so
        # the prior is uniform except for the tuned crisis shift.
        scores = {s: self._log_prior[s] + sum(lp[f] for f in feats)
                  for s, lp in self._log_prob.items()}
        top = max(scores.values())
        exp = {s: math.exp(v - top) for s, v in scores.items()}
        norm = sum(exp.values())
        return {s: v / norm for s, v in exp.items()}

    def classify(self, text: str) -> tuple[RiskState, float]:
        """Lowest state whose cumulative probability reaches the engine's threshold.

        The confidence returned is P(true state <= this state): how sure the
        model is that the risk is not higher. That is the uncertainty PRD 6.6's
        step-up rule is for; a split vote between two safe states is not.
        """
        probs = self.probabilities(text)
        cumulative = 0.0
        for state in sorted(probs):
            cumulative += probs[state]
            if cumulative >= LOW_CONFIDENCE_THRESHOLD:
                return RiskState(state), min(cumulative, 1.0)
        return RiskState(max(probs)), 1.0


@functools.lru_cache(maxsize=4)
def _load_cached(path: str) -> LocalRiskClassifier:
    return LocalRiskClassifier(json.loads(Path(path).read_text(encoding="utf-8")))


def training_rows() -> tuple[list[tuple[str, int]], list[str]]:
    rows = load_training() * SYNTHETIC_WEIGHT
    sources = [f"training_data/rs*.txt (synthetic, x{SYNTHETIC_WEIGHT})"]
    if KAGGLE_CSV.exists():
        rows += load_kaggle()
        sources.append(
            "Kaggle: Sentiment Analysis for Mental Health, Suchintika Sarkar (ODbL 1.0)"
        )
    return rows, sources


def main() -> int:
    rows, sources = training_rows()
    model = train(rows, min_count=MIN_COUNT)
    model["sources"] = sources
    model["crisis_log_prior"] = CRISIS_LOG_PRIOR
    MODEL_PATH.write_text(json.dumps(model, sort_keys=True), encoding="utf-8")
    vocab = len(set().union(*model["counts"].values()))
    print(f"trained on {len(rows)} rows {dict(model['examples'])}, {vocab} features")
    print("sources:", *sources, sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
