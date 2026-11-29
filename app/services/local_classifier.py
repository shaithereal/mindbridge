"""Local risk classifier: naive Bayes trained on training_data/rs*.txt.

Runs on the device with no network and no API cost. It plugs into the safety
engine's classifier slot, so it can only raise the state the rules found.

Train (writes app/data/risk_model.json):
    python -m app.services.local_classifier

shortcut: word unigram+bigram naive Bayes on ~800 synthetic lines; move to a
fine-tuned small transformer once clinician-reviewed real data exists.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from app.config import BASE_DIR, DATA_DIR
from app.core.risk import LOW_CONFIDENCE_THRESHOLD, RiskState

TRAINING_DIR = BASE_DIR / "training_data"
MODEL_PATH = DATA_DIR / "risk_model.json"
STATES = (0, 1, 2, 3)
ALPHA = 1.0


def features(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower().replace("'", "").replace("’", ""))
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def load_training(directory: Path = TRAINING_DIR) -> list[tuple[str, int]]:
    rows = []
    for state in STATES:
        for line in (directory / f"rs{state}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append((line, state))
    return rows


def train(rows: list[tuple[str, int]]) -> dict:
    counts = {s: Counter() for s in STATES}
    for text, state in rows:
        counts[state].update(features(text))
    return {
        "type": "multinomial_nb",
        "review_status": "pending_review",
        "examples": Counter(s for _, s in rows),
        "counts": {str(s): dict(c) for s, c in counts.items()},
    }


class LocalRiskClassifier:
    def __init__(self, model: dict):
        counts = {int(s): c for s, c in model["counts"].items()}
        vocab = set().union(*counts.values())
        self._log_prob = {}
        for s, c in counts.items():
            total = sum(c.values()) + ALPHA * len(vocab)
            self._log_prob[s] = {f: math.log((c.get(f, 0) + ALPHA) / total) for f in vocab}

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "LocalRiskClassifier":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def probabilities(self, text: str) -> dict[int, float]:
        feats = [f for f in features(text) if f in self._log_prob[0]]
        # Uniform prior: class balance in synthetic data says nothing about real users.
        scores = {s: sum(lp[f] for f in feats) for s, lp in self._log_prob.items()}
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
        for state in STATES:
            cumulative += probs[state]
            if cumulative >= LOW_CONFIDENCE_THRESHOLD:
                return RiskState(state), min(cumulative, 1.0)
        return RiskState.RS_3, 1.0


def main() -> int:
    rows = load_training()
    model = train(rows)
    MODEL_PATH.write_text(json.dumps(model, sort_keys=True), encoding="utf-8")
    print(f"trained on {len(rows)} examples {dict(model['examples'])} -> {MODEL_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
