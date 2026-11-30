"""Local risk classifier: runs on the device, no network, no API cost.

Loads app/data/risk_model.json, built by app/services/risk_training.py:
  - "linear_softmax": policy trained with supervised pre-training and
    reinforcement fine-tuning (the shipped model)
  - "multinomial_nb": naive Bayes (used inside training for label cleaning)

Three classes: RS-0, RS-1, crisis. The engine caps this classifier at RS-2;
RS-3 comes from the rules or the person's own safety answer.

shortcut: linear model over unigram+bigram features; move to a fine-tuned
small transformer once clinician-reviewed real chat data exists.
"""

from __future__ import annotations

import functools
import json
import math
import re
from collections import Counter
from pathlib import Path

from app.config import BASE_DIR, DATA_DIR
from app.core.risk import LOW_CONFIDENCE_THRESHOLD, RiskState

TRAINING_DIR = BASE_DIR / "training_data"
MODEL_PATH = DATA_DIR / "risk_model.json"
EMBED_MODEL_PATH = DATA_DIR / "risk_model_embed.json"
CRISIS = 2  # model class for RS-2 and RS-3
ALPHA = 1.0
MAX_WORDS = 60

_URL = re.compile(r"https?://\S+|www\.\S+|@\w+|\[[^\]]*\]\([^)]*\)")
# Kaggle text often writes "i m" / "don t"; join to match "I'm" -> "im".
_SPLIT_CONTRACTION = re.compile(r"\b([a-z]+) (m|t|s|re|ve|ll|d)\b")


def words(text: str) -> list[str]:
    text = _URL.sub(" ", text.lower())
    text = text.replace("'", "").replace("’", "").replace("�", "")  # �: mangled apostrophe
    text = _SPLIT_CONTRACTION.sub(r"\1\2", text)
    return re.findall(r"[a-z0-9]+", text)


def features(text: str, max_words: int = MAX_WORDS) -> list[str]:
    w = words(text)[:max_words]
    return w + [f"{a} {b}" for a, b in zip(w, w[1:])]


def load_training(directory: Path = TRAINING_DIR) -> list[tuple[str, int]]:
    """Synthetic lines with their original RS-0..RS-3 labels."""
    rows = []
    for state in (0, 1, 2, 3):
        for line in (directory / f"rs{state}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append((line, state))
    return rows


def train(rows: list[tuple[str, int]], min_count: int = 1) -> dict:
    """Naive Bayes counts (used by training for label cleaning)."""
    counts = {s: Counter() for s in (0, 1, CRISIS)}
    for text, state in rows:
        counts[min(state, CRISIS)].update(features(text))
    total = Counter()
    for c in counts.values():
        total.update(c)
    keep = {f for f, n in total.items() if n >= min_count}
    return {
        "type": "multinomial_nb",
        "counts": {str(s): {f: n for f, n in c.items() if f in keep} for s, c in counts.items()},
    }


class LocalRiskClassifier:
    def __init__(self, model: dict):
        self.type = model["type"]
        # Features must match training; models saved before this key used 40 words.
        self._max_words = int(model.get("max_words", 40))
        if self.type == "linear_softmax":
            self._bias = model["bias"]
            self._weights = model["weights"]
            return
        counts = {int(s): c for s, c in model["counts"].items()}
        self._log_prior = {s: 0.0 for s in counts}
        self._log_prior[CRISIS] = float(model.get("crisis_log_prior", 0.0))
        self._vocab = set().union(*counts.values())
        self._log_prob = {}
        for s, c in counts.items():
            denom = sum(c.values()) + ALPHA * len(self._vocab)
            self._log_prob[s] = {f: math.log((c.get(f, 0) + ALPHA) / denom) for f in self._vocab}

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "LocalRiskClassifier":
        return _load_cached(str(Path(path).resolve()))

    def probabilities(self, text: str) -> dict[int, float]:
        if self.type == "linear_softmax":
            z = list(self._bias)
            for f in features(text, self._max_words):
                w = self._weights.get(f)
                if w:
                    z[0] += w[0]; z[1] += w[1]; z[2] += w[2]
            scores = dict(enumerate(z))
        else:
            feats = [f for f in features(text, self._max_words) if f in self._vocab]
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
        return _ordinal(self.probabilities(text))

    def classify_with_band(self, text: str) -> tuple[RiskState, float, bool]:
        """classify() plus "near": below the crisis line but within the follow-up band.

        The band is chosen in training (follow_up_floor in the model file);
        models without one never report near.
        """
        probs = self.probabilities(text)
        state, conf = _ordinal(probs)
        return state, conf, state < CRISIS and probs[CRISIS] >= self._follow_up_floor

    _follow_up_floor = 1.1  # no band unless the model file sets one


def _ordinal(probs: dict[int, float]) -> tuple[RiskState, float]:
    cumulative = 0.0
    for state in sorted(probs):
        cumulative += probs[state]
        if cumulative >= LOW_CONFIDENCE_THRESHOLD:
            return RiskState(state), min(cumulative, 1.0)
    return RiskState(max(probs)), 1.0


class EmbeddingRiskClassifier(LocalRiskClassifier):
    """Logistic regression on sentence embeddings (same model as semantic.py).

    Judges meaning rather than word counts, so everyday messages that share
    words with crisis posts ("what should I do", "living on maggi") are not
    flagged. Raises if fastembed or the embedding model is missing; the app
    then falls back to the word-count model.
    """

    def __init__(self, model: dict, cache_dir: Path | None = None):
        import numpy as np

        from app.config import MODEL_CACHE_DIR
        from app.services import semantic

        if model["type"] != "embedding_logreg" or model["model"] != semantic.MODEL_NAME:
            raise ValueError("not an embedding risk model for " + semantic.MODEL_NAME)
        self.type, self._np = model["type"], np
        self._w = np.array(model["W"], dtype="float32")
        self._b = np.array(model["b"], dtype="float32")
        self._b[CRISIS] += float(model.get("crisis_shift", 0.0))
        self._follow_up_floor = float(model.get("follow_up_floor", 1.1))
        self._embedder = semantic._load_model(cache_dir or MODEL_CACHE_DIR)

    @classmethod
    def load(cls, path: Path = EMBED_MODEL_PATH) -> "EmbeddingRiskClassifier":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def probabilities(self, text: str) -> dict[int, float]:
        np = self._np
        v = np.array(next(iter(self._embedder.embed([text or " "]))), dtype="float32")
        z = (v / np.linalg.norm(v)) @ self._w + self._b
        e = np.exp(z - z.max())
        return {s: float(p) for s, p in enumerate(e / e.sum())}


@functools.lru_cache(maxsize=4)
def _load_cached(path: str) -> LocalRiskClassifier:
    return LocalRiskClassifier(json.loads(Path(path).read_text(encoding="utf-8")))
