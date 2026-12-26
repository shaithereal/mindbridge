"""Fact cards: the only source for what MindBridge says about sleep and habits. Found by meaning."""

from __future__ import annotations

import json
import re
import logging
from pathlib import Path

from app.services.semantic import _load_model

log = logging.getLogger("mindbridge.cards")

MIN_SCORE = 0.79  # below this no card fits, and MindBridge says it doesn't know
# Food and drink no card covers: "milk before bed" matched the alcohol card, and the model then answered from memory.
_NO_CARD = re.compile(r"\b(?:milk|water|juice|honey|turmeric|haldi|bananas?)\b", re.I)
_HAS_CARD = re.compile(r"\b(?:coffee|tea|caffeine|decaf|alcohol|wine|beer|bath|shower)\b", re.I)
REQUIRED = {"id", "questions", "fact", "limits", "source", "checked", "status"}


def load_cards(path: Path) -> list[dict]:
    cards = json.loads(Path(path).read_text(encoding="utf-8"))["cards"]
    for card in cards:
        if set(card) != REQUIRED or not card["questions"] or not card["source"].startswith("https://"):
            raise ValueError(f"bad card: {card.get('id')}")
    if len({c["id"] for c in cards}) != len(cards):
        raise ValueError("two cards share an id")
    return cards


class CardSearch:
    def __init__(self, cards: list[dict], cache_dir: Path):
        self.cards, self.available = cards, False
        try:
            import numpy as np

            self._np, self._model = np, _load_model(cache_dir)
            self._owner = [i for i, c in enumerate(cards) for _ in c["questions"]]
            self._vectors = self._embed([q for c in cards for q in c["questions"]])
            self.available = True
        except Exception as exc:
            log.warning("card search unavailable (%s)", type(exc).__name__)

    def _embed(self, texts: list[str]):
        v = self._np.array(list(self._model.embed(texts)), dtype="float32")
        return v / self._np.linalg.norm(v, axis=1, keepdims=True)

    def scores(self, question: str) -> list[tuple[float, dict]]:
        if not self.available:
            return []
        best: dict[int, float] = {}
        for i, s in zip(self._owner, self._vectors @ self._embed([question])[0]):
            best[i] = max(best.get(i, -1.0), float(s))
        return [(s, self.cards[i]) for i, s in sorted(best.items(), key=lambda kv: -kv[1])]

    def find(self, question: str, limit: int = 3) -> list[dict]:
        """Cards near the best match only, so an unrelated third card cannot leak into the answer."""
        if _NO_CARD.search(question) and not _HAS_CARD.search(question):
            return []
        top = self.scores(question)[:limit]
        return [c for s, c in top if s >= MIN_SCORE and s >= top[0][0] - 0.06]
