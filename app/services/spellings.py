"""Respell a Tanglish, Hinglish or English message the way people really type it. For training data and tests; not used by the app.

    python -m app.services.spellings "enakku romba kashtama irukku"     # five respellings

training_data/spellings.json: word -> its spellings and how many real comments use each (Tanglish-Corpus-185k, CC BY 4.0; Hinglish chat,
YouTube and SentiMix sets). Spellings that are also another word were left out ("ennai" -> "enna" is also "what").
Give serious and calm lines the same treatment: if only one kind is messy, a model learns "messy = safe". Pending native-speaker review.
"""

from __future__ import annotations

import json
import random
import re
import sys

from app.config import BASE_DIR

SPELLINGS = json.loads((BASE_DIR / "training_data" / "spellings.json").read_text(encoding="utf-8"))
_FAMILY = {word: family for family in SPELLINGS.values() for word in family}


def respell(text: str, rng: random.Random, share: float = 0.7) -> str:
    """About `share` of the known words get another real spelling, common ones more often. Unknown words stay."""
    def swap(m: re.Match) -> str:
        family = _FAMILY.get(m[0].lower())
        others = {w: n for w, n in (family or {}).items() if w != m[0].lower()}
        return rng.choices(list(others), list(others.values()))[0] if others and rng.random() < share else m[0]
    return re.sub(r"[A-Za-z0-9]+", swap, text)


if __name__ == "__main__":
    for seed in range(5):
        print(respell(" ".join(sys.argv[1:]), random.Random(seed)))
