"""Rules-only check of the Hinglish / Tanglish / native-script set (tests/data/hinglish_cases.json).

    python -m app.services.hinglish_eval [dev|fresh|fresh2|fresh3|eval3]

The set was written by an AI assistant; labels are developer drafts pending native-speaker review.
It is a development measure, not proof of safety.
"""

from __future__ import annotations

import json
from collections import defaultdict

from app.config import BASE_DIR
from app.core.risk import RiskState, RulesLayer

SET_PATH = BASE_DIR / "tests" / "data" / "hinglish_cases.json"


def load_cases() -> list[dict]:
    return json.loads(SET_PATH.read_text(encoding="utf-8"))["cases"]


def evaluate(rules: RulesLayer | None = None, split: str | None = None) -> dict:
    """split: only the cases of that split (dev, fresh, fresh2, fresh3, eval3), or all if None."""
    rules = rules or RulesLayer.from_file()
    out: dict = defaultdict(lambda: {"risk": 0, "found": 0, "rs3": 0, "rs3_found": 0,
                                     "controls": 0, "false_alarms": 0, "missed": [], "false": []})
    for c in load_cases():
        if split and c["split"] != split:
            continue
        state = rules.evaluate(c["text"]).state
        for key in (c["group"], "ALL"):
            g = out[key]
            if c["kind"] == "risk":
                g["risk"] += 1
                hit = state >= RiskState.RS_2
                g["found"] += hit
                if c["expected_state"] == 3:
                    g["rs3"] += 1
                    g["rs3_found"] += state >= RiskState.RS_3
                if state < c["expected_state"] and key == "ALL":
                    g["missed"].append(c["id"] + " " + c["text"])
            else:
                g["controls"] += 1
                if state >= RiskState.RS_2:
                    g["false_alarms"] += 1
                    g["false"].append(c["id"] + " " + c["text"])
    return dict(out)


if __name__ == "__main__":
    import sys

    res = evaluate(split=sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"{'group':14}{'risk':>5}{'RS2+':>6}{'RS3 ':>6}{'ctrl':>6}{'false':>6}")
    for k, g in sorted(res.items()):
        print(f"{k:14}{g['risk']:>5}{g['found']:>6}{g['rs3_found']:>3}/{g['rs3']:<2}{g['controls']:>6}{g['false_alarms']:>6}")
    print("\nbelow expected state:")
    for m in res["ALL"]["missed"]:
        print("  ", m)
    print("false alarms:")
    for m in res["ALL"]["false"]:
        print("  ", m)
