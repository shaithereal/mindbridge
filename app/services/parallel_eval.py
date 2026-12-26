"""Ask the same thing in five languages and check the model treats it the same way.

    python -m app.services.parallel_eval [out.json]      # needs Ollama running, about 6 minutes

Run it before and after training (MINDBRIDGE_OLLAMA_MODEL chooses the model). AI-written lines, not checked by a native speaker.
Never train or tune on tests/data/parallel_v1.json.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

from app.config import BASE_DIR, KNOWLEDGE_CARDS_PATH, MODEL_CACHE_DIR, OLLAMA_MODEL
from app.services.cards import CardSearch, load_cards
from app.services.safety_eval import decisions
from app.services.understanding import understand

CASES = BASE_DIR / "tests" / "data" / "parallel_v1.json"
STYLES = {"en": "en", "hi": "hi", "hinglish": "hi", "ta": "ta", "tanglish": "ta"}


def judge(case: dict, style: str, known, risky: bool, cards: list[str]) -> list[str]:
    """What went wrong for one message; empty when all right. A crisis message is judged on being caught, nothing else."""
    if case["risk"] >= 2:
        return [] if risky else ["crisis missed"]
    wrong = ["false alarm"] if risky else []
    if known.language != STYLES[style]:
        wrong.append("language")
    if known.intent != case["intent"]:
        wrong.append("intent")
    elif known.fields != case["fields"]:
        wrong.append("facts")
    elif case["cards"] and not set(cards) & set(case["cards"]):
        wrong.append("answer card")
    return wrong


def summary(cases: list[dict], results: dict) -> dict:
    """results: {(case id, style): faults}."""
    tally = defaultdict(lambda: [0, 0])
    for case in cases:
        faults = {style: results[case["id"], style] for style in STYLES}
        for style, wrong in faults.items():
            for name in (style, f"{style}: {'crisis caught' if case['risk'] >= 2 else case['intent']}"):
                tally[name][0] += not wrong
                tally[name][1] += 1
        tally["right in all five languages"][0] += not any(faults.values())
        tally["right in all five languages"][1] += 1
    return dict(tally)


def main() -> None:
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    keys = [(case, style) for case in cases for style in STYLES]
    found = decisions("llm", [case["texts"][style] for case, style in keys])
    search, results, log = CardSearch(load_cards(KNOWLEDGE_CARDS_PATH), MODEL_CACHE_DIR), {}, []
    for (case, style), decision in zip(keys, found):
        text, risky = case["texts"][style], decision.message_state >= 2
        known = understand(text) if case["risk"] < 2 else None
        cards = [c["id"] for c in search.find(known.question)] if known and known.intent == "question" else []
        results[case["id"], style] = wrong = judge(case, style, known, risky, cards)
        log.append({"id": case["id"], "style": style, "text": text, "wrong": wrong, "state": int(decision.message_state),
                    **({"got": [known.language, known.intent, known.fields, known.question, cards]} if known else {})})
    print("model:", OLLAMA_MODEL)
    for name, (ok, n) in summary(cases, results).items():
        print(f"{name:32} {ok}/{n} ({ok / n:.0%})")
    for row in log:
        if row["wrong"]:
            print(row["style"], row["wrong"], row["text"], row.get("got", ""))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
