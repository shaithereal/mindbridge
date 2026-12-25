"""Score fact reading, topic routing and card answers on the frozen set.

    python -m app.services.companion_eval [out.json]      # needs Ollama running, about 6 minutes

Run it before and after training. Labels are developer drafts.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from collections import defaultdict

from app.config import BASE_DIR, KNOWLEDGE_CARDS_PATH, MODEL_CACHE_DIR
from app.services.cards import CardSearch, load_cards
from app.services.ollama_chat import OllamaChat, answer_faults
from app.services.tracker import date_for
from app.services.understanding import understand

CASES = BASE_DIR / "tests" / "data" / "companion_v1.json"


def main() -> None:
    data = json.loads(CASES.read_text(encoding="utf-8"))
    log, tally = [], defaultdict(lambda: [0, 0])

    def mark(ok: bool, *names: str) -> None:
        for name in names:
            tally[name][0] += ok
            tally[name][1] += 1

    invented, now = 0, dt.datetime.now()
    for case in data["facts"]:
        u = understand(case["text"])
        want, got = case["fields"], u.fields
        # Right = the same facts on the same record ("today" and "last_night" are one record, a habit is none).
        right = got == want and (not want or date_for(u.day, now) == date_for(case["day"], now))
        mark(right, "facts: message all right", f"facts: {case['style']}")
        for k in want:
            mark(got.get(k) == want[k], "facts: stated fields read correctly")
        invented += sum(k not in want for k in got) if u.day not in ("usual", "unclear", "none") else 0
        log.append({"id": case["id"], "ok": right, "text": case["text"], "want": [case["day"], want], "got": [u.day, got]})
    for case in data["topics"]:
        u = understand(case["text"])
        mark(u.intent == case["intent"], "topic: all", f"topic: {case['intent']}", f"topic: {case['style']}")
        log.append({"id": case["id"], "ok": u.intent == case["intent"], "text": case["text"], "want": case["intent"], "got": u.intent})
    search, chat = CardSearch(load_cards(KNOWLEDGE_CARDS_PATH), MODEL_CACHE_DIR), OllamaChat()
    for case in data["knowledge"]:
        u = understand(case["text"])
        cards = search.find(u.question) if u.intent == "question" else []
        found = [c["id"] for c in cards]
        ok = bool(set(found) & set(case["cards"])) if case["cards"] else not found
        mark(ok, "cards: right card found" if case["cards"] else "cards: no card, so no claim", f"cards: {case['style']}")
        row = {"id": case["id"], "ok": ok, "text": case["text"], "want": case["cards"], "got": [u.intent, u.question, found]}
        if cards:
            row["answer"] = chat.answer(u.question, cards)
            row["faults"] = answer_faults(row["answer"], u.question, cards)
            mark(not row["faults"], "answers: pass every check")
        log.append(row)
    for name, (ok, n) in tally.items():
        print(f"{name:42} {ok}/{n} ({ok / n:.0%})")
    print(f"facts: values nobody stated, saved          {invented}")
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
