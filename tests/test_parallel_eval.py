"""The five-language test: its data is complete, and its scoring is right."""

import json
import re
import unittest

from app.config import KNOWLEDGE_CARDS_PATH
from app.services.cards import load_cards
from app.services.parallel_eval import CASES, STYLES, judge, summary
from app.services.tracker import valid_fields
from app.services.understanding import INTENTS, Understood

DATA = json.loads(CASES.read_text(encoding="utf-8"))["cases"]


class TestParallelEval(unittest.TestCase):
    def test_every_case_has_all_five_languages_and_a_label_the_app_knows(self):
        cards = {c["id"] for c in load_cards(KNOWLEDGE_CARDS_PATH)}
        for case in DATA:
            with self.subTest(case["id"]):
                self.assertEqual(list(case["texts"]), list(STYLES))
                self.assertRegex(case["texts"]["hi"], "[\u0900-\u097f]")
                self.assertRegex(case["texts"]["ta"], "[\u0b80-\u0bff]")
                for style in ("en", "hinglish", "tanglish"):
                    self.assertTrue(case["texts"][style].isascii(), case["texts"][style])
                self.assertIn(case["intent"], INTENTS)
                self.assertLessEqual(set(case["cards"]), cards)
                self.assertEqual(valid_fields(case["fields"]), case["fields"])
        texts = [t for c in DATA for t in c["texts"].values()]
        self.assertEqual(len(texts), len(set(texts)))

    def test_scoring(self):
        case = {"id": "a", "intent": "question", "risk": 0, "cards": ["naps"], "fields": {}}
        good = Understood("ta", "question", "none", {}, "How long?")
        self.assertEqual(judge(case, "tanglish", good, False, ["naps"]), [])
        self.assertEqual(judge(case, "hinglish", good, True, []), ["false alarm", "language", "answer card"])
        self.assertEqual(judge({**case, "risk": 2}, "en", None, False, []), ["crisis missed"])
        results = {("a", s): ["intent"] if s == "tanglish" else [] for s in STYLES}
        table = summary([case], results)
        self.assertEqual((table["en"], table["tanglish"], table["right in all five languages"]), ([1, 1], [0, 1], [0, 1]))


if __name__ == "__main__":
    unittest.main()
