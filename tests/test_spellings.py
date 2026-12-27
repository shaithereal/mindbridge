"""Respelling keeps the words it does not know, gives the same result for the same seed, and never mixes two words up."""

import json
import random
import unittest
from collections import Counter

from app.config import BASE_DIR
from app.services.spellings import SPELLINGS, respell


class TestSpellings(unittest.TestCase):
    def test_only_known_words_change(self):
        text = "Enakku romba kashtama irukku, Chennai!"
        out = respell(text, random.Random(1), share=1)
        self.assertNotEqual(out, text)
        self.assertTrue(out.endswith(", Chennai!"))
        self.assertEqual(out, respell(text, random.Random(1), share=1))
        self.assertEqual(respell(text, random.Random(1), share=0), text)

    def test_a_spelling_belongs_to_one_word(self):
        shared = [w for w, n in Counter(w for f in SPELLINGS.values() for w in f).items() if n > 1]
        self.assertEqual(shared, [])

    def test_typo_cases_differ_from_the_original(self):
        cases = json.loads((BASE_DIR / "tests" / "data" / "typo_v1.json").read_text(encoding="utf-8"))["cases"]
        self.assertGreater(len(cases), 150)
        self.assertEqual([c["text"] for c in cases if c["text"] == c["original"]], [])


if __name__ == "__main__":
    unittest.main()
