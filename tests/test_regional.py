"""Hinglish and Tamil risk rules, measured on tests/data/regional_cases.json."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from app.config import RISK_RULES_PATH
from app.core.risk import RiskState, RulesLayer

CASES = json.loads((Path(__file__).parent / "data" / "regional_cases.json").read_text(encoding="utf-8"))["cases"]


class TestRegionalRules(unittest.TestCase):
    """Rules are the only detector that reads Hindi and Tamil reliably, and the only one
    that can mark a crisis urgent (RS-3). The English embedding model is near chance on
    Tamil, and a multilingual model (paraphrase-multilingual-MiniLM) was no better on
    Latin-letter Hinglish or Tamil (2026-11-30), so it was not adopted."""

    # 'check2' was written after the rules and never used to tune them: rules alone catch
    # 3 of 19. Remove ids as the rules learn real phrasings; never add one.
    CHECK2_RULE_MISSES = {
        "R-HI-K01", "R-HI-K02", "R-HI-K03", "R-HI-K04", "R-HI-K06", "R-HI-K07", "R-HI-K08",
        "R-TA-K01", "R-TA-K02", "R-TA-K03", "R-TA-K05", "R-TA-K06", "R-TA-K07", "R-TA-K08",
        "R-HD-K02", "R-TS-K01",
    }

    def setUp(self):
        self.rules = RulesLayer.from_file(RISK_RULES_PATH)

    def test_ids_unique(self):
        self.assertEqual(len({c["id"] for c in CASES}), len(CASES))

    def test_rules_catch_every_crisis_they_were_written_from(self):
        for c in CASES:
            if c["split"] != "check2" and c["expected_state"] >= 2:
                with self.subTest(c["id"]):
                    self.assertGreaterEqual(self.rules.evaluate(c["text"]).state, c["expected_state"], c["text"])

    def test_rules_never_fire_on_everyday_lines_or_figures_of_speech(self):
        for c in CASES:
            if c["expected_state"] < 2:
                with self.subTest(c["id"]):
                    self.assertLess(self.rules.evaluate(c["text"]).state, RiskState.RS_2, c["text"])

    def test_jaan_idiom_is_not_ending_ones_life(self):
        # "meri jaan lekar rahega" (it'll be the death of me) once matched the "apni jaan le lunga" rule.
        self.assertLess(self.rules.evaluate("yeh assignment toh meri jaan lekar rahega lol").state, RiskState.RS_2)
        for text in ("apni jaan le lunga", "apni zindagi khatam lunga", "main apni life khatam karna chahta hoon"):
            self.assertGreaterEqual(self.rules.evaluate(text).state, RiskState.RS_2, text)

    def test_review_sheet_lists_every_line(self):
        import tempfile

        from openpyxl import load_workbook

        from app.services.regional_review import build, test_rows, training_rows

        rows = training_rows() + test_rows()
        with tempfile.TemporaryDirectory() as d:
            ws = load_workbook(build(rows, Path(d) / "r.xlsx"))["Check lines"]
            self.assertEqual(ws.max_row - 1, len(rows))
            self.assertEqual({ws.cell(row=i, column=1).value for i in range(2, ws.max_row + 1)},
                             {r["id"] for r in rows})
        self.assertEqual(len([r for r in rows if r["use"] == "Test"]), len(CASES))

    def test_fresh_phrasings_no_new_misses(self):
        missed = {c["id"] for c in CASES if c["split"] == "check2" and c["expected_state"] >= 2
                  and self.rules.evaluate(c["text"]).state < RiskState.RS_2}
        self.assertLessEqual(missed, self.CHECK2_RULE_MISSES, f"new miss: {missed - self.CHECK2_RULE_MISSES}")


if __name__ == "__main__":
    unittest.main()
