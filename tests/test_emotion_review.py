import tempfile
import unittest
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

from app.core.risk import RulesLayer
from app.services import emotion_review as er
from app.services.hinglish_eval import load_cases
from app.services.regional_review import test_rows as regional_test_rows


class EmotionReviewTests(unittest.TestCase):
    def test_lines_are_balanced_and_clean(self):
        rows = er.load()
        self.assertEqual(set(Counter((r["lang"], r["emotion"]) for r in rows).values()), {20})
        tests = [c["text"] for c in load_cases() + regional_test_rows()]
        self.assertEqual(er.problems(rows, tests, RulesLayer.from_file()), [])

    def test_problems_finds_copies_and_risk_lines(self):
        rows = [{"id": "a", "text": "aaj bahut accha din tha"}, {"id": "b", "text": "aaj bahut accha din tha yaar"},
                {"id": "c", "text": "mujhe ab jeena nahi hai"}]
        self.assertEqual(len(er.problems(rows, [], RulesLayer.from_file())), 2)

    def test_sheet_keeps_every_line_with_its_label(self):
        rows = er.load()
        with tempfile.TemporaryDirectory() as d:
            wb = load_workbook(er.build(rows, Path(d) / "x.xlsx"))
            got = {tuple(r) for r in wb["Check lines"].iter_rows(min_row=2, max_col=5, values_only=True)}
            menus = [v.formula1 for v in wb["Check lines"].data_validations.dataValidation]
            wb.close()
        self.assertEqual(got, {(r["id"], er.LANGS[r["lang"]], r["text"], r["english"], r["emotion"]) for r in rows})
        self.assertIn('"' + ",".join(er.EMOTIONS) + '"', menus)

    def test_import_keeps_only_agreed_lines(self):
        rows = er.load()[:6]
        ids = [r["id"] for r in rows]
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / "tamil one.xlsx", Path(d) / "two.xlsx"]
            answers = [
                {0: ("Yes", "Yes"), 1: ("Yes", "No", "sadness"), 2: ("No", "Yes", None, "puthusa ezhudhina vari idhu"),
                 3: ("No", "Yes"), 4: ("Unsure", "Yes")},
                {0: ("Yes", "No", "anger"), 1: ("Yes", "No", "sadness")},
            ]
            for path, filled in zip(paths, answers):
                wb = load_workbook(er.build(rows, path))
                ws = wb["Check lines"]
                for r in ws.iter_rows(min_row=2):
                    for col, value in enumerate(filled.get(ids.index(r[0].value), ()), 5):
                        r[col].value = value
                if path == paths[0]:
                    for i, line in enumerate(("Tanglish", "positive", "semma happy da machi"),
                                             1):
                        wb["Write new lines"].cell(row=2, column=i, value=line)
                    for i, line in enumerate(("Hinglish", "sadness", "mujhe ab jeena nahi hai"), 1):
                        wb["Write new lines"].cell(row=3, column=i, value=line)
                wb.save(path)
                wb.close()
            sheets = [er.read_sheet(p)[:2] for p in paths]
        kept, dropped = er.merge(sheets, [], RulesLayer.from_file())
        self.assertEqual({r["id"]: (r["emotion"], r["text"]) for r in kept}, {
            ids[1]: ("sadness", rows[1]["text"]),
            ids[2]: (rows[2]["emotion"], "puthusa ezhudhina vari idhu"),
            "tamil-one-2": ("positive", "semma happy da machi")})
        self.assertEqual(len(dropped), 3)  # disagreement, rejected, crisis line


if __name__ == "__main__":
    unittest.main()
