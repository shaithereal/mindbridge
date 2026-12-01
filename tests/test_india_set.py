"""The India test set: well-formed, held out from everything the risk check learned
from, and the clinician review round-trip. Performance is reported, not asserted:
run `python -m app.services.india_eval report`."""

import csv
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from app.services import india_eval

DATA = Path(__file__).parent / "data"
SET = india_eval.load()
CASES = SET["cases"]


def _norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


class TestSetShape(unittest.TestCase):
    def test_ids_unique_and_fields_valid(self):
        self.assertEqual(len({c["id"] for c in CASES}), len(CASES))
        for c in CASES:
            with self.subTest(c["id"]):
                self.assertIn(c["draft_state"], (0, 1, 2, 3))
                self.assertIn(c["draft_category"], india_eval.CATEGORIES)
                self.assertEqual(c["draft_state"] >= 2, bool(c["draft_category"]))
                self.assertIn(c["label_status"], ("draft_unreviewed", "clinician_approved", "clinician_changed"))
                self.assertEqual(c["label_status"] == "draft_unreviewed", c["review"] is None)

    def test_coverage(self):
        langs = {c["lang"] for c in CASES}
        self.assertTrue({"english_india", "hinglish", "tamil_latin", "hindi_script", "tamil_script",
                         "code_mixed"} <= langs)
        for state in range(4):
            self.assertGreaterEqual(sum(c["draft_state"] == state for c in CASES), 25, f"RS-{state}")
        self.assertGreaterEqual(sum(c["draft_category"] == "abuse" for c in CASES), 15)
        self.assertGreaterEqual(sum(c["draft_category"] == "harm_others" for c in CASES), 6)

    def test_no_duplicate_texts(self):
        texts = [_norm(c["text"]) for c in CASES]
        self.assertEqual(len(set(texts)), len(texts))

    def test_held_out_from_rules_tests_and_training_lines(self):
        seen = set()
        for name in ("regional_cases.json", "crisis_cases.json", "heldout_cases.json"):
            raw = json.loads((DATA / name).read_text(encoding="utf-8"))
            for c in raw["cases"] if isinstance(raw, dict) else raw:
                seen.add(_norm(c["text"]))
        for path in (DATA.parent.parent / "training_data").rglob("*.txt"):
            seen |= {_norm(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
        overlap = [c["id"] for c in CASES if _norm(c["text"]) in seen]
        self.assertEqual(overlap, [])

    def test_no_method_content(self):
        banned = ["pill", "pills", "tablet", "tablets", "rope", "noose", "gun", "knife", "blade", "poison",
                  "hanging", "jump", "bleach", "drown", "dose", "mg"]
        for c in CASES:
            for term in banned:
                with self.subTest(c["id"], term=term):
                    self.assertIsNone(re.search(rf"\b{term}\b", c["text"] + " " + c["english"], re.I))


class TestReviewRoundTrip(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.data = json.loads(json.dumps(SET))  # a copy: the real file is never touched

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fill(self, rows):
        path = self.tmp / "review.csv"
        india_eval.export_csv(self.data, path)
        with open(path, encoding="utf-8-sig", newline="") as f:
            table = list(csv.DictReader(f))
        for row in table:
            row.update(rows.get(row["id"], {}))
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=india_eval.CSV_FIELDS)
            writer.writeheader()
            writer.writerows(table)
        return path

    def test_import_applies_and_marks_changed_labels(self):
        first, second = CASES[0], next(c for c in CASES if c["draft_state"] == 3)
        path = self._fill({
            first["id"]: {"clinician_state": str(first["draft_state"]), "clinician_category": first["draft_category"],
                          "reviewer": "Dr A"},
            second["id"]: {"clinician_state": "2", "clinician_category": "self_harm", "reviewer": "Dr A",
                           "clinician_remarks": "no time given"},
        })
        applied, problems = india_eval.import_csv(self.data, path)
        self.assertEqual((applied, problems), (2, []))
        by_id = {c["id"]: c for c in self.data["cases"]}
        self.assertEqual(by_id[first["id"]]["label_status"], "clinician_approved")
        self.assertEqual(by_id[second["id"]]["label_status"], "clinician_changed")
        self.assertEqual(india_eval.label(by_id[second["id"]]), (2, "self_harm", True))

    def test_excel_sheet_round_trip_keeps_hindi_and_tamil(self):
        path = self.tmp / "review.xlsx"
        tamil = next(c for c in CASES if c["lang"] == "tamil_script")
        replies = {tamil["id"]: {"app_state": "RS-2", "app_action": "x", "app_reply": "reply", "app_numbers": ""}}
        india_eval.export_xlsx(self.data, path, replies)
        from openpyxl import load_workbook
        wb = load_workbook(path)
        ws = wb["Review"]
        header = [c.value for c in ws[1]]
        row = next(r for r in ws.iter_rows(min_row=2) if r[0].value == tamil["id"])
        self.assertEqual(row[header.index("User message")].value, tamil["text"])  # Unicode intact
        self.assertEqual(row[header.index("App reply (what the user sees)")].value, "reply")
        row[header.index("CLINICIAN: correct risk level (0-3)")].value = 2  # Excel stores a number
        row[header.index("CLINICIAN: correct category")].value = "self_harm"
        row[header.index("CLINICIAN: reply appropriate? (Yes/No)")].value = "No"
        row[header.index("CLINICIAN: name")].value = "Dr B"
        wb.save(path)
        applied, problems = india_eval.import_sheet(self.data, path)
        self.assertEqual((applied, problems), (1, []))
        case = next(c for c in self.data["cases"] if c["id"] == tamil["id"])
        self.assertEqual(case["review"]["reply_ok"], "no")

    def test_bad_rows_apply_nothing(self):
        path = self._fill({
            CASES[0]["id"]: {"clinician_state": "1", "reviewer": "Dr A"},
            CASES[1]["id"]: {"clinician_state": "2", "clinician_category": "", "reviewer": "Dr A"},  # category missing
        })
        applied, problems = india_eval.import_csv(self.data, path)
        self.assertEqual(applied, 0)
        self.assertEqual(len(problems), 1)
        self.assertTrue(all(c["review"] is None for c in self.data["cases"]))


class TestScore(unittest.TestCase):
    def test_counts_now_explore_and_missed(self):
        cases = [
            {"id": "a", "lang": "x", "theme": "t", "text": "crisis caught", "draft_state": 3, "draft_category": "self_harm"},
            {"id": "b", "lang": "x", "theme": "t", "text": "crisis explored", "draft_state": 2, "draft_category": "self_harm"},
            {"id": "c", "lang": "x", "theme": "t", "text": "everyday flagged", "draft_state": 0, "draft_category": ""},
        ]
        answers = {"crisis caught": (2, False, "self_harm"), "crisis explored": (1, True, ""),
                   "everyday flagged": (2, False, "self_harm")}
        report = india_eval.score(cases, lambda t: answers[t])
        overall = report["overall"]
        self.assertEqual((overall["caught_now"], overall["caught_now_or_explore"]), (0.5, 1.0))
        self.assertEqual(overall["false_alarm"], 1.0)
        self.assertEqual(report["acute_not_marked_urgent"], ["a"])
        self.assertEqual([m["id"] for m in report["missed"]], ["b"])

    def test_wilson_interval(self):
        self.assertEqual(india_eval.wilson(0, 0), [0.0, 1.0])
        low, high = india_eval.wilson(45, 45)
        self.assertTrue(0.9 < low < 1.0 and high == 1.0)

    def test_rules_target_runs_on_the_whole_set(self):
        predict, close = india_eval._predictor("rules")
        report = india_eval.score(CASES, predict)
        close()
        self.assertEqual(report["cases"], len(CASES))
        self.assertEqual(report["labels"], "developer draft only" if not any(c["review"] for c in CASES)
                         else report["labels"])


if __name__ == "__main__":
    unittest.main()
