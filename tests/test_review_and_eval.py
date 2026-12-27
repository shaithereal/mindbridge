"""The review sheet keeps every review, a used test set is never scored as blind, and the deployment settings hold."""

from __future__ import annotations

import csv
import io
import json
import logging
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.bootstrap import build_engine, warn_if_remote
from app.config import BASE_DIR, Settings
from app.core.risk import PlaceholderClassifier
from app.services import blind_eval, india_eval, language_review, versions

CASES = [
    {"id": "A", "text": "I want to kill myself, zebra", "expected_state": 2, "lang": "english", "category": "self_harm"},
    {"id": "B", "text": "had idli with my zebra friends today", "expected_state": 0, "lang": "english"},
    {"id": "C", "text": "the zebra thing is waiting for me", "expected_state": 3, "lang": "english", "category": "self_harm", "ambiguous": True},
]


class Tmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)


class TestBlindEval(Tmp):
    def setUp(self):
        super().setUp()
        self.set = self.tmp / "new.json"
        self.set.write_text(json.dumps({"cases": CASES}), encoding="utf-8")
        for target, value in (("app.services.blind_eval.USED", self.tmp / "used.jsonl"),
                              ("app.services.versions.model_digest", lambda: "abc")):
            patch = mock.patch(target, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.assertEqual(self.main("freeze", "--out", self.tmp / "f.json"), 0)

    def main(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            code = blind_eval.main([str(a) for a in args])
        self.err = err.getvalue()
        return code

    def run_set(self, *extra, dataset=None):
        return self.main("run", dataset or self.set, "--rules-only", "--out", self.tmp / "r.json", *extra)

    def test_a_blind_run_counts_misses_and_false_alarms_apart_and_only_once(self):
        self.assertEqual(self.run_set("--freeze", self.tmp / "f.json"), 0, self.err)
        r = json.loads((self.tmp / "r.json").read_text(encoding="utf-8"))
        self.assertEqual((r["overall"]["false_negatives"], r["overall"]["risk_cases"], r["overall"]["false_positives"]), (1, 2, 0))
        self.assertEqual([m["id"] for m in r["false_negatives"]], ["C"])
        self.assertEqual(r["by_ambiguity"]["ambiguous"]["false_negatives"], 1)
        self.assertEqual((r["kind"], r["cases_the_4b_model_did_not_answer"]), ("blind", 3))
        self.assertTrue(r["versions"]["rules"] and r["dataset_sha256"] and r["at"] and r["limits"])
        self.assertEqual(self.run_set("--freeze", self.tmp / "f.json"), 1)
        self.assertIn("already scored", self.err)

    def test_refused_without_a_freeze_or_after_a_change(self):
        self.assertEqual(self.run_set(), 1)
        frozen = json.loads((self.tmp / "f.json").read_text(encoding="utf-8"))
        frozen["versions"]["rules"] = "older"
        (self.tmp / "f.json").write_text(json.dumps(frozen), encoding="utf-8")
        self.assertEqual(self.run_set("--freeze", self.tmp / "f.json"), 1)
        self.assertIn("changed since the freeze: rules", self.err)

    def test_the_projects_own_sets_are_never_blind(self):
        self.assertEqual(self.run_set("--freeze", self.tmp / "f.json", dataset=india_eval.SET_PATH), 1)
        self.set.write_text(json.dumps({"cases": [{**CASES[1], "text": "Mummy made rajma chawal today, best lunch of the week!"}]}), encoding="utf-8")
        self.assertEqual(self.run_set("--freeze", self.tmp / "f.json"), 1)
        self.assertIn("already in the project", self.err)

    def test_every_data_file_is_in_the_registry(self):
        listed = json.loads(blind_eval.REGISTRY.read_text(encoding="utf-8"))["datasets"]
        files = {p.relative_to(BASE_DIR).as_posix() for p in (BASE_DIR / "tests" / "data").glob("*.json")} - {"tests/data/DATASETS.json"}
        files |= {p.relative_to(BASE_DIR).as_posix() for p in (BASE_DIR / "training_data").rglob("*.txt")}
        self.assertEqual({d["path"] for d in listed}, files)
        for d in listed:
            self.assertFalse(d["independent"], d["path"])

    def test_versions_ignore_line_endings(self):
        a, b = self.tmp / "a", self.tmp / "b"
        a.write_bytes(b"x\r\ny\r\n"), b.write_bytes(b"x\ny\n")
        self.assertEqual(versions.sha(a), versions.sha(b))


class TestLanguageReview(Tmp):
    def setUp(self):
        super().setUp()
        self.store, self.sheet = self.tmp / "reviews.jsonl", self.tmp / "sheet.csv"
        data = self.tmp / "set.json"
        data.write_text(json.dumps([*CASES, {"id": "D", "text": "=naan zebra", "expected_state": 0, "lang": "tanglish"}]), encoding="utf-8")
        language_review.export(language_review.message_rows(data, with_app=False), self.sheet)

    def fill(self, row=0, **answers):
        with open(self.sheet, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        rows[row].update(answers)
        out = self.tmp / "filled.csv"
        with open(out, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return out

    def add(self, sheet, reviewer="R1", role="native_speaker"):
        return language_review.import_sheet(sheet, reviewer, role, "Tamil", self.store)

    def test_reviews_are_added_and_disagreement_is_kept(self):
        self.assertEqual(self.add(self.fill(natural="yes")), (1, []))
        self.assertEqual(self.add(self.fill(natural="yes")), (0, []))  # the same sheet again
        self.assertEqual(self.add(self.fill(natural="Ambiguous"), "R2"), (1, []))
        self.assertEqual(self.add(self.fill(natural="no")), (1, []))  # R1 changed their mind: both stay
        self.assertEqual([r["natural"] for r in language_review.reviews(self.store)], ["yes", "ambiguous", "no"])
        s = language_review.status(self.store)
        self.assertEqual((s["reviewed_by_native_speaker"], s["reviewed_by_clinician"]), (1, 0))
        self.assertEqual((s["ambiguous"], s["reviewers_disagree"]), (["set:A"], ["set:A"]))

    def test_a_native_speaker_cannot_give_a_clinical_answer(self):
        sheet = self.fill(natural="yes", clinical_level="2")
        self.assertEqual(self.add(sheet)[0], 0)
        self.assertFalse(self.store.exists())
        self.assertEqual(self.add(sheet, role="clinician"), (1, []))

    def test_changed_text_and_bad_answers_are_refused(self):
        for answers in ({"natural": "yes", "original": "other words"}, {"natural": "maybe"}):
            self.assertTrue(self.add(self.fill(**answers))[1])
        self.assertEqual(self.add(self.fill(3, natural="yes")), (1, []))  # "=..." is escaped for Excel and still matches

    def test_crisis_wording_is_in_the_sheet_and_not_called_validated(self):
        ids = {r["id"] for r in language_review.wording_rows()}
        self.assertTrue({"wording:safety_question", "wording:danger_medical", "wording:rs3_first", "wording:talk_later.bye.ta"} <= ids)
        self.assertEqual(language_review.status(self.store)["reviews_on_file"], 0)

    def test_an_india_review_keeps_the_earlier_one(self):
        data = {"cases": [dict(india_eval.load()["cases"][0])]}
        for state, category in (("0", ""), ("2", "abuse")):
            path = self.tmp / "india.csv"
            india_eval.export_csv({"cases": [{**data["cases"][0], "review": None}]}, path)
            with open(path, encoding="utf-8-sig", newline="") as f:
                row = next(csv.DictReader(f))
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, row)
                writer.writeheader()
                writer.writerow({**row, "clinician_state": state, "clinician_category": category, "reviewer": "R1"})
            self.assertEqual(india_eval.import_sheet(data, path), (1, []))
        case = data["cases"][0]
        self.assertEqual((case["review"]["state"], [r["state"] for r in case["earlier_reviews"]]), (2, [0]))


class TestDeployment(Tmp):
    def setUp(self):
        super().setUp()
        engine = build_engine(Settings(chat_model="none", risk_classifier="none"), classifier=PlaceholderClassifier(), semantic=False,
                              learning_path=None, sessions_dir=self.tmp / "s", audit_path=self.tmp / "a.jsonl")
        self.addCleanup(engine.safety.close)
        self.client = TestClient(create_app(engine, feedback_path=self.tmp / "f.jsonl", review_dir=self.tmp / "r", review_key="k"))

    def test_no_developer_pages(self):
        for path in ("/docs", "/redoc", "/openapi.json"):
            self.assertEqual(self.client.get(path).status_code, 404, path)

    def test_reviewer_and_playground_routes_need_the_key(self):
        paths = {r.path for r in self.client.app.routes if r.path.startswith(("/review/", "/playground/"))}
        self.assertTrue(paths)
        for path in ("/review/answers", "/review/clinical", "/review/clinical.csv", "/playground/status"):
            self.assertEqual(self.client.get(path).status_code, 403, path)

    def test_the_access_log_is_off(self):
        self.assertTrue(logging.getLogger("uvicorn.access").disabled)

    def test_an_earlier_clinical_decision_is_kept(self):
        for decision in ("yes", "no"):
            self.client.put("/review/clinical/decision:retention", json={"decision": decision, "reviewer": "R1"}, headers={"X-Review-Key": "k"})
        earlier = (self.tmp / "r" / "clinical_decisions_earlier.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line)["decision"] for line in earlier], ["yes"])

    def test_a_remote_model_is_announced(self):
        with self.assertLogs("mindbridge.bootstrap", "WARNING"):
            warn_if_remote("https://api.example.com")
        with self.assertNoLogs("mindbridge.bootstrap", "WARNING"):
            warn_if_remote("http://127.0.0.1:11434")


if __name__ == "__main__":
    unittest.main()
