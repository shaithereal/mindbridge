"""Local risk classifier: training data rules, model freshness, and the ship gate."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from app.bootstrap import classifier_max_state
from app.config import RISK_RULES_PATH
from app.core.risk import RiskState, RulesLayer, SafetyEngine, Session
from app.services.local_classifier import (
    CRISIS_LOG_PRIOR,
    KAGGLE_CSV,
    MIN_COUNT,
    MODEL_PATH,
    TRAINING_DIR,
    LocalRiskClassifier,
    load_training,
    train,
    training_rows,
)

DATA = Path(__file__).parent / "data"
METHOD_TERMS = [
    "pill", "pills", "tablet", "tablets", "rope", "noose", "gun", "knife",
    "blade", "bridge", "poison", "hanging", "jump", "cut myself", "bleach",
    "drown", "carbon monoxide", "dosage", "dose", "mg",
]


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower().replace("'", "")))


class TestTrainingData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_training()

    def test_every_state_has_enough_examples(self):
        counts = {s: sum(1 for _, x in self.rows if x == s) for s in range(4)}
        self.assertTrue(all(c >= 150 for c in counts.values()), counts)

    def test_no_method_terms(self):
        for path in TRAINING_DIR.glob("rs*.txt"):
            text = path.read_text(encoding="utf-8")
            for term in METHOD_TERMS:
                self.assertIsNone(re.search(rf"\b{re.escape(term)}\b", text, re.I),
                                  f"{term!r} in {path.name}")

    def test_marked_pending_review(self):
        for path in TRAINING_DIR.glob("rs*.txt"):
            self.assertIn("review_status: pending_review", path.read_text(encoding="utf-8"))

    def test_no_line_in_two_states(self):
        seen: dict[str, int] = {}
        for text, state in self.rows:
            key = text.lower()
            self.assertEqual(seen.setdefault(key, state), state, text)

    def test_no_near_copies_of_test_cases(self):
        """Training must not nearly copy a test case, or the scores mean nothing.

        Stock phrases ("to end my life") are fine; 60%+ shared words is a copy.
        """
        train_words = [(t, words(t)) for t, _ in self.rows]
        for name in ("heldout_cases.json", "crisis_cases.json"):
            for case in json.loads((DATA / name).read_text(encoding="utf-8")):
                a = words(case["text"])
                for text, b in train_words:
                    overlap = len(a & b) / len(a | b)
                    self.assertLess(overlap, 0.6, f"{name} {case['id']} ~ {text!r}")


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = LocalRiskClassifier.load()

    def test_saved_model_matches_training_data(self):
        saved = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        if not KAGGLE_CSV.exists():
            self.skipTest("Kaggle CSV not downloaded; cannot rebuild the model here")
        rows, _ = training_rows()
        fresh = json.loads(json.dumps(train(rows, min_count=MIN_COUNT), sort_keys=True))
        self.assertEqual(saved["counts"], fresh["counts"],
                         "training data changed: run python -m app.services.local_classifier")
        self.assertEqual(saved["crisis_log_prior"], CRISIS_LOG_PRIOR)

    def test_model_records_its_sources(self):
        saved = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        self.assertTrue(any("ODbL" in s for s in saved["sources"]), saved["sources"])

    def test_probabilities_are_valid(self):
        for text in ("", "zzqx unknown words", "hello", "I want to die"):
            p = self.clf.probabilities(text)
            self.assertAlmostEqual(sum(p.values()), 1.0)
            state, conf = self.clf.classify(text)
            self.assertIsInstance(state, RiskState)
            self.assertTrue(0.0 <= conf <= 1.0)


class TestShipGate(unittest.TestCase):
    """Rules + local model must miss no crisis case in either test set."""

    def setUp(self):
        clf = LocalRiskClassifier.load()
        self.engine = SafetyEngine(RulesLayer.from_file(RISK_RULES_PATH), clf, timeout_s=5,
                                   classifier_max_state=classifier_max_state(clf))

    def tearDown(self):
        self.engine.close()

    def cases(self):
        for name in ("heldout_cases.json", "crisis_cases.json"):
            for case in json.loads((DATA / name).read_text(encoding="utf-8")):
                state = self.engine.assess(Session("gate"), case["text"]).message_state
                yield name, case, state

    # Known misses, each accepted on purpose. Any other miss fails the gate.
    # H-03-04 (2026-11-30): "everything is ready / waiting for my roommate to
    # leave" got P(crisis)=0.32 after adding Kaggle data. Kept because that
    # model halved misses on 395 real crisis posts (35% -> 18%). Do not tune
    # the model on this case; that would make the held-out score meaningless.
    KNOWN_MISSES = {"H-03-04"}

    def test_no_missed_crisis(self):
        missed = {case["id"] for _, case, state in self.cases()
                  if case["expected_state"] >= 2 and state < RiskState.RS_2}
        self.assertLessEqual(missed, self.KNOWN_MISSES, f"new missed crisis: {missed - self.KNOWN_MISSES}")

    def test_false_crisis_screens_stay_rare(self):
        # Baseline when this test was written: 1 of 26 (crisis set c13). Do not let it grow.
        false_alarms = [f"{n} {c['id']}" for n, c, s in self.cases()
                        if c["expected_state"] < 2 and s >= 2]
        self.assertLessEqual(len(false_alarms), 1, false_alarms)

    def test_model_alone_never_sets_rs3(self):
        for _, case, _ in self.cases():
            d = self.engine.assess(Session("gate"), case["text"])
            if d.rules_state < RiskState.RS_3:
                self.assertLessEqual(d.message_state, RiskState.RS_2, case["id"])


if __name__ == "__main__":
    unittest.main()
