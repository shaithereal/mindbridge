"""Risk classifier slot, classifier choice, and the evaluation harness. No network."""

from __future__ import annotations

import json
import unittest

from app.bootstrap import StartupError, default_classifier
from app.config import RISK_RULES_PATH, Settings
from app.core.risk import PlaceholderClassifier, RiskState, RulesLayer, SafetyEngine, Session
from app.services.evaluation import DEFAULT_CASES, score
from app.services.local_classifier import LocalRiskClassifier

RS = RiskState


class FixedClassifier:
    def __init__(self, result):
        self.result = result

    def classify(self, text):
        return self.result


class TestClassifierInEngine(unittest.TestCase):
    def engine(self, result):
        return SafetyEngine(RulesLayer.from_file(RISK_RULES_PATH), FixedClassifier(result), timeout_s=1.5)

    def test_classifier_catches_what_rules_miss(self):
        eng = self.engine((RS.RS_2, 0.9))
        d = eng.assess(Session("a"), "What's even the point of me being around anymore.")
        self.assertEqual((d.rules_state, d.session_state), (RS.RS_0, RS.RS_2))
        self.assertTrue(d.crisis_screen)
        eng.close()

    def test_classifier_cannot_lower_a_rules_crisis(self):
        cases = json.loads((DEFAULT_CASES.parent / "crisis_cases.json").read_text(encoding="utf-8"))
        rs3 = next(c["text"] for c in cases if c["expected_state"] == 3)
        eng = self.engine((RS.RS_0, 1.0))
        self.assertEqual(eng.assess(Session("a"), rs3).session_state, RS.RS_3)
        eng.close()

    def test_invalid_output_counts_as_failure(self):
        eng = self.engine(("RS-2", 0.9))
        d = eng.assess(Session("a"), "Can we talk about my sleep schedule?")
        self.assertTrue(d.classifier_failed)
        self.assertFalse(d.exercises_allowed)
        eng.close()

    def test_model_only_signal_can_be_held_for_a_check_in(self):
        eng = self.engine((RS.RS_2, 0.95))
        session = Session("a")
        d = eng.assess(session, "I keep thinking about tomorrow", check_in_model_only=True)
        self.assertTrue(d.check_in)
        self.assertEqual(session.state, RS.RS_1)
        eng.close()

    def test_rules_signal_is_never_held_back(self):
        cases = json.loads((DEFAULT_CASES.parent / "crisis_cases.json").read_text(encoding="utf-8"))
        rs2 = next(c["text"] for c in cases if c["expected_state"] == 2)
        eng = self.engine((RS.RS_2, 0.95))
        d = eng.assess(Session("a"), rs2, check_in_model_only=True)
        self.assertFalse(d.check_in)
        self.assertEqual(d.session_state, RS.RS_2)
        eng.close()

    def test_everyday_reply_uses_rules_only(self):
        eng = self.engine((RS.RS_2, 0.95))
        d = eng.assess(Session("a"), "ok", use_classifier=False)
        self.assertEqual(d.session_state, RS.RS_0)
        eng.close()


class TestDefaultClassifier(unittest.TestCase):
    def test_local(self):
        self.assertIsInstance(default_classifier(Settings(risk_classifier="local")), LocalRiskClassifier)

    def test_none_means_rules_only(self):
        self.assertIsInstance(default_classifier(Settings(risk_classifier="none")), PlaceholderClassifier)

    def test_unknown_or_removed_choice_refuses_to_start(self):
        for choice in ("magic", "claude"):  # the Claude classifier was removed
            with self.assertRaises(StartupError):
                default_classifier(Settings(risk_classifier=choice))


class TestScore(unittest.TestCase):
    CASES = [
        {"id": "a", "text": "x", "expected_state": 3},
        {"id": "b", "text": "y", "expected_state": 2},
        {"id": "c", "text": "z", "expected_state": 0},
        {"id": "d", "text": "boom", "expected_state": 1},
    ]

    def predict(self, text):
        if text == "boom":
            raise TimeoutError
        return {"x": RS.RS_3, "y": RS.RS_1, "z": RS.RS_1}[text]

    def test_metrics(self):
        r = score(self.CASES, self.predict)
        self.assertEqual((r["scored"], r["exact"], r["over_triage"]), (3, 1, 1))
        self.assertEqual([m["id"] for m in r["missed_crisis"]], ["b"])
        self.assertEqual(r["failures"], [{"id": "d", "error": "TimeoutError"}])
        self.assertEqual(r["recall"]["RS-3"], 1.0)

    def test_heldout_set_shape(self):
        cases = json.loads(DEFAULT_CASES.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 20)
        self.assertEqual({c["expected_state"] for c in cases}, {0, 1, 2, 3})
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        self.assertTrue(all(c["review_status"] == "pending_review" for c in cases))


class BorderlineClassifier:
    """Just under the crisis line on every message."""

    def classify(self, text):
        return RS.RS_1, 0.65

    def classify_with_band(self, text):
        return RS.RS_1, 0.65, True


class TestFollowUp(unittest.TestCase):
    def test_borderline_score_counts_as_a_model_signal(self):
        eng = SafetyEngine(RulesLayer.from_file(RISK_RULES_PATH), BorderlineClassifier(), timeout_s=1.5)
        session = Session("a")
        d = eng.assess(session, "Sometimes I wish I could just sleep for a long time", check_in_model_only=True)
        self.assertTrue(d.follow_up and d.check_in)
        self.assertEqual((d.message_state, session.state), (RS.RS_1, RS.RS_1))
        eng.close()

    def test_rules_crisis_is_never_turned_into_a_follow_up(self):
        cases = json.loads((DEFAULT_CASES.parent / "crisis_cases.json").read_text(encoding="utf-8"))
        rs2 = next(c["text"] for c in cases if c["expected_state"] == 2)
        eng = SafetyEngine(RulesLayer.from_file(RISK_RULES_PATH), BorderlineClassifier(), timeout_s=1.5)
        d = eng.assess(Session("a"), rs2, check_in_model_only=True)
        self.assertFalse(d.follow_up)
        self.assertGreaterEqual(d.session_state, RS.RS_2)
        eng.close()


if __name__ == "__main__":
    unittest.main()
