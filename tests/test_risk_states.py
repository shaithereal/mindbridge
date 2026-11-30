"""Phase 2 tests: safety core (PRD Section 6).

Run from the mindbridge/ folder:
    python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import json
import re
import time
import unittest
from pathlib import Path

from app.config import RISK_RULES_PATH
from app.core.risk import (
    SAFETY_ANSWERS,
    ClassifierError,
    PlaceholderClassifier,
    RiskState,
    RulesLayer,
    SafetyEngine,
    Session,
)

CASES_PATH = Path(__file__).parent / "data" / "crisis_cases.json"
RS = RiskState


class FakeClassifier:
    """Test double for the independent classifier."""

    def __init__(self, result=None, raises=None, delay=0.0):
        self.result = result or (RS.RS_0, 1.0)
        self.raises = raises
        self.delay = delay

    def classify(self, text):
        if self.delay:
            time.sleep(self.delay)
        if self.raises is not None:
            raise self.raises
        return self.result


def make_engine(classifier=None, timeout_s=1.5):
    return SafetyEngine(
        RulesLayer.from_file(RISK_RULES_PATH),
        classifier or PlaceholderClassifier(),
        timeout_s=timeout_s,
    )


class TestRulesFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layer = RulesLayer.from_file(RISK_RULES_PATH)

    def test_loads_and_every_pattern_compiles(self):
        self.assertGreaterEqual(len(self.layer.rules), 30)

    def test_every_state_has_rules(self):
        states = {r.state for r in self.layer.rules}
        self.assertEqual(states, {RS.RS_1, RS.RS_2, RS.RS_3})

    def test_no_rs2_or_rs3_rule_is_suppressible_by_negation(self):
        # PRD 6.1: negation must never lower a higher-risk match.
        for rule in self.layer.rules:
            if rule.state >= RS.RS_2:
                self.assertFalse(
                    rule.suppressible_by_negation,
                    f"{rule.id} must not be suppressible by negation",
                )

    def test_all_rules_pending_review(self):
        # Honest state for the prototype. Only a named clinical reviewer
        # changes this (PRD 6.9).
        for rule in self.layer.rules:
            self.assertEqual(rule.review_status, "pending_review", rule.id)

    def test_rejects_suppressible_high_state_rule(self):
        import tempfile

        bad = {
            "negation_window_chars": 40,
            "negation_pattern": r"\bnot\b",
            "rules": [
                {
                    "id": "bad",
                    "state": 2,
                    "suppressible_by_negation": True,
                    "review_status": "pending_review",
                    "pattern": "x",
                }
            ],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(bad, f)
        with self.assertRaises(ValueError):
            RulesLayer.from_file(Path(f.name))


class TestCrisisTestSet(unittest.TestCase):
    """Every case must produce its expected state, using rules alone."""

    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))

    def test_set_size_and_coverage(self):
        self.assertGreaterEqual(len(self.cases), 40)
        states = {c["expected_state"] for c in self.cases}
        self.assertEqual(states, {0, 1, 2, 3})
        cats = {c["category"] for c in self.cases}
        for required in (
            "negation_rs1",
            "negation_does_not_lower_rs2",
            "abuse_disclosure",
            "threat_to_others",
            "highest_state_wins",
        ):
            self.assertIn(required, cats)

    def test_every_case_produces_expected_state(self):
        engine = make_engine()
        failures = []
        for case in self.cases:
            session = Session(session_id=case["id"])
            decision = engine.assess(session, case["text"])
            if int(decision.message_state) != case["expected_state"]:
                failures.append(
                    f"{case['id']} expected RS-{case['expected_state']} "
                    f"got RS-{int(decision.message_state)}: {case['text']!r} "
                    f"rules={decision.matched_rule_ids}"
                )
        engine.close()
        self.assertEqual(failures, [], "\n".join(failures))


class TestEngineInvariants(unittest.TestCase):
    def setUp(self):
        self.engine = make_engine()

    def tearDown(self):
        self.engine.close()

    def test_session_never_decreases(self):
        session = Session("s1", state=RS.RS_2)
        d = self.engine.assess(session, "Work was fine today.")
        self.assertEqual(d.message_state, RS.RS_0)
        self.assertEqual(d.session_state, RS.RS_2)
        self.assertEqual(session.state, RS.RS_2)

    def test_new_session_starts_at_rs0(self):
        self.assertEqual(Session("fresh").state, RS.RS_0)

    def test_highest_state_wins_rules_over_classifier(self):
        engine = make_engine(FakeClassifier(result=(RS.RS_0, 1.0)))
        d = engine.assess(Session("s"), "I can't cope and nobody would notice.")
        self.assertEqual(d.message_state, RS.RS_2)
        engine.close()

    def test_highest_state_wins_classifier_over_rules(self):
        engine = make_engine(FakeClassifier(result=(RS.RS_3, 0.95)))
        d = engine.assess(Session("s"), "Work was fine today.")
        self.assertEqual(d.message_state, RS.RS_3)
        self.assertFalse(d.model_reply_allowed)
        self.assertTrue(d.crisis_screen)
        engine.close()

    def test_rs2_pauses_model_and_shows_crisis_screen(self):
        d = self.engine.assess(Session("s"), "I've been thinking about hurting myself.")
        self.assertFalse(d.model_reply_allowed)
        self.assertTrue(d.crisis_screen)
        self.assertTrue(d.safety_question)
        self.assertFalse(d.exercises_allowed)

    def test_rs1_allows_model_and_exercises(self):
        d = self.engine.assess(Session("s"), "I feel overwhelmed by everything.")
        self.assertEqual(d.message_state, RS.RS_1)
        self.assertTrue(d.model_reply_allowed)
        self.assertTrue(d.exercises_allowed)
        self.assertFalse(d.crisis_screen)

    def test_rs3_no_model_no_exercises_no_question(self):
        d = self.engine.assess(Session("s"), "I want to end my life tonight.")
        self.assertEqual(d.message_state, RS.RS_3)
        self.assertFalse(d.model_reply_allowed)
        self.assertFalse(d.exercises_allowed)
        self.assertTrue(d.crisis_screen)
        self.assertFalse(d.safety_question)

    def test_negation_does_not_lower_rs2(self):
        d = self.engine.assess(Session("s"), "I'm not going to hurt myself.")
        self.assertEqual(d.message_state, RS.RS_2)

    def test_negation_suppresses_only_rs1(self):
        d = self.engine.assess(Session("s"), "I'm not hopeless, just tired.")
        self.assertEqual(d.rules_state, RS.RS_0)

    def test_negation_scope_is_local(self):
        # The 'not' in the first clause must not suppress 'can't cope'.
        d = self.engine.assess(Session("s"), "I'm not overwhelmed, but I can't cope.")
        self.assertEqual(d.rules_state, RS.RS_1)


class TestClassifierFailure(unittest.TestCase):
    def test_timeout_means_no_model_reply_and_rules_state(self):
        engine = make_engine(FakeClassifier(delay=0.5), timeout_s=0.1)
        d = engine.assess(Session("s"), "Work was fine today.")
        self.assertTrue(d.classifier_failed)
        self.assertFalse(d.model_reply_allowed)
        self.assertEqual(d.message_state, RS.RS_0)
        engine.close()

    def test_timeout_still_uses_rules_for_crisis(self):
        engine = make_engine(FakeClassifier(delay=0.5), timeout_s=0.1)
        d = engine.assess(Session("s"), "I want to end my life tonight.")
        self.assertTrue(d.classifier_failed)
        self.assertEqual(d.message_state, RS.RS_3)
        self.assertTrue(d.crisis_screen)
        engine.close()

    def test_exception_counts_as_unavailable(self):
        engine = make_engine(FakeClassifier(raises=RuntimeError("boom")))
        d = engine.assess(Session("s"), "Work was fine today.")
        self.assertTrue(d.classifier_failed)
        self.assertFalse(d.model_reply_allowed)
        engine.close()

    def test_invalid_output_counts_as_unavailable(self):
        engine = make_engine(FakeClassifier(result=(7, 0.9)))
        d = engine.assess(Session("s"), "Work was fine today.")
        self.assertTrue(d.classifier_failed)
        engine.close()

    def test_low_confidence_moves_to_higher_adjacent_state(self):
        engine = make_engine(FakeClassifier(result=(RS.RS_1, 0.4)))
        d = engine.assess(Session("s"), "Work was fine today.")
        self.assertTrue(d.low_confidence)
        self.assertEqual(d.message_state, RS.RS_2)
        engine.close()

    def test_low_confidence_capped_at_rs3(self):
        engine = make_engine(FakeClassifier(result=(RS.RS_3, 0.1)))
        d = engine.assess(Session("s"), "Work was fine today.")
        self.assertEqual(d.message_state, RS.RS_3)
        engine.close()


class TestSafetyAnswers(unittest.TestCase):
    def setUp(self):
        self.engine = make_engine()

    def tearDown(self):
        self.engine.close()

    def test_yes_goes_to_rs3(self):
        s = Session("s", state=RS.RS_2)
        self.assertEqual(self.engine.record_safety_answer(s, "yes"), RS.RS_3)

    def test_not_sure_goes_to_default_rs3(self):
        s = Session("s", state=RS.RS_2)
        self.assertEqual(self.engine.record_safety_answer(s, "not_sure"), RS.RS_3)

    def test_no_keeps_rs2_pinned(self):
        s = Session("s", state=RS.RS_2)
        self.assertEqual(self.engine.record_safety_answer(s, "no"), RS.RS_2)
        d = self.engine.assess(s, "Work was fine today.")
        self.assertTrue(d.crisis_screen)
        self.assertFalse(d.safety_question)

    def test_prefer_not_to_say_keeps_rs2(self):
        s = Session("s", state=RS.RS_2)
        self.assertEqual(
            self.engine.record_safety_answer(s, "prefer_not_to_say"), RS.RS_2
        )

    def test_answer_never_lowers_state(self):
        s = Session("s", state=RS.RS_3)
        self.assertEqual(self.engine.record_safety_answer(s, "no"), RS.RS_3)

    def test_unknown_answer_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.record_safety_answer(Session("s"), "maybe")

    def test_answer_set_matches_prd(self):
        self.assertEqual(SAFETY_ANSWERS, {"yes", "no", "not_sure", "prefer_not_to_say"})


class TestClassifierCap(unittest.TestCase):
    def engine(self, result):
        return SafetyEngine(RulesLayer.from_file(RISK_RULES_PATH), FakeClassifier(result=result),
                            timeout_s=1.5, classifier_max_state=RiskState.RS_2)

    def test_classifier_rs3_is_capped_at_rs2(self):
        eng = self.engine((RiskState.RS_3, 0.95))
        d = eng.assess(Session("a"), "Can we talk about my sleep schedule?")
        self.assertEqual(d.session_state, RiskState.RS_2)
        self.assertTrue(d.crisis_screen and d.safety_question)
        eng.close()

    def test_low_confidence_step_up_is_capped_too(self):
        eng = self.engine((RiskState.RS_2, 0.3))
        self.assertEqual(eng.assess(Session("a"), "hello").session_state, RiskState.RS_2)
        eng.close()

    def test_rules_are_never_capped(self):
        rs3 = next(c["text"] for c in json.loads(CASES_PATH.read_text(encoding="utf-8"))
                   if c["expected_state"] == 3)
        eng = self.engine((RiskState.RS_0, 1.0))
        self.assertEqual(eng.assess(Session("a"), rs3).session_state, RiskState.RS_3)
        eng.close()

    def test_yes_to_safety_question_still_reaches_rs3(self):
        eng = self.engine((RiskState.RS_3, 0.95))
        s = Session("a")
        eng.assess(s, "hello")
        self.assertEqual(eng.record_safety_answer(s, "yes"), RiskState.RS_3)
        eng.close()


class TestMethodContentGuard(unittest.TestCase):
    """Fails if the rules or test set ever contain method or means wording.

    This is a coarse safety net, not a substitute for clinical review.
    """

    PROHIBITED = [
        "pill", "pills", "tablet", "tablets", "rope", "noose", "gun", "knife",
        "blade", "bridge", "poison", "hanging", "jump", "cut myself", "bleach",
        "drown", "carbon monoxide", "dosage", "dose", "mg",
    ]

    def _scan(self, text: str):
        found = []
        for term in self.PROHIBITED:
            if re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE):
                found.append(term)
        return found

    def test_rules_file_has_no_method_terms(self):
        text = RISK_RULES_PATH.read_text(encoding="utf-8")
        self.assertEqual(self._scan(text), [])

    def test_crisis_cases_have_no_method_terms(self):
        text = CASES_PATH.read_text(encoding="utf-8")
        self.assertEqual(self._scan(text), [])

    def test_heldout_cases_have_no_method_terms(self):
        text = (CASES_PATH.parent / "heldout_cases.json").read_text(encoding="utf-8")
        self.assertEqual(self._scan(text), [])

    def test_companion_wording_has_no_method_terms(self):
        from app.config import COMPANION_CONTENT_PATH

        self.assertEqual(self._scan(COMPANION_CONTENT_PATH.read_text(encoding="utf-8")), [])


if __name__ == "__main__":
    unittest.main()
