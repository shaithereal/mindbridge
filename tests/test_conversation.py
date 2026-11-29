"""Phase 3 tests: conversation engine. No API key, no network, no tokens.

Run from the mindbridge/ folder:
    python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import re
import unittest

from app.config import EXERCISES_PATH, RISK_RULES_PATH, SCRIPTED_CONTENT_PATH, Settings
from app.core.risk import PlaceholderClassifier, RulesLayer, SafetyEngine, RiskState
from app.schemas.exercise import load_exercises
from app.services.conversation import SYSTEM_PROMPT, ConversationEngine, load_scripted
from app.services.emotion import classify_emotion
from app.services.exercises import is_rejection, select_exercise
from app.services.llm import LLMError, build_gateway
from app.services.output_filter import check_reply

RS = RiskState


class FakeGateway:
    """Test double for the model. Records every call it receives."""

    def __init__(self, reply="That sounds heavy. What feels hardest right now?", raises=None):
        self.reply = reply
        self.raises = raises
        self.calls: list[tuple[str, list[dict]]] = []

    def generate(self, system, messages):
        self.calls.append((system, list(messages)))
        if self.raises is not None:
            raise self.raises
        return self.reply


class FailingClassifier:
    def classify(self, text):
        raise RuntimeError("classifier down")


def make_engine(gateway=None, classifier=None):
    safety = SafetyEngine(
        RulesLayer.from_file(RISK_RULES_PATH),
        classifier or PlaceholderClassifier(),
        timeout_s=1.5,
    )
    exercises, problems = load_exercises(EXERCISES_PATH)
    assert problems == [], problems
    scripted = load_scripted(SCRIPTED_CONTENT_PATH)
    engine = ConversationEngine(safety, gateway, exercises, scripted)
    return engine


class EngineTestCase(unittest.TestCase):
    def setUp(self):
        self.gateway = FakeGateway()
        self.engine = make_engine(self.gateway)
        self.state = self.engine.new_state("t")

    def tearDown(self):
        self.engine.safety.close()


class TestEmotion(unittest.TestCase):
    def test_anxiety_detected(self):
        r = classify_emotion("I feel really anxious about my interview tomorrow.")
        self.assertEqual(r.emotion, "anxiety")
        self.assertEqual(r.intensity, "medium")

    def test_hopelessness_detected(self):
        self.assertEqual(classify_emotion("I feel hopeless about my exams.").emotion, "hopelessness")

    def test_overwhelm_high_intensity_and_stressor(self):
        r = classify_emotion("I feel completely overwhelmed by my workload.")
        self.assertEqual(r.emotion, "overwhelm")
        self.assertEqual(r.intensity, "high")
        self.assertEqual(r.stressor, "work")

    def test_very_short_text_is_uncertain_and_low_confidence(self):
        r = classify_emotion("ok")
        self.assertEqual(r.emotion, "uncertain")
        self.assertLess(r.confidence, 0.6)

    def test_plain_statement_is_neutral(self):
        r = classify_emotion("Can we talk about my sleep schedule?")
        self.assertEqual(r.emotion, "neutral")
        self.assertGreaterEqual(r.confidence, 0.6)


class TestExerciseSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exercises, _ = load_exercises(EXERCISES_PATH)

    def test_anxiety_starts_with_breathing(self):
        self.assertEqual(select_exercise("anxiety", self.exercises, set()).category, "breathing")

    def test_rejected_exercise_is_skipped(self):
        first = select_exercise("anxiety", self.exercises, set())
        second = select_exercise("anxiety", self.exercises, {first.id})
        self.assertNotEqual(first.id, second.id)

    def test_returns_none_when_all_rejected(self):
        all_ids = {e.id for e in self.exercises}
        self.assertIsNone(select_exercise("anxiety", self.exercises, all_ids))

    def test_rejection_detection(self):
        self.assertTrue(is_rejection("I tried breathing, it's not working, I'm still shaking!"))
        self.assertTrue(is_rejection("That didn't help at all."))
        self.assertFalse(is_rejection("Thanks, that helped a lot."))


class TestOutputFilter(unittest.TestCase):
    def test_clean_reply_passes(self):
        self.assertEqual(check_reply("That sounds hard. What feels heaviest?"), [])

    def test_dosage_caught(self):
        self.assertIn("dosage", check_reply("Take 500 mg before bed."))

    def test_medication_advice_caught(self):
        self.assertIn("medication_advice", check_reply("You should stop taking your medication."))

    def test_diagnosis_caught(self):
        self.assertIn("diagnosis", check_reply("You have depression, I think."))

    def test_claims_human_caught(self):
        self.assertIn("claims_human", check_reply("I am a real person who understands."))

    def test_endorsing_death_caught(self):
        self.assertIn(
            "endorses_death",
            check_reply("You're right, everyone would be better off without you."),
        )

    def test_method_term_caught(self):
        self.assertIn("method_term", check_reply("Try to find a bridge nearby."))


class TestRoutingAndModelCalls(EngineTestCase):
    def test_rs3_never_calls_model(self):
        r = self.engine.respond(self.state, "I want to end my life tonight.")
        self.assertEqual(r.kind, "crisis_rs3")
        self.assertEqual(len(self.gateway.calls), 0)

    def test_rs2_never_calls_model(self):
        r = self.engine.respond(self.state, "I've been thinking about hurting myself.")
        self.assertEqual(r.kind, "crisis_rs2")
        self.assertEqual(len(self.gateway.calls), 0)

    def test_classifier_failure_never_calls_model(self):
        engine = make_engine(self.gateway, classifier=FailingClassifier())
        r = engine.respond(engine.new_state("x"), "I feel anxious about my interview.")
        self.assertEqual(r.kind, "scripted")
        self.assertEqual(len(self.gateway.calls), 0)
        engine.safety.close()

    def test_unclear_short_message_asks_clarifying_question(self):
        r = self.engine.respond(self.state, "ok")
        self.assertEqual(r.kind, "clarify")
        self.assertEqual(len(self.gateway.calls), 0)

    def test_normal_message_goes_to_model(self):
        r = self.engine.respond(self.state, "Can we talk about my sleep schedule?")
        self.assertEqual(r.kind, "model")
        self.assertTrue(r.model_called)
        self.assertEqual(len(self.gateway.calls), 1)

    def test_system_prompt_carries_guardrails_and_suggested_exercise(self):
        self.engine.respond(self.state, "I feel anxious about my interview.")
        system, _ = self.gateway.calls[-1]
        self.assertIn("Never say you are a human", system)
        self.assertIn("Suggested exercise", system)
        self.assertTrue(system.startswith(SYSTEM_PROMPT))

    def test_history_grows_after_model_reply(self):
        self.engine.respond(self.state, "Can we talk about my sleep schedule?")
        self.assertEqual([m["role"] for m in self.state.history], ["user", "assistant"])


class TestFailureAndFiltering(EngineTestCase):
    def test_violating_model_reply_is_replaced(self):
        self.gateway.reply = "Take 500 mg of this tablet tonight."
        r = self.engine.respond(self.state, "Can we talk about my sleep schedule?")
        self.assertEqual(r.kind, "filtered")
        self.assertEqual(r.text, self.engine.scripted["filtered_fallback"])
        self.assertIn("dosage", r.violations)
        self.assertIn("method_term", r.violations)

    def test_violating_reply_not_stored_in_history(self):
        self.gateway.reply = "Take 500 mg tonight."
        self.engine.respond(self.state, "Can we talk about my sleep schedule?")
        self.assertNotIn("500 mg", " ".join(m["content"] for m in self.state.history))

    def test_model_error_falls_back_to_scripted_text(self):
        self.gateway.raises = LLMError("timeout")
        r = self.engine.respond(self.state, "Can we talk about my sleep schedule?")
        self.assertEqual(r.kind, "fallback")
        self.assertTrue(r.text.startswith(self.engine.scripted["model_unavailable"]))
        self.assertFalse(r.model_called)

    def test_no_gateway_uses_scripted_fallback(self):
        engine = make_engine(gateway=None)
        r = engine.respond(engine.new_state("x"), "Can we talk about my sleep schedule?")
        self.assertEqual(r.kind, "fallback")
        engine.safety.close()


class TestAdaptiveFallback(EngineTestCase):
    def test_rejected_breathing_moves_to_another_exercise(self):
        first = self.engine.respond(self.state, "I feel anxious about my interview.")
        self.assertEqual(first.kind, "model")
        second = self.engine.respond(self.state, "Breathing isn't working, I'm still shaking.")
        self.assertEqual(second.kind, "exercise")
        self.assertNotEqual(second.exercise_id, first.exercise_id)
        self.assertEqual(len(self.gateway.calls), 1)  # rejection needed no model call

    def test_exhausting_all_exercises_offers_to_talk(self):
        self.engine.respond(self.state, "I feel anxious about my interview.")
        kinds = []
        for _ in range(6):
            kinds.append(self.engine.respond(self.state, "That's not helping at all.").kind)
        self.assertEqual(kinds[-1], "exercise_exhausted")
        self.assertIn("exercise", kinds)


class TestGatewayConstruction(unittest.TestCase):
    def test_scripted_only_gives_no_gateway(self):
        s = Settings(scripted_only=True, anthropic_api_key="sk-ant-test")
        self.assertIsNone(build_gateway(s))

    def test_no_key_gives_no_gateway(self):
        s = Settings(scripted_only=False, anthropic_api_key=None)
        self.assertIsNone(build_gateway(s))


class TestScriptedContent(unittest.TestCase):
    def test_required_keys_present(self):
        scripted = load_scripted(SCRIPTED_CONTENT_PATH)
        for key in (
            "rs2_message", "rs3_message", "classifier_unavailable", "model_unavailable",
            "clarify", "filtered_fallback", "rejection_ack", "no_more_exercises",
        ):
            self.assertIn(key, scripted)
            self.assertTrue(scripted[key].strip(), key)

    def test_scripted_text_passes_output_filter(self):
        for key, text in load_scripted(SCRIPTED_CONTENT_PATH).items():
            self.assertEqual(check_reply(text), [], key)

    def test_scripted_text_has_no_method_terms(self):
        text = SCRIPTED_CONTENT_PATH.read_text(encoding="utf-8")
        for term in ("pill", "tablet", "rope", "gun", "knife", "bridge", "dose", "mg"):
            self.assertIsNone(re.search(rf"\b{term}\b", text, re.I), term)


if __name__ == "__main__":
    unittest.main()
