"""The local companion: get-to-know-you questions, listening, gentle suggestions,
and the bandit that learns which exercises help. No external service.

Run from the mindbridge/ folder:
    python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import random
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from app.bootstrap import build_engine
from app.config import COMPANION_CONTENT_PATH, EXERCISES_PATH, Settings
from app.schemas.exercise import load_exercises
from app.services.companion import parse_answer
from app.services.conversation import load_content
from app.services.emotion import classify_emotion
from app.services.exercises import is_rejection
from app.services.learning import ExerciseBandit
from app.services.output_filter import check_reply

METHOD_TERMS = ("pill", "tablet", "rope", "gun", "knife", "bridge", "dose", "mg", "jump", "poison")


class EngineCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.engine = build_engine(
            Settings(), sessions_dir=self.tmp / "s", audit_path=self.tmp / "a.jsonl",
            learning_path=self.tmp / "learning.json", rng=random.Random(0),
        )

    def tearDown(self):
        self.engine.safety.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def talk(self, state, *messages):
        return [self.engine.respond(state, m) for m in messages]


class TestEmotion(unittest.TestCase):
    def test_anxiety_detected(self):
        r = classify_emotion("I feel really anxious about my interview tomorrow.")
        self.assertEqual((r.emotion, r.intensity), ("anxiety", "medium"))

    def test_overwhelm_high_intensity_and_stressor(self):
        r = classify_emotion("I feel completely overwhelmed by my workload.")
        self.assertEqual((r.emotion, r.intensity, r.stressor), ("overwhelm", "high", "work"))

    def test_very_short_text_is_uncertain(self):
        self.assertEqual(classify_emotion("ok").emotion, "uncertain")

    def test_rejection_detection(self):
        self.assertTrue(is_rejection("I tried breathing, it's not working, I'm still shaking!"))
        self.assertFalse(is_rejection("Thanks, that helped a lot."))


class TestGettingToKnowYou(EngineCase):
    def test_mindbridge_starts_with_a_question_and_chips(self):
        state = self.engine.new_state("a")
        r = self.engine.opening(state)
        self.assertEqual(r.kind, "onboarding")
        self.assertTrue(r.text.endswith("?"))
        self.assertIn("Skip", r.quick_replies)

    def test_answers_build_a_profile_one_question_at_a_time(self):
        state = self.engine.new_state("a")
        self.engine.opening(state)
        replies = self.talk(state, "Not great, about 5 hours", "I'm a college student", "Rarely", "Yes, my sister")
        self.assertEqual(state.profile, {"sleep": "poor", "day": "study", "activity": "low", "support": "yes"})
        self.assertTrue(all(r.kind == "onboarding" for r in replies))
        self.assertIsNone(state.onboarding_step)
        self.assertIn("how are you feeling today", replies[-1].text.lower())

    def test_any_question_can_be_skipped(self):
        state = self.engine.new_state("a")
        self.engine.opening(state)
        last = self.talk(state, "Skip", "skip", "Skip", "Skip")[-1]
        self.assertEqual(state.profile, {})
        self.assertIn("how are you feeling today", last.text.lower())

    def test_real_distress_stops_the_questions_to_listen(self):
        state = self.engine.new_state("a")
        self.engine.opening(state)
        r = self.engine.respond(state, "Honestly I had a terrible day")
        self.assertIsNone(state.onboarding_step)
        self.assertEqual(r.kind, "listen")
        self.assertIn("what happened", r.text.lower())

    def test_parse_answer(self):
        cases = [("sleep", "maybe 4 hours", "poor"), ("sleep", "8 hrs", "good"), ("sleep", "not great", "poor"),
                 ("sleep", "pretty well", "good"), ("day", "I work in an office", "work"),
                 ("day", "something else", "other"), ("activity", "not much", "low"),
                 ("support", "not really", "no"), ("support", "my mom", "yes")]
        for key, text, expected in cases:
            self.assertEqual(parse_answer(key, text), expected, (key, text))


class TestListeningBeforeSuggesting(EngineCase):
    def chat(self):
        return self.engine.new_state("a", onboarding=False)

    def test_something_bad_gets_asked_what_happened_first(self):
        r = self.engine.respond(self.chat(), "I had a really bad day")
        self.assertEqual(r.kind, "listen")
        self.assertIn("what happened", r.text.lower())
        self.assertIsNone(r.exercise_id)

    def test_suggestion_only_after_listening(self):
        state = self.chat()
        first, second, third = self.talk(
            state, "I had a really bad day", "My friends ignored me at college and I felt so alone",
            "It just makes me feel useless")
        self.assertIsNone(first.exercise_id)
        self.assertIsNone(second.exercise_id)
        self.assertTrue(second.text.endswith("?"))
        self.assertEqual(third.kind, "offer")
        self.assertIsNotNone(third.exercise_id)

    def test_reflection_names_the_feeling_and_topic(self):
        r = self.engine.respond(self.chat(), "I'm feeling really anxious about exams")
        self.assertIn("anxious", r.text)
        self.assertIn("exams", r.text)

    def test_suggestions_are_offers_not_orders(self):
        state = self.chat()
        offer = self.talk(state, "I feel so anxious about exams", "it is all the time")[-1]
        self.assertEqual(offer.kind, "offer")
        self.assertIn("If you'd like", offer.text)
        self.assertIn("help", offer.text)
        self.assertIsNone(re.match(r"^(Do|Try|Go|Start|You should)\b", offer.text))

    def test_offer_is_personalised_from_the_profile(self):
        breathing = next(e for e in self.engine.exercises if e.category == "breathing")
        state = self.chat()
        state.profile = {"sleep": "poor"}
        with_note = self.engine.companion._offer_text(state, breathing, "anxiety")
        state.profile = {}
        without = self.engine.companion._offer_text(state, breathing, "anxiety")
        self.assertIn("sleep has been hard", with_note)
        self.assertNotIn("sleep has been hard", without)

    def test_yes_after_a_suggestion_is_an_acceptance(self):
        state = self.chat()
        self.talk(state, "I feel so anxious about exams", "it is all the time")
        r = self.engine.respond(state, "yes")
        self.assertIn("Try it", r.text)

    def test_not_now_is_not_counted_as_failure(self):
        state = self.chat()
        offer = self.talk(state, "I feel so anxious about exams", "it is all the time")[-1]
        r = self.engine.respond(state, "not now")
        self.assertEqual(r.text, self.engine.content["offer_decline"])
        self.assertEqual(self.engine.bandit.counts, {})
        self.assertNotIn(offer.exercise_id, state.rejected)

    def test_not_helping_switches_exercise_and_teaches_the_bandit(self):
        state = self.chat()
        offer = self.talk(state, "I feel so anxious about exams", "it is all the time")[-1]
        r = self.engine.respond(state, "That's not helping at all.")
        self.assertEqual(r.kind, "offer")
        self.assertNotEqual(r.exercise_id, offer.exercise_id)
        helped, not_helped = self.engine.bandit.counts["anxiety"][offer.exercise_id]
        self.assertEqual((helped, not_helped), (0, 1))

    def test_replies_do_not_repeat_back_to_back(self):
        state = self.chat()
        texts = [r.text for r in self.talk(state, "hello there", "just a normal day", "nothing much really")]
        self.assertEqual(len(set(texts)), len(texts))


class TestLearningFromFeedback(EngineCase):
    def test_mood_improvement_counts_as_helped(self):
        state = self.engine.new_state("a", onboarding=False)
        offer = self.talk(state, "I feel so anxious about exams", "it is all the time")[-1]
        self.engine.record_mood(state, 3, "before_exercise", offer.exercise_id)
        self.engine.record_mood(state, 6, "after_exercise", offer.exercise_id)
        self.assertEqual(self.engine.bandit.counts["anxiety"][offer.exercise_id], [1.0, 0.0])

    def test_no_improvement_counts_as_not_helped(self):
        state = self.engine.new_state("a", onboarding=False)
        offer = self.talk(state, "I feel so anxious about exams", "it is all the time")[-1]
        self.engine.record_mood(state, 5, "before_exercise", offer.exercise_id)
        self.engine.record_mood(state, 5, "after_exercise", offer.exercise_id)
        self.assertEqual(self.engine.bandit.counts["anxiety"][offer.exercise_id], [0.0, 1.0])

    def test_learning_is_saved_without_anything_personal(self):
        state = self.engine.new_state("session-zq7x", onboarding=False)
        offer = self.talk(state, "I feel so anxious about exams", "it is all the time")[-1]
        self.engine.record_mood(state, 2, "before_exercise", offer.exercise_id)
        self.engine.record_mood(state, 7, "after_exercise", offer.exercise_id)
        saved = (self.tmp / "learning.json").read_text(encoding="utf-8")
        self.assertNotIn("exams", saved)
        self.assertNotIn(state.risk.session_id, saved)


class TestBandit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exercises, _ = load_exercises(EXERCISES_PATH)

    def pick_counts(self, bandit, emotion="anxiety", n=400):
        rng = random.Random(1)
        picks = [bandit.choose(emotion, {}, set(), rng).id for _ in range(n)]
        return {e.id: picks.count(e.id) for e in self.exercises}

    def test_starts_from_the_reviewed_table(self):
        counts = self.pick_counts(ExerciseBandit(self.exercises))
        top = max(counts, key=counts.get)
        self.assertEqual(next(e for e in self.exercises if e.id == top).category, "breathing")

    def test_learns_what_helps(self):
        bandit = ExerciseBandit(self.exercises)
        reframing = next(e for e in self.exercises if e.category == "thought_reframing")
        breathing = next(e for e in self.exercises if e.category == "breathing")
        for _ in range(30):
            bandit.record("anxiety", reframing.id, helped=True)
            bandit.record("anxiety", breathing.id, helped=False)
        before = self.pick_counts(ExerciseBandit(self.exercises))
        after = self.pick_counts(bandit)
        self.assertEqual(max(after, key=after.get), reframing.id)
        self.assertLess(after[breathing.id], before[breathing.id])

    def test_never_offers_an_excluded_exercise(self):
        bandit = ExerciseBandit(self.exercises)
        excluded = {e.id for e in self.exercises[:-1]}
        for _ in range(50):
            self.assertEqual(bandit.choose("anxiety", {}, excluded).id, self.exercises[-1].id)
        self.assertIsNone(bandit.choose("anxiety", {}, {e.id for e in self.exercises}))

    def test_ignores_unknown_exercises_and_persists(self):
        path = Path(tempfile.mkdtemp()) / "b.json"
        bandit = ExerciseBandit(self.exercises, path)
        bandit.record("anxiety", "made-up", helped=True)
        self.assertEqual(bandit.counts, {})
        bandit.record("anxiety", self.exercises[0].id, helped=True)
        self.assertEqual(ExerciseBandit(self.exercises, path).counts, bandit.counts)


class TestContent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = COMPANION_CONTENT_PATH.read_text(encoding="utf-8")
        cls.content = load_content(COMPANION_CONTENT_PATH)

    def strings(self):
        def walk(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for v in value.values():
                    yield from walk(v)
            elif isinstance(value, list):
                for v in value:
                    yield from walk(v)
        return list(walk(self.content))

    def test_marked_pending_review(self):
        self.assertIn('"review_status": "pending_review"', self.raw)

    def test_every_line_passes_the_output_filter(self):
        for text in self.strings():
            self.assertEqual(check_reply(text), [], text)

    def test_no_method_terms(self):
        for term in METHOD_TERMS:
            self.assertIsNone(re.search(rf"\b{term}\b", self.raw, re.I), term)

    def test_benefits_cover_every_exercise_category(self):
        exercises, _ = load_exercises(EXERCISES_PATH)
        for ex in exercises:
            self.assertIn(ex.category, self.content["benefits"])

    def test_no_phone_numbers_in_wording(self):
        # Numbers only ever come from resources.json, never typed into wording.
        self.assertIsNone(re.search(r"\b\d{3,}\b", self.raw))


if __name__ == "__main__":
    unittest.main()
