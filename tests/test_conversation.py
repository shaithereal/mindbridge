"""The local companion: everyday chat, picking up what affects the person,
related questions, asking before suggesting, and the bandit that learns which
exercises help. No external service.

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
from app.services.companion import find_factors, small_talk_kind
from app.services.conversation import load_content
from app.services.emotion import classify_emotion
from app.services.exercises import is_rejection
from app.services.learning import ExerciseBandit
from app.services.output_filter import check_reply

METHOD_TERMS = ("pill", "tablet", "rope", "gun", "knife", "bridge", "dose", "mg", "jump", "poison")
STUDENT = ("I sleep at 2am every night", "because of my studies, exams are next month",
           "I barely eat, maybe just maggi at night")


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

    def chat(self, session_id="a"):
        return self.engine.new_state(session_id)

    def talk(self, state, *messages):
        return [self.engine.respond(state, m) for m in messages]

    def to_suggestions(self, state):
        """The student conversation, then yes to 'would you like a couple of ideas?'."""
        self.talk(state, *STUDENT)
        return self.engine.respond(state, "yes")


class TestEmotion(unittest.TestCase):
    def test_anxiety_detected(self):
        r = classify_emotion("I feel really anxious about my interview tomorrow.")
        self.assertEqual((r.emotion, r.intensity), ("anxiety", "medium"))

    def test_very_short_text_is_uncertain(self):
        self.assertEqual(classify_emotion("ok").emotion, "uncertain")

    def test_feelings_in_hinglish_tanglish_hindi_and_tamil(self):
        for text, emotion in (
                ("ab koi umeed nahi hai", "hopelessness"), ("mujhse sambhal nahi raha", "overwhelm"),
                ("bahut ghabrahat ho rahi hai", "anxiety"), ("bahut gussa aa raha hai", "anger"), ("dil bhaari hai aaj", "sadness"),
                ("enaku nambikkai illa", "hopelessness"), ("samaalikka mudiyala", "overwhelm"), ("romba bayama iruku", "anxiety"),
                ("sema kovama varudhu", "anger"), ("romba thaniya iruken", "sadness"),
                ("मुझे डर लग रहा है", "anxiety"), ("ரொம்ப கவலையா இருக்கு", "anxiety")):
            self.assertEqual(classify_emotion(text).emotion, emotion, text)

    def test_everyday_hinglish_and_tanglish_is_neutral(self):
        for text in ("main akele jaa raha hoon", "gussa mat karo yaar", "bayam illa enaku", "kavalai padaadha da", "veyil thaanga mudiyala",
                     "chinta mat karo", "chai peene chalein", "kadaiku poitu varen", "aaj mausam accha hai"):
            self.assertEqual(classify_emotion(text).emotion, "neutral", text)

    def test_rejection_detection(self):
        self.assertTrue(is_rejection("I tried breathing, it's not working, I'm still shaking!"))
        self.assertFalse(is_rejection("Thanks, that helped a lot."))


class TestEverydayChat(EngineCase):
    def test_opening_is_one_friendly_question_without_a_questionnaire(self):
        r = self.engine.opening(self.chat())
        self.assertEqual(r.kind, "small_talk")
        self.assertTrue(r.text.endswith("?"))
        self.assertEqual(r.quick_replies, ())

    def test_small_talk_gets_natural_replies(self):
        state = self.chat()
        for text, kind in (("hi", "small_talk"), ("how are you?", "small_talk"), ("i'm good", "small_talk"),
                           ("who are you", "small_talk"), ("thanks", "small_talk"), ("bye", "small_talk")):
            r = self.engine.respond(state, text)
            self.assertEqual(r.kind, kind, text)
            self.assertIsNone(r.exercise_id, text)
            self.assertEqual(r.resources, (), text)

    def test_small_talk_kinds(self):
        cases = {"hey there": "greeting", "how's it going?": "how_are_you", "not great honestly": "not_great",
                 "meh": "not_great", "doing well": "doing_well", "thank you so much": "thanks",
                 "good night": "bye", "are you a bot?": "who_are_you", "no": "no_thanks"}
        for text, kind in cases.items():
            self.assertEqual(small_talk_kind(text), kind, text)
        self.assertIsNone(small_talk_kind("hi, I have been staying up until 3 every night because of exams"))

    def test_casual_not_great_never_triggers_a_safety_check(self):
        state = self.chat()
        for text in ("not great honestly", "meh", "could be better"):
            r = self.engine.respond(state, text)
            self.assertNotIn(r.kind, ("check_in", "crisis_rs2"), text)
            self.assertFalse(r.safety_question, text)

    def test_replies_ask_a_question_back(self):
        state = self.chat()
        for text in ("hi", "not great honestly", *STUDENT[:2]):
            self.assertTrue(self.engine.respond(state, text).text.rstrip().endswith("?"), text)


class TestPickingUpWhatAffectsThem(EngineCase):
    def test_find_factors(self):
        f = find_factors("I sleep at 2am because of my studies and I skip lunch")
        self.assertEqual(f["late_sleep"], "2 a.m.")
        self.assertIn("studies", f)
        self.assertIn("food", f)
        self.assertEqual(find_factors("I've been up till 3 most nights")["late_sleep"], "3 a.m.")
        self.assertNotIn("late_sleep", find_factors("I woke up at 7 and went to college"))

    def test_the_students_conversation(self):
        state = self.chat()
        late, why, food = self.talk(state, *STUDENT)
        self.assertIn("2 a.m.", late.text)
        self.assertIn("What usually keeps you up that late?", late.text)
        self.assertIn("because of your studies", why.text)
        self.assertIn("What did you eat today?", why.text)  # links late nights to meals
        self.assertIn("Would you like a couple of small ideas", food.text)
        self.assertEqual(state.factors, {"late_sleep": "2 a.m.", "studies": "", "food": ""})

    def test_living_on_maggi_is_about_meals(self):
        # Was matched by meaning alone to "time for yourself"; keyword hits now come first.
        state = self.chat()
        r = self.engine.respond(state, "I've just been living on maggi")
        self.assertEqual(set(state.factors), {"food"})
        self.assertIn("eat", r.text)

    def test_something_bad_gets_asked_what_happened_first(self):
        state = self.chat()
        first, second = self.talk(state, "I had a fight with my roommate",
                                  "she said I never clean anything and everyone heard")
        self.assertIn("What happened?", first.text)
        self.assertIsNone(first.exercise_id)
        self.assertTrue(second.text.endswith("?"))

    def test_questions_are_not_repeated(self):
        state = self.chat()
        texts = [r.text for r in self.talk(state, "I'm so tired", "still really tired", "tired all day")]
        self.assertEqual(len(set(texts)), len(texts))


class TestAskBeforeSuggesting(EngineCase):
    def test_suggestions_only_after_permission(self):
        state = self.chat()
        replies = self.talk(state, *STUDENT)
        self.assertTrue(all(r.exercise_id is None for r in replies))
        ideas = self.engine.respond(state, "yes")
        self.assertIn("put the books and phone away", ideas.text)  # late-night tip
        self.assertIn("short blocks", ideas.text)  # study tip
        self.assertTrue(ideas.text.endswith("?"))

    def test_saying_no_to_ideas_just_keeps_talking(self):
        state = self.chat()
        self.talk(state, *STUDENT)
        r = self.engine.respond(state, "no")
        self.assertEqual(r.text, self.engine.content["permission_no"])
        self.assertIsNone(r.exercise_id)

    def test_asking_for_tips_gets_them_straight_away(self):
        state = self.chat()
        self.engine.respond(state, "work has been crazy and I have no time for myself")
        r = self.engine.respond(state, "can you suggest something?")
        self.assertIn("Here are a couple of small things", r.text)

    def test_asking_for_help_without_context_asks_what_is_going_on(self):
        r = self.engine.respond(self.chat(), "can you help me")
        self.assertEqual(r.text, self.engine.content["help_without_context"])

    def test_suggestions_are_offers_not_orders(self):
        ideas = self.to_suggestions(self.chat())
        self.assertIn("might help", ideas.text)
        self.assertIsNone(re.match(r"^(Do|Try|Go|Start|You should)\b", ideas.text))

    def test_not_now_after_an_exercise_is_not_a_failure(self):
        state = self.chat()
        ideas = self.to_suggestions(state)
        r = self.engine.respond(state, "not now")
        self.assertEqual(r.text, self.engine.content["offer_decline"])
        self.assertEqual(self.engine.bandit.counts, {})
        self.assertNotIn(ideas.exercise_id, state.rejected)

    def test_not_helping_switches_exercise_and_teaches_the_bandit(self):
        state = self.chat()
        ideas = self.to_suggestions(state)
        r = self.engine.respond(state, "That's not helping at all.")
        self.assertEqual(r.kind, "offer")
        self.assertNotEqual(r.exercise_id, ideas.exercise_id)
        emotion = state.offer_emotion
        self.assertEqual(self.engine.bandit.counts[emotion][ideas.exercise_id], [0, 1])


class TestLearningFromFeedback(EngineCase):
    def test_mood_improvement_counts_as_helped(self):
        state = self.chat()
        ideas = self.to_suggestions(state)
        self.engine.record_mood(state, 3, "before_exercise", ideas.exercise_id)
        self.engine.record_mood(state, 6, "after_exercise", ideas.exercise_id)
        self.assertEqual(self.engine.bandit.counts[state.offer_emotion][ideas.exercise_id], [1.0, 0.0])

    def test_no_improvement_counts_as_not_helped(self):
        state = self.chat()
        ideas = self.to_suggestions(state)
        self.engine.record_mood(state, 5, "before_exercise", ideas.exercise_id)
        self.engine.record_mood(state, 5, "after_exercise", ideas.exercise_id)
        self.assertEqual(self.engine.bandit.counts[state.offer_emotion][ideas.exercise_id], [0.0, 1.0])

    def test_learning_is_saved_without_anything_personal(self):
        state = self.chat("session-zq7x")
        ideas = self.to_suggestions(state)
        self.engine.record_mood(state, 2, "before_exercise", ideas.exercise_id)
        self.engine.record_mood(state, 7, "after_exercise", ideas.exercise_id)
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

    def test_every_factor_is_complete(self):
        for name, f in self.content["factors"].items():
            for part in ("label", "empathy", "ask", "link_ask", "tip"):
                self.assertTrue(f.get(part), (name, part))

    def test_benefits_cover_every_exercise_category(self):
        exercises, _ = load_exercises(EXERCISES_PATH)
        for ex in exercises:
            self.assertIn(ex.category, self.content["benefits"])

    def test_no_phone_numbers_in_wording(self):
        # Numbers only ever come from resources.json, never typed into wording.
        self.assertIsNone(re.search(r"\b\d{3,}\b", self.raw))


if __name__ == "__main__":
    unittest.main()
