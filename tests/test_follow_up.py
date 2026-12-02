"""Remembering exercises: follow-ups about a suggested exercise, and the model's memory note."""

import random
import shutil
import tempfile
import unittest
from pathlib import Path

from app.bootstrap import build_engine
from app.config import Settings
from app.services.chat_model import build_messages, screen_reply
from tests.test_chat_model import FakeChat

EXAMS = "I have exams next week and I can't stop worrying, can you help me with this?"


class FollowUpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.engine = build_engine(Settings(risk_classifier="none"), sessions_dir=self.tmp / "s",
                                   audit_path=self.tmp / "a.jsonl", learning_path=self.tmp / "l.json",
                                   rng=random.Random(0), semantic=False)
        self.state = self.engine.new_state("a")
        offer = self.engine.respond(self.state, EXAMS)
        self.assertEqual(offer.kind, "offer")
        self.ex = next(e for e in self.engine.exercises if e.id == offer.exercise_id)
        self.name = self.ex.title[0].lower() + self.ex.title[1:]

    def tearDown(self):
        self.engine.safety.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def say(self, text):
        return self.engine.respond(self.state, text)

    def test_it_helped_names_the_exercise_and_does_not_restart(self):
        r = self.say("I tried the exercise you gave me and I feel a bit better")
        self.assertIn(self.name, r.text)
        self.assertIn("glad", r.text)

    def test_it_did_not_help_offers_a_different_exercise(self):
        r = self.say("I did the exercise but I still feel anxious")
        self.assertEqual(r.kind, "offer")
        self.assertIn(self.name, r.text)  # acknowledges the one they tried
        self.assertNotEqual(r.exercise_id, self.ex.id)
        self.assertIn(self.ex.id, self.state.rejected)

    def test_recall_names_the_exercise_with_a_try_it_button(self):
        r = self.say("what was the exercise you told me earlier?")
        self.assertEqual((r.kind, r.exercise_id), ("offer", self.ex.id))
        self.assertIn(self.name, r.text)

    def test_tried_it_without_saying_how_asks_then_uses_the_answer(self):
        r = self.say("I tried it")
        self.assertIn("How did you feel", r.text)
        r = self.say("honestly not really better")
        self.assertEqual(r.kind, "offer")
        self.assertIn(self.ex.id, self.state.rejected)

    def test_names_the_right_one_of_two_suggestions(self):
        self.say("I did the exercise but I still feel anxious")  # second exercise suggested now
        first = self.ex
        r = self.say(f"the {first.title.split()[-1].lower()} one did help in the end")
        self.assertIn(self.name, r.text)

    def test_names_an_exercise_that_was_not_suggested(self):
        r = self.say("I did the colour thing and I feel calmer")
        self.assertIn("colour anchoring", r.text)

    def test_tried_it_is_not_taken_by_the_explore_step(self):
        self.state.explore, self.state.explore_turn = 1, self.state.turn  # mid-explore, as in the real app
        r = self.say("I tried it")
        self.assertIn("How did you feel", r.text)

    def test_crisis_words_still_win_over_an_exercise_follow_up(self):
        r = self.say("I tried the breathing but I want to kill myself")
        self.assertTrue(r.kind.startswith("crisis"), r.kind)  # not the exercise follow-up

    def test_gym_exercise_is_not_a_follow_up(self):
        r = self.say("I exercise every morning at the gym")
        self.assertNotIn(self.name, r.text)

    def test_follow_up_survives_a_restart(self):
        self.engine.save_state(self.state)
        self.state = self.engine.load_state("a")
        r = self.say("what was the exercise you told me earlier?")
        self.assertEqual(r.exercise_id, self.ex.id)

    def test_memory_note_tells_the_model_what_happened(self):
        self.engine.record_mood(self.state, 3, "before_exercise", self.ex.id)
        self.engine.record_mood(self.state, 6, "after_exercise", self.ex.id)
        note = self.engine._memory_note(self.state)
        self.assertIn(self.ex.title, note)
        self.assertIn("from 3 to 6", note)
        self.assertIn("their studies", note)

    def test_memory_note_reaches_the_model(self):
        chat = FakeChat("That sounds really hard. How are you feeling about it now?")
        self.engine.chat = chat
        self.say("hmm")
        self.assertTrue(chat.notes and self.ex.title in chat.notes[-1])
        system = build_messages([{"role": "user", "content": "hi"}], chat.notes[-1])[0]["content"]
        self.assertIn(self.ex.title, system)


class TestNoMadeUpCause(unittest.TestCase):
    """2026-12-02: after a roommate's late music, "going on for weeks" got "staying up ... because of work"."""

    def test_vague_follow_on_is_not_turned_into_work(self):
        tmp = Path(tempfile.mkdtemp())
        engine = build_engine(Settings(risk_classifier="none"), sessions_dir=tmp / "s", audit_path=tmp / "a.jsonl",
                              learning_path=tmp / "l.json", rng=random.Random(0), semantic=True)
        try:
            state = engine.new_state("a")
            engine.respond(state, "my roommate keeps playing music late at night")
            r = engine.respond(state, "it's been going on for weeks")
            self.assertNotIn("work", r.text.lower())
            self.assertNotIn("work", state.factors)
        finally:
            engine.safety.close()
            shutil.rmtree(tmp, ignore_errors=True)


class TestAngerAtTheApp(unittest.TestCase):
    """2026-12-02: three insults at the app counted as warning signs and ended in the safety question."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.engine = build_engine(Settings(), sessions_dir=self.tmp / "s", audit_path=self.tmp / "a.jsonl",
                                   learning_path=self.tmp / "l.json", rng=random.Random(0), semantic=False)
        self.state = self.engine.new_state("a")

    def tearDown(self):
        self.engine.safety.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_insults_never_reach_the_safety_question(self):
        for m in ("I don't like you", "you are useless", "I hate talking to you", "you're a stupid bot",
                  "stop asking me questions", "you don't understand anything", "leave me alone"):
            r = self.engine.respond(self.state, m)
            self.assertFalse(r.safety_question, m)
            self.assertFalse(r.kind.startswith("crisis"), m)
        self.assertLessEqual(self.state.explore, 1)  # only "leave me alone" counts, as one gentle check-in

    def test_crisis_words_still_win(self):
        r = self.engine.respond(self.state, "I hate you, I want to kill myself")
        self.assertTrue(r.kind.startswith("crisis"), r.kind)

    def test_distress_in_the_same_message_is_not_brushed_off(self):
        from app.services.companion import aimed_at_app
        self.assertFalse(aimed_at_app("you're useless, nobody cares about me anyway"))
        self.assertTrue(aimed_at_app("you are useless"))


class TestNoRepeats(unittest.TestCase):
    """2026-12-02: the same topic line came back turn after turn ("Studies can pile up...")."""

    def test_no_sentence_is_said_twice_in_a_conversation(self):
        import re
        from collections import Counter
        tmp = Path(tempfile.mkdtemp())
        engine = build_engine(Settings(risk_classifier="none"), sessions_dir=tmp / "s", audit_path=tmp / "a.jsonl",
                              learning_path=tmp / "l.json", rng=random.Random(0), semantic=False)
        try:
            for conv in (["I feel so lonely", "nobody talks to me", "I have no friends here", "I'm lonely every day",
                          "I just stay in my room alone", "I feel alone all the time"],
                         ["my studies are too much", "exams are next month", "I can't focus on studies",
                          "studying all day", "my studies again", "so much to study"]):
                state, seen = engine.new_state("a"), Counter()
                for m in conv:
                    for sentence in re.split(r"(?<=[.!?])\s+", engine.respond(state, m).text):
                        if len(sentence.split()) >= 4:
                            seen[sentence] += 1
                self.assertEqual([s for s, k in seen.items() if k > 1], [], conv[0])
        finally:
            engine.safety.close()
            shutil.rmtree(tmp, ignore_errors=True)


class TestInventedExercise(unittest.TestCase):
    def test_made_up_exercises_are_caught(self):
        for reply in ("I understand. There is another technique called Progressive Muscle Relaxation.",
                      "That sounds hard. Maybe some meditation or yoga could help?",
                      "I'm sorry. Have you heard of box breathing?",
                      "Yeah I understand. It seems to work best if you do it once an hour during the day. "
                      "The more you practice the easier it will become."):
            self.assertIn("invented_exercise", screen_reply(reply), reply)


if __name__ == "__main__":
    unittest.main()
