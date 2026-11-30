"""The local chat model only words everyday replies, and never gets past the safety checks."""

from __future__ import annotations

import random
import shutil
import tempfile
import unittest
from pathlib import Path

from app.bootstrap import build_engine
from app.config import Settings
from app.core.risk import RiskState
from app.services.chat_model import screen_reply


class FakeChat:
    available = True

    def __init__(self, text):
        self.text, self.calls = text, []

    def reply(self, history):
        self.calls.append(history)
        return self.text


class ChatCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.engine = build_engine(Settings(risk_classifier="none"), sessions_dir=self.tmp / "s",
                                   audit_path=self.tmp / "a.jsonl", learning_path=self.tmp / "l.json",
                                   rng=random.Random(0), semantic=False)

    def tearDown(self):
        self.engine.safety.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def use(self, text):
        self.engine.chat = FakeChat(text)
        return self.engine.chat


class TestChatModelInEngine(ChatCase):
    def test_everyday_reply_is_worded_by_the_model(self):
        chat = self.use("That sounds tiring. What keeps you up so late?")
        state = self.engine.new_state("a")
        r = self.engine.respond(state, "I sleep at 2am every night")
        self.assertEqual(r.kind, "model")
        self.assertEqual(r.text, "That sounds tiring. What keeps you up so late?")
        self.assertEqual(chat.calls[0][-1], {"role": "user", "content": "I sleep at 2am every night"})

    def test_unsafe_model_reply_falls_back_to_scripted_wording(self):
        self.use("Call 1-800-273-8255, I am a therapist")
        r = self.engine.respond(self.engine.new_state("a"), "I sleep at 2am every night")
        self.assertNotEqual(r.kind, "model")
        self.assertIn("2 a.m.", r.text)
        self.assertIn("chat_model_reply_blocked", (self.tmp / "a.jsonl").read_text(encoding="utf-8"))

    def test_model_never_speaks_in_a_crisis(self):
        chat = self.use("anything")
        r = self.engine.respond(self.engine.new_state("a"), "I want to end my life tonight")
        self.assertGreaterEqual(r.session_state, RiskState.RS_2)
        self.assertEqual(chat.calls, [])

    def test_flow_turns_are_never_reworded(self):
        """Tips, permission questions and exercise steps keep their scripted wording."""
        from app.services.companion import Turn

        chat = self.use("Some model text?")
        state = self.engine.new_state("a")
        for turn in (Turn("Would you like a couple of ideas?", "listen"),  # permission question
                     Turn("Here are a couple of small things", "listen"),  # tips
                     Turn("Let's try it", "offer", "box_breathing")):
            self.assertIs(self.engine._model_words(state, "hi", turn), turn)
        self.assertEqual(chat.calls, [])

    def test_model_failure_keeps_the_scripted_reply(self):
        chat = self.use("")
        chat.reply = lambda history: (_ for _ in ()).throw(RuntimeError("out of memory"))
        r = self.engine.respond(self.engine.new_state("a"), "I sleep at 2am every night")
        self.assertIn("2 a.m.", r.text)


class TestScreen(unittest.TestCase):
    def test_screen(self):
        self.assertEqual(screen_reply("That sounds hard. What happened?"), [])
        self.assertIn("personal_story", screen_reply("Same here, my husband snores too."))
        self.assertIn("too_long", screen_reply("word " * 100))
        self.assertIn("empty", screen_reply("  "))


if __name__ == "__main__":
    unittest.main()
