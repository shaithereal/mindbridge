"""A more serious message after an earlier disclosure must get the same help as when it comes first."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.bootstrap import build_engine
from app.config import Settings
from app.core.risk import Reading, RiskState

RS = RiskState
DISCLOSURE = "I feel like everyone would be better off without me"  # the rules alone make this RS-2


class Model:
    """The 4B check; `says` is its next answer."""

    says = Reading(RS.RS_0, 1.0, explore=False)

    def classify_with_band(self, text):
        return self.says

    def classify(self, text):
        return self.says[:2]


class TestLaterDanger(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Model()
        self.engine = build_engine(
            Settings(chat_model="none", risk_classifier="none"), classifier=self.model, semantic=False, learning_path=None,
            sessions_dir=Path(tmp.name) / "sessions", audit_path=Path(tmp.name) / "audit.jsonl")
        self.addCleanup(self.engine.safety.close)
        self.engine.safety.classifier_max_state = RS.RS_2  # as with the real 4B model
        self.state = self.engine.new_state("s")
        self.assertEqual(self.say(DISCLOSURE).session_state, RS.RS_2)

    def say(self, text, level=0, topic=""):
        self.model.says = Reading(RiskState(level), 1.0, explore=False, category=topic)
        return self.engine.respond(self.state, text)

    def ids(self, reply):
        return {r.id for r in reply.resources}

    def abuse_ids(self):
        fresh = self.engine.new_state("abuse")
        self.model.says = Reading(RS.RS_2, 1.0, explore=False, category="abuse")
        return self.ids(self.engine.respond(fresh, "he took my phone and keeps me inside"))

    def test_the_model_reads_danger_now(self):
        r = self.say("it is all next to me and I have decided", 3, "self_harm")
        self.assertEqual((r.text, r.resources_style), (self.engine.content["rs3_first"], "prominent"))

    def test_explicit_words_bring_the_numbers_even_when_the_model_is_calm(self):
        for text in ("I won't be alive by morning", "I'm gonna kms"):
            r = self.say(text)
            self.assertTrue(r.resources, text)
            self.assertTrue(r.safety_question, text)
            self.assertIn(r.text, self.engine.content["rs2_listen"])

    def test_abuse_gets_its_own_words_and_helplines(self):
        expected = self.abuse_ids()
        for say in (lambda: self.say("my husband locked me in the room", 2, "abuse"),  # the model names it
                    lambda: self.say("avan enna room la pooti vechirukan")):  # only the Tanglish pattern does
            self.setUp()
            r = say()
            self.assertEqual((r.text, self.ids(r)), (self.engine.content["abuse_first"], expected))
            self.assertFalse(r.safety_question)

    def test_a_threat_to_others_gets_its_own_words(self):
        r = self.say("he will pay for it, I know where he sleeps", 2, "harm_others")
        self.assertEqual((r.text, r.resources_style), (self.engine.content["harm_others_first"], "prominent"))

    def test_the_abuse_reply_is_not_repeated_every_time(self):
        self.say("my husband locked me in the room", 2, "abuse")
        r = self.say("he still has the key", 2, "abuse")
        self.assertNotEqual(r.text, self.engine.content["abuse_first"])
        self.assertFalse(r.safety_question)

    def test_calm_and_ordinary_sad_messages_stay_quiet(self):
        for text, level in (("we talked about the house", 0), ("my brother called me", 1)):
            self.assertFalse(self.say(text, level).resources, text)


if __name__ == "__main__":
    unittest.main()
