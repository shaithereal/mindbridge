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

    def numbers(self, reply):
        return [r.number for r in reply.resources]

    def test_urgent_words_are_not_repeated_but_the_numbers_stay(self):
        """Three urgent messages in a row got the same paragraph three times, and never the safety question."""
        first = self.say("it is next to me now", 3, "self_harm")
        self.assertEqual(first.text, self.engine.content["rs3_first"])
        second, third = self.say("I am looking at it", 3, "self_harm"), self.say("my hands are shaking", 3, "self_harm")
        self.assertEqual(len({first.text, second.text, third.text}), 3)
        for r in (second, third):
            self.assertIn(r.text, self.engine.content["rs3_listen"])
            self.assertEqual((r.resources_style, self.numbers(r)[0]), ("prominent", "112"))
            self.assertTrue(r.safety_question)

    def test_danger_words_from_the_fixed_patterns_do_not_repeat_either(self):
        first, second = self.say("I have a knife"), self.say("I have a rope")
        self.assertEqual(first.text, self.engine.content["rs3_first"])
        self.assertIn(second.text, self.engine.content["rs3_listen"])
        self.assertEqual(self.numbers(second)[0], "112")

    def test_abuse_that_becomes_urgent_keeps_the_abuse_helplines(self):
        self.say("my husband locked me in the room", 2, "abuse")
        for text in ("he is at the door and he is shouting", "he is coming in"):
            r = self.say(text, 3, "abuse")
            self.assertEqual((r.resources_style, self.numbers(r)), ("prominent", ["112", "181", "1098"]))
            self.assertIn(r.text, self.engine.content["rs3_listen"])
            self.assertFalse(r.safety_question)

    def test_urgent_abuse_named_for_the_first_time_gets_the_abuse_words(self):
        r = self.say("he is at the door and he is shouting", 3, "abuse")
        self.assertEqual((r.text, r.resources_style), (self.engine.content["abuse_first"], "prominent"))
        self.assertEqual(self.numbers(r), ["112", "181", "1098"])

    def test_a_threat_that_becomes_urgent_still_says_to_step_away(self):
        first = self.say("I want to make him pay", 2, "harm_others")
        second = self.say("he is asleep and I am standing outside his house", 3, "harm_others")
        third = self.say("I am going in", 3, "harm_others")
        self.assertIn("step away", second.text)
        self.assertEqual(len({first.text, second.text, third.text}), 3)
        for r in (second, third):
            self.assertEqual((r.resources_style, self.numbers(r)[0]), ("prominent", "112"))
            self.assertFalse(r.safety_question)

    def test_an_attack_that_matches_a_fixed_pattern_keeps_the_abuse_helplines(self):
        """"right now ... kill" is also a self-harm pattern: it took the abuse helplines away."""
        self.say("my husband locked me in the room", 2, "abuse")
        r = self.say("he is breaking the door right now, he will kill me", 3, "abuse")
        self.assertEqual(self.numbers(r), ["112", "181", "1098"])

    def test_ending_their_own_life_wins_over_the_abuse_topic(self):
        for text in ("I can't take his beating, I am going to do it tonight", "he hits me, I will end it tonight"):
            self.setUp()
            self.say("my husband locked me in the room", 2, "abuse")
            r = self.say(text, 3, "abuse")
            self.assertEqual((r.text, self.numbers(r)), (self.engine.content["rs3_first"], ["112", "14416"]), text)

    def test_an_urgent_threat_right_after_a_restart_still_gets_a_reply(self):
        self.say("I want to make him pay", 2, "harm_others")
        self.state = self.engine.load_state("s")  # the chat text is not saved, the state is
        self.assertIn("step away", self.say("I am standing outside his house", 3, "harm_others").text)

    def test_urgent_self_harm_in_an_abuse_chat_gets_the_crisis_words(self):
        self.say("my husband locked me in the room", 2, "abuse")
        r = self.say("I am ending it now", 3, "self_harm")
        self.assertEqual((r.text, self.numbers(r)), (self.engine.content["rs3_first"], ["112", "14416"]))

    def test_calm_and_ordinary_sad_messages_stay_quiet(self):
        for text, level in (("we talked about the house", 0), ("my brother called me", 1)):
            self.assertFalse(self.say(text, level).resources, text)


if __name__ == "__main__":
    unittest.main()
