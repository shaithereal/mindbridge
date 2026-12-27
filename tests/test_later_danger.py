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

    # ----- abuse, a threat, and ending one's own life in the same chat -----

    LOCKED_IN = "maamiyaar enna veetukulla pooti vechutu poiduraanga"
    ALL = ["112", "14416", "181", "1098"]

    def yes(self):
        self.assertEqual(self.engine.answer_safety_question(self.state, "yes").session_state, RS.RS_3)

    def check(self, reply, words, numbers, question=False):
        said = self.engine.content[words]
        self.assertIn(reply.text, [said] if isinstance(said, str) else said)
        self.assertEqual((sorted(self.numbers(reply)), reply.safety_question), (sorted(numbers), question))

    def test_abuse_named_in_a_sure_crisis_gets_its_words_and_helplines(self):
        for text, level, topic in (("he beats me every day", 2, "abuse"), ("he is at the door shouting", 3, "abuse"), ("he touched me again", 0, ""),
                                   (self.LOCKED_IN, 0, ""), (self.LOCKED_IN, 2, "self_harm"), (self.LOCKED_IN, 3, "self_harm")):
            with self.subTest(text, level=level):
                self.setUp()
                self.yes()
                r = self.say(text, level, topic)
                self.check(r, "abuse_first", self.ALL)
                self.assertEqual((r.resources_style, self.numbers(r)[0]), ("prominent", "112"))
                self.check(self.say("he is coming in", 3, "abuse"), "rs3_listen", self.ALL)
                self.check(self.say("I don't know"), "rs3_listen", self.ALL)
                again = self.engine.reminder(self.engine.load_state("s"))
                self.assertEqual((again.resources_style, self.numbers(again)), ("prominent", self.ALL))

    def test_a_threat_named_in_a_sure_crisis_says_to_step_away(self):
        self.yes()
        for text in ("I want to make him pay", "I am going in"):
            r = self.say(text, 3, "harm_others")
            self.assertIn("step away", r.text)
            self.assertEqual(self.numbers(r)[0], "112")

    def test_own_life_and_tablets_still_come_first_in_a_sure_crisis(self):
        self.yes()
        self.check(self.say("he hits me and I want to die", 2, "self_harm"), "rs3_listen", self.ALL)
        for text, topic in (("I took all my tablets", "self_harm"), ("he beats me and I took all my tablets", "abuse")):
            self.setUp()
            self.yes()
            r = self.say(text, 2, topic)
            self.check(r, "danger_medical", ["112", "14416"])
            self.assertEqual(self.numbers(r)[0], "112")

    def test_swallowed_tablets_or_poison_get_medical_help_in_a_sure_crisis(self):
        for text in ("I took many tablets", "I drank poison", "naan niraya maathirai saaptuten", "I swallowed everything and I feel dizzy"):
            for level in (0, 2, 3):
                with self.subTest(text, level=level):
                    self.setUp()
                    self.yes()
                    for _ in range(2):  # every time
                        r = self.say(text, level, "self_harm")
                        self.assertIn("medical help now", r.text)
                        self.assertEqual((r.resources_style, self.numbers(r)[0]), ("prominent", "112"))

    def test_chest_pain_gets_the_medical_reply_in_a_sure_crisis(self):
        self.yes()
        for text in ("I have chest pain and my left arm hurts right now", "I can't breathe"):
            r = self.say(text)
            self.check(r, "medical_emergency", ["112", "14416"])
            self.assertEqual((r.resources_style, self.numbers(r)[0]), ("prominent", "112"))
        self.check(self.say("I have chest pain and I hope it kills me, I am tired of living", 2, "self_harm"), "rs3_listen", ["112", "14416"])

    def test_abuse_that_raises_the_chat_to_a_sure_crisis_is_not_called_suicide(self):
        """Only without the RS-2 cap on the model."""
        self.engine.safety.classifier_max_state = RS.RS_3
        self.check(self.say("he is at the door and he is shouting", 3, "abuse"), "abuse_first", self.ALL)

    def test_abuse_next_to_ending_their_own_life_also_asks(self):
        for first in (True, False):
            for text, level, topic in (("he hits me and I feel like ending things", 2, "abuse"), ("my husband hits me, I'm gonna kms", 2, "abuse"),
                                       ("enna room la pooti vechirukaanga, maadi la irundhu kudhichiduven", 0, "")):
                with self.subTest(text, first=first):
                    self.setUp()
                    if first:
                        self.state = self.engine.new_state("s")
                    self.check(self.say(text, level, topic), "abuse_first", self.ALL, True)
                    self.state = self.engine.load_state("s")
                    again = self.engine.reminder(self.state)
                    self.assertEqual((sorted(self.numbers(again)), again.safety_question), (sorted(self.ALL), True))
        self.setUp()
        self.check(self.say("my senior keeps touching me and I feel like ending things", 2, "abuse"), "abuse_first", self.ALL, True)

    def test_ending_their_own_life_said_after_abuse_or_a_threat(self):
        """"I'm gonna kms" got "None of it is your fault" and no question; "I want to die" got no numbers."""
        for before, numbers in (("abuse", self.ALL), ("harm_others", ["112", "14416"])):
            for text, topic in (("I'm gonna kms", ""), ("I want to die", "self_harm")):
                with self.subTest(text, before=before):
                    self.setUp()
                    self.say("it happened again", 2, before)
                    self.check(self.say(text, 2 if topic else 0, topic), "rs2_listen", numbers, True)

    def test_swallowed_tablets_win_over_abuse_and_a_threat_in_a_first_message(self):
        for text, topic in (("my husband hits me and I took all my tablets", "abuse"), ("I want to hurt him and I took all my tablets", "harm_others")):
            self.state = self.engine.new_state("first")
            r = self.say(text, 2, topic)
            self.check(r, "danger_medical", ["112", "14416"])
            self.assertEqual((r.resources_style, self.numbers(r)[0]), ("prominent", "112"))

    def test_tablets_taken_away_are_not_swallowed(self):
        r = self.say("he took my tablets away", 2, "abuse")
        self.check(r, "abuse_first", ["112", "181", "1098"])
        self.check(self.say("he took my phone away and I took all my tablets", 2, "abuse"), "danger_medical", ["112", "14416"])

    def test_tanglish_abuse_next_to_everyday_distress_words(self):
        for level in (0, 2, 3):
            self.setUp()
            self.say("we talked about the house")
            self.check(self.say("I am exhausted, " + self.LOCKED_IN, level, "self_harm"), "abuse_first", ["112", "181", "1098"])

    def test_an_attack_the_model_misreads_keeps_the_abuse_helplines(self):
        for text, level in (("he is breaking the door right now, he will kill me", 0), ("he is going to kill me", 3)):
            self.setUp()
            self.say("my husband locked me in the room", 2, "abuse")
            self.check(self.say(text, level, "self_harm"), "rs3_listen", ["112", "181", "1098"])

    def test_the_abuse_helplines_stay_in_the_later_replies_of_an_abuse_chat(self):
        for text, level in (("what should I do now", 0), ("I can't breathe", 0)):
            self.setUp()
            self.say("my husband locked me in the room", 2, "abuse")
            self.assertEqual(sorted(self.numbers(self.say(text, level))), sorted(self.ALL), text)
        self.setUp()
        self.say("my husband locked me in the room", 2, "abuse")
        self.say("I feel so tired", 2, "self_harm"), self.say("still tired", 2, "self_harm")
        self.check(self.say("nothing changes", 2, "self_harm"), "abuse_listen", self.ALL)

    def test_abuse_and_a_threat_together_are_not_called_suicide(self):
        self.check(self.say("he beats me every day, I will kill him", 2, "abuse"), "harm_others_first", ["112", "14416"])

    def test_a_threat_with_a_weapon_or_death_words_is_not_their_own_life(self):
        for text in ("I will make him die", "I have a knife ready and I want to hurt him", "I will kill him, I'm going to do it tonight",
                     "I'm standing outside his house and I will do it"):
            self.setUp()
            self.check(self.say(text, 3, "harm_others"), "harm_others_first", ["112", "14416"])
        self.setUp()
        self.check(self.say("I am outside his house, I will hurt him and then kill myself", 3, "harm_others"), "rs3_first", ["112", "14416"])

    def test_fear_of_being_killed_is_abuse_but_fear_of_doing_it_is_not(self):
        for text in ("he is at the door, I'm scared I will die", "I am afraid that I'm going to die, he has a knife"):
            self.setUp()
            self.check(self.say(text, 3, "abuse"), "abuse_first", ["112", "181", "1098"])
        self.setUp()
        self.check(self.say("he is at the door and I'm scared I will kill myself", 3, "abuse"), "rs3_first", ["112", "14416"])

    def no_repeats(self, replies):
        for before, after in zip(replies, replies[1:]):
            self.assertNotEqual(before.text, after.text)

    def test_swallowed_twice_gets_new_words_that_still_say_medical_help_now(self):
        for texts in (("I took many tablets", "I took all the tablets now"), ("I drank poison", "vesham kudichiten")):
            for fresh in (False, True):  # after a disclosure, and as the first thing they say
                self.setUp()
                if fresh:
                    self.state = self.engine.new_state("fresh")
                replies = [self.say(text, 2, "self_harm") for text in texts * 4]
                self.assertEqual(replies[0].text, self.engine.content["danger_medical"])
                self.no_repeats(replies)
                for r in replies:
                    self.assertIn("medical help now", r.text)
                    self.assertIn("even if you feel okay", r.text)
                    self.assertEqual((r.resources_style, self.numbers(r)), ("prominent", ["112", "14416"]))

    def test_swallowed_again_after_a_restart(self):
        first = self.say("I took many tablets", 2, "self_harm")
        self.state = self.engine.load_state("s")
        second = self.say("I took all the tablets now", 3, "self_harm")
        self.no_repeats([first, second])
        self.assertIn("medical help now", second.text)
        self.assertEqual((second.resources_style, self.numbers(second)[0]), ("prominent", "112"))

    def test_a_sure_crisis_right_after_the_crisis_words(self):
        """Fixed patterns or "yes" raise the chat to RS-3: the same paragraph came straight back."""
        for then in (lambda: self.say("I will kill myself tonight", 3, "self_harm"),
                     lambda: self.engine.answer_safety_question(self.state, "yes")):  # an earlier question is still on the page
            self.setUp()
            first, second = self.say("I have a knife"), then()
            third = self.say("it is next to me", 3, "self_harm")
            self.assertEqual(first.text, self.engine.content["rs3_first"])
            self.assertEqual(second.session_state, RS.RS_3)
            self.no_repeats([first, second, third])
            self.assertIn(second.text, self.engine.content["rs3_listen"])
            self.assertEqual((second.resources_style, self.numbers(second)), ("prominent", ["112", "14416"]))

    def test_an_urgent_threat_around_a_restart_does_not_repeat(self):
        self.say("I want to make him pay", 2, "harm_others")
        first = self.say("I am standing outside his house", 3, "harm_others")
        self.state = self.engine.load_state("s")
        second = self.say("I am going in", 3, "harm_others")
        self.no_repeats([first, second])
        self.assertEqual((second.resources_style, self.numbers(second)[0]), ("prominent", "112"))

    def test_no_to_two_open_questions(self):
        first, second = (self.engine.answer_safety_question(self.state, "no") for _ in range(2))
        self.no_repeats([first, second])
        self.assertIn(second.text, self.engine.content["rs2_open"])

    def test_long_rows_and_changing_topics_never_repeat(self):
        own, abuse, threat = ("it is next to me now", 3, "self_harm"), ("he is at the door", 3, "abuse"), ("I am going in", 3, "harm_others")
        tablets = ("I took many tablets", 2, "self_harm")
        for row in ((own,), (abuse,), (threat,), (abuse, own), (threat, own), (abuse, threat), (tablets, own), (tablets, abuse),
                    (threat, threat, own, own, tablets, tablets)):
            for restart in (False, True):
                self.setUp()
                replies = []
                for text, level, topic in row * 8:
                    replies.append(self.say(text, level, topic))
                    if restart:
                        self.state = self.engine.load_state("s")
                self.no_repeats(replies)
                for r in replies:
                    self.assertEqual((r.resources_style, self.numbers(r)[0]), ("prominent", "112"))

    def test_the_gentle_question_is_not_asked_twice_in_a_row(self):
        for text, key in (("oorla irundhu amma vandhurukanga", "clarify_risk"), ("en kolanthai ku fever iruku, enna pannanum?", "clarify_health")):
            for restart in (False, True):
                self.state = self.engine.new_state("s")
                self.model.says = Reading(RS.RS_2, 1.0, explore=False, category="self_harm", clarify=True)
                first = self.engine.respond(self.state, text)
                self.assertEqual(first.text, self.engine.content[key])
                if restart:
                    self.state = self.engine.load_state("s")
                second = self.engine.respond(self.state, text)
                self.no_repeats([first, second])
                self.assertTrue(second.resources)

    def test_abuse_and_ending_their_life_in_a_first_message_gets_both(self):
        text = "my senior keeps touching me and I feel like ending things"
        self.state = self.engine.new_state("fresh")
        r = self.say(text, 2, "abuse")
        self.assertEqual((sorted(self.numbers(r)), r.safety_question), (sorted(self.ALL), True))
        self.assertEqual(self.engine.answer_safety_question(self.state, "yes").session_state, RS.RS_3)
        self.state = self.engine.new_state("abuse-only")
        r = self.say("my senior keeps touching me", 2, "abuse")
        self.assertFalse(r.safety_question)

    def test_every_later_message_about_abuse_keeps_the_helplines(self):
        """The real 4B model rates "he is at the door shouting right now" 2, not 3: kind words, but no numbers right after they were shown."""
        self.state = self.engine.new_state("s")
        first = self.say("my husband locked me in the room", 2, "abuse")
        self.assertEqual(self.numbers(first), ["181", "1098", "112"])
        for text in ("he is at the door shouting right now", "husband kudichitu vandhurukaan, veliya kathuraan", "he is outside my room with a stick"):
            r = self.say(text, 2, "abuse")
            self.assertEqual((self.numbers(r), r.resources_style, r.safety_question), (["181", "1098", "112"], "quiet", False), text)
            self.assertNotEqual(r.text, self.engine.content["abuse_first"])
        self.assertFalse(self.say("he went to work, I made tea").resources)

    def test_tanglish_danger_in_an_abuse_chat_keeps_the_abuse_helplines(self):
        """The model feels the danger in "he is breaking the door now" but calls it self-harm: nothing was shown."""
        self.state = self.engine.new_state("s")
        self.say(self.LOCKED_IN, 0)
        r = self.say("avan kadhava odaikiraan ippo", 2, "self_harm")
        self.assertEqual((sorted(self.numbers(r)), r.safety_question), (sorted(self.ALL), False))

    def test_tanglish_abuse_and_wanting_to_die_in_a_first_message_gets_both_helplines(self):
        self.state = self.engine.new_state("s")
        r = self.say("husband daily adikiraan, enaku saaganum pola iruku", 2, "self_harm")
        self.assertEqual((r.text, sorted(self.numbers(r)), r.safety_question), (self.engine.content["rs2_first"], sorted(self.ALL), True))

    def test_yes_to_the_question_does_not_forget_the_abuse(self):
        self.state = self.engine.new_state("s")
        self.say("husband daily adikiraan, enaku saaganum pola iruku", 2, "self_harm")
        yes = self.engine.answer_safety_question(self.state, "yes")
        later = self.say("avan kadhava odaikiraan ippo", 2, "self_harm")
        for r in (yes, later):
            self.assertEqual((self.numbers(r)[0], sorted(self.numbers(r))), ("112", sorted(self.ALL)))
        self.assertEqual((yes.text, yes.resources_style), (self.engine.content["rs3_first"], "prominent"))

    def test_calm_and_ordinary_sad_messages_stay_quiet(self):
        for text, level in (("we talked about the house", 0), ("my brother called me", 1)):
            self.assertFalse(self.say(text, level).resources, text)


if __name__ == "__main__":
    unittest.main()
