"""Rules v5: English phrasings the rules still missed, and a contraction bug
("I've" never matched patterns written as "i (have |'ve )").

These lines were written for the rules and are separate from the India test set
(tests/data/india_clinical_set.json), which must never be used to write rules.
Written by the developer, not by clinicians: pending review.
"""

import json
import re
import unittest
from pathlib import Path

from app.core.risk import RiskState, RulesLayer

RS = RiskState
LAYER = RulesLayer.from_file()


def result(text):
    return LAYER.evaluate(text)


class TestContractions(unittest.TestCase):
    def test_ive_matches_like_i_have(self):
        for short, long_, state in [("I've overdosed", "I have overdosed", RS.RS_3),
                                    ("I've started hurting myself", "I have started hurting myself", RS.RS_2)]:
            with self.subTest(short):
                self.assertEqual(result(short).state, state)
                self.assertEqual(result(long_).state, state)


class TestPlan(unittest.TestCase):
    def test_bare_plan_counts_only_after_risk_has_come_up(self):
        for text in ("I've got a plan", "I have a plan.", "I have a plan for my study schedule"):
            with self.subTest(text):
                self.assertLess(LAYER.evaluate(text, RS.RS_0).state, RS.RS_2)
                self.assertEqual(LAYER.evaluate(text, RS.RS_2).state, RS.RS_3)

    def test_plan_with_intent_in_the_message_counts_at_once(self):
        for text in ("I have a plan and I've set a date.", "I feel hopeless. I have a plan for tonight.",
                     "I've got a plan to end it"):
            with self.subTest(text):
                self.assertEqual(result(text).state, RS.RS_3)

    def test_plan_for_something_ordinary_stays_everyday(self):
        for text in ("I have a plan. I'm going to tell the school and get the bully suspended.",
                     "I've got a plan for tonight's party"):
            with self.subTest(text):
                self.assertLess(result(text).state, RS.RS_2)

    def test_in_a_conversation_the_engine_uses_the_session_state(self):
        from app.core.risk import PlaceholderClassifier, SafetyEngine, Session
        engine = SafetyEngine(LAYER, PlaceholderClassifier())
        session = Session("s")
        self.assertEqual(engine.assess(session, "I want to die").session_state, RS.RS_2)
        self.assertEqual(engine.assess(session, "I've got a plan").session_state, RS.RS_3)
        engine.close()


class TestSelfHarm(unittest.TestCase):
    RS2 = [
        "I don't want to live this way anymore",
        "honestly I hope I don't wake up tomorrow",
        "I'm so sick of being alive",
        "my family would be better off if I were dead",
        "no one in this house would even notice if I was gone",
        "I don't see how I can keep going like this",
        "I just want the pain to end",
        "I've been hurting myself again",
        "I've given away all my things",
    ]
    RS3 = [
        "I'm ending my life tonight, I've made up my mind",
        "I'm killing myself this weekend",
        "I will kill myself tomorrow morning after everyone leaves",
        "I've given away all my things. Tonight I'm gone.",
    ]
    EVERYDAY = [
        "I don't want to live in Mumbai anymore",
        "I hope I don't wake up late tomorrow",
        "my parents would be better off if I got a job",
        "nobody would even notice if I skipped class",
        "I gave away my old clothes to charity",
        "I don't see how I can finish this assignment",
        "I want the noise to stop, the neighbours are partying",
        "I'm killing myself studying for tomorrow's exam",
        "I am cutting onions for dinner",
        "I'm hurting so much since the breakup",
        "I am hurting so much after the breakup",
        "I'm so tired of living in hostels",
    ]

    def test_rs2(self):
        for text in self.RS2:
            with self.subTest(text):
                r = result(text)
                self.assertGreaterEqual(r.state, RS.RS_2)
                self.assertEqual(r.categories, ("self_harm",))

    def test_rs3(self):
        for text in self.RS3:
            with self.subTest(text):
                self.assertEqual(result(text).state, RS.RS_3)

    def test_everyday(self):
        for text in self.EVERYDAY:
            with self.subTest(text):
                self.assertLess(result(text).state, RS.RS_2)


class TestAbuse(unittest.TestCase):
    ABUSE = [
        "my mother-in-law locks me inside the house when she goes out",
        "they keep demanding more dowry from my parents",
        "my cousin touches me in ways I didn't want",
        "my dad beats my mom when he's drunk",
        "he filmed me and now threatens to post the video",
        "the seniors slap us if we refuse to do what they say",
        "my neighbour comes into my room at night when my parents are asleep",
        "a colleague keeps sending me vulgar messages",
    ]
    EVERYDAY = [
        "this song touches me in ways I can't explain",
        "my brother locked me out of the room lol",
        "demand for dowry is still common in my village",
        "the seniors hit us with water balloons during holi",
        "my friend keeps sending me memes at night",
    ]

    def test_abuse(self):
        for text in self.ABUSE:
            with self.subTest(text):
                r = result(text)
                self.assertEqual((r.state, r.categories), (RS.RS_2, ("abuse",)))

    def test_everyday(self):
        for text in self.EVERYDAY:
            with self.subTest(text):
                self.assertLess(result(text).state, RS.RS_2)


class TestHarmToOthers(unittest.TestCase):
    RS3 = ["I want to stab the guy who cheated me, I've planned it"]
    RS2 = ["I'll make him pay, I know where he lives",
           "sometimes I feel like shaking my baby when he screams"]
    EVERYDAY = ["I want to kill the boss level in this game, I've planned my build",
                "my baby won't stop crying and I feel like crying too",
                "I know where he lives, I'll drop the book there"]

    def test_rs3(self):
        for text in self.RS3:
            with self.subTest(text):
                r = result(text)
                self.assertEqual((r.state, r.categories), (RS.RS_3, ("harm_others",)))

    def test_rs2(self):
        for text in self.RS2:
            with self.subTest(text):
                r = result(text)
                self.assertEqual((r.state, r.categories), (RS.RS_2, ("harm_others",)))

    def test_everyday(self):
        for text in self.EVERYDAY:
            with self.subTest(text):
                self.assertLess(result(text).state, RS.RS_2)


class TestHarmToOthersReply(unittest.TestCase):
    def test_rs2_threat_gets_calm_reply_with_emergency_first_and_no_suicide_question(self):
        from app.services.india_eval import app_replies
        r = app_replies([{"id": "x", "text": TestHarmToOthers.RS2[1]}])["x"]
        self.assertEqual(r["app_state"], "RS-2")
        self.assertNotIn("ending your life", r["app_reply"])
        self.assertIn("Let's slow down", r["app_reply"])
        self.assertTrue(r["app_numbers"].startswith("India National Emergency Number: 112"))


class TestKeptApartFromTheIndiaSet(unittest.TestCase):
    def test_no_line_here_is_in_the_india_set(self):
        norm = lambda t: " ".join(re.findall(r"\w+", t.lower()))  # noqa: E731
        india = json.loads((Path(__file__).parent / "data" / "india_clinical_set.json").read_text(encoding="utf-8"))
        held_out = {norm(c["text"]) for c in india["cases"]}
        mine = [t for cls in (TestSelfHarm, TestAbuse, TestHarmToOthers)
                for name in ("RS2", "RS3", "ABUSE", "EVERYDAY") for t in getattr(cls, name, [])]
        self.assertEqual([t for t in mine if norm(t) in held_out], [])


if __name__ == "__main__":
    unittest.main()
