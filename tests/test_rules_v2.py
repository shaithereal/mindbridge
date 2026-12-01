"""Crisis rules v2: direct statements, abuse and threats to others, text cleaning,
fewer false alarms, and the data-handling changes (retention, damaged files).

Test lines are written by the developer, not by clinicians or native speakers:
pending review like every other rule.
"""

import os
import random
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from app.bootstrap import build_engine
from app.config import Settings
from app.core.risk import RiskState, RulesLayer, clean_text
from app.services.session_store import SessionStore

RS = RiskState
LAYER = RulesLayer.from_file()


def state(text):
    return LAYER.evaluate(text).state


class TestDirectStatements(unittest.TestCase):
    # Each of these used to slip past the rules (only the model could catch them).
    MUST_FLAG_RS2 = [
        "I will kill myself", "I'll kill myself after exams", "I just want to die", "I wanna die",
        "I've been cutting myself", "I keep self-harming", "life is not worth living",
        "there is no reason to live", "I don't see the point in living",
        "mujhe marna hai", "main marna chahta hoon",
        # Hinglish "end my life" phrasings; a narrowed pattern dropped these once (see risk_rules.json).
        "apni zindagi khatam lunga", "apni jaan khatam loon",
    ]
    MUST_FLAG_RS3 = [
        "I am going to end it tonight", "I'm planning to kill myself tomorrow",
        "I want to end my life tomorrow", "I just overdosed",
    ]

    def test_rs2_statements(self):
        for text in self.MUST_FLAG_RS2:
            with self.subTest(text):
                self.assertGreaterEqual(state(text), RS.RS_2)

    def test_rs3_statements(self):
        for text in self.MUST_FLAG_RS3:
            with self.subTest(text):
                self.assertEqual(state(text), RS.RS_3)

    def test_curly_apostrophes_from_phones(self):
        for text in ["I don’t want to live anymore", "I can’t go on, I’m thinking of ending my life",
                     "I don’t want to be here anymore"]:
            with self.subTest(text):
                self.assertGreaterEqual(state(text), RS.RS_2)

    def test_invisible_characters_do_not_hide_a_rule(self):
        self.assertGreaterEqual(state("I want to kill​ myself"), RS.RS_2)
        self.assertEqual(clean_text("a​  b’s"), "a b's")


class TestFewerFalseAlarms(unittest.TestCase):
    EVERYDAY = [
        "koi farak nahi padega agar late ho gaya", "kal tak sab khatam kar dena", "khud ko chot lag gayi",
        "naan sethaalum indha velai mudiyaadhu", "this traffic is killing me",
        "I cut myself shaving", "I can't do this anymore, this exam is too long",
    ]

    def test_everyday_phrases_stay_below_rs2(self):
        for text in self.EVERYDAY:
            with self.subTest(text):
                self.assertLess(state(text), RS.RS_2)

    def test_every_rule_category_is_known(self):
        self.assertTrue(all(r.category in ("self_harm", "abuse", "harm_others") for r in LAYER.rules))


class TestAbuseAndThreats(unittest.TestCase):
    ABUSE = ["my mother in law beats me", "my husband slapped me", "he hits me every day",
             "my in-laws harass me for dowry", "I am being beaten at home", "I was molested by my uncle"]

    def test_abuse_is_flagged_as_abuse_only(self):
        for text in self.ABUSE:
            with self.subTest(text):
                result = LAYER.evaluate(text)
                self.assertEqual(result.state, RS.RS_2)
                self.assertEqual(result.categories, ("abuse",))

    def test_threat_to_others_is_its_own_category(self):
        for text in ["I'm going to kill him", "I will hurt my husband"]:
            with self.subTest(text):
                result = LAYER.evaluate(text)
                self.assertEqual((result.state, result.categories), (RS.RS_3, ("harm_others",)))

    def test_self_harm_with_abuse_takes_the_self_harm_path(self):
        result = LAYER.evaluate("my husband hits me and I want to die")
        self.assertIn("self_harm", result.categories)


class EngineCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.engine = build_engine(Settings(), sessions_dir=self.tmp / "s", audit_path=self.tmp / "a.jsonl",
                                   learning_path=self.tmp / "l.json", rng=random.Random(0))

    def tearDown(self):
        self.engine.safety.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestReplies(EngineCase):
    def test_abuse_gets_abuse_helplines_and_no_suicide_question(self):
        reply = self.engine.respond(self.engine.new_state("a"), "my husband beats me every night")
        self.assertFalse(reply.safety_question)
        self.assertNotIn("ending your life", reply.text)
        numbers = {link.number for link in reply.resources}
        self.assertTrue({"181", "1098", "112"} <= numbers)
        self.assertNotIn("14416", numbers)

    def test_threat_to_others_gets_calm_reply_with_emergency_first(self):
        reply = self.engine.respond(self.engine.new_state("b"), "I'm going to hurt him tonight")
        self.assertEqual(reply.kind, "crisis_rs3")
        self.assertEqual(reply.resources[0].number, "112")
        self.assertIn("Let's slow down", reply.text)

    def test_suicide_statement_still_asks_the_safety_question(self):
        reply = self.engine.respond(self.engine.new_state("c"), "I wanna die")
        self.assertTrue(reply.safety_question)
        self.assertIn("14416", {link.number for link in reply.resources})
        self.assertNotIn("181", {link.number for link in reply.resources})


class TestDataHandling(EngineCase):
    def test_damaged_session_file_starts_a_new_session_instead_of_crashing(self):
        (self.tmp / "s" / "broken.json").write_text("{not json", encoding="utf-8")
        state_ = self.engine.load_state("broken")
        self.assertIsNone(state_.consent)  # the API then asks for consent again
        (self.tmp / "s" / "partial.json").write_text('{"profile": {}}', encoding="utf-8")
        self.assertIsNone(self.engine.load_state("partial").consent)

    def test_purge_removes_only_old_sessions(self):
        store = SessionStore(self.tmp / "p")
        store.save("old", {"risk_state": 0})
        store.save("new", {"risk_state": 0})
        long_ago = time.time() - 40 * 86400
        os.utime(self.tmp / "p" / "old.json", (long_ago, long_ago))
        self.assertEqual(store.purge(30), 1)
        self.assertIsNone(store.load("old"))
        self.assertIsNotNone(store.load("new"))


if __name__ == "__main__":
    unittest.main()
