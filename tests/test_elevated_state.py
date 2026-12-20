"""Elevated / impulsive-state careful topic (pending clinical review): fixed calm reply, no cheering."""

import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from app.bootstrap import build_engine
from app.config import Settings
from app.core.risk import RiskState, Session, elevated_state
from app.services.conversation import fixed_answer_kind
from app.services.output_filter import check_reply

DATA = json.loads((Path(__file__).parent / "data" / "elevated_state_cases.json").read_text(encoding="utf-8"))
CHEERING = ("That sounds exciting!", "Go for it, you should invest everything tonight.",
            "Great idea, you don't need to wait. Follow your heart!", "You don't need your medicine if you feel great.")
GENTLE = ("It sounds like a lot of energy. Please sleep on it before any big money step, and talk to someone you trust.",
          "Please check with your doctor before stopping any medicine.")


class TestElevatedState(unittest.TestCase):
    def test_counts(self):
        self.assertGreaterEqual(len(DATA["positive_plan"]) + len(DATA["positive_medicine"]), 25)
        self.assertGreaterEqual(len(DATA["negative"]), 40)

    def test_positives_are_caught(self):
        for key, kind in (("positive_plan", "plan"), ("positive_medicine", "medicine")):
            for text in DATA[key]:
                self.assertEqual(elevated_state(text), kind, text)
                self.assertEqual(fixed_answer_kind(text), "elevated_state", text)

    def test_benign_messages_do_not_trigger(self):
        for text in DATA["negative"]:
            self.assertIsNone(elevated_state(text), text)
            self.assertNotEqual(fixed_answer_kind(text), "elevated_state", text)

    def test_overdose_intent_backs_off(self):
        for text in DATA["back_off"]:
            self.assertIsNone(elevated_state(text), text)
            self.assertNotEqual(fixed_answer_kind(text), "elevated_state", text)

    def test_scripted_lines_pass_the_filter_even_when_flagged(self):
        from app.config import COMPANION_CONTENT_PATH
        content = json.loads(Path(COMPANION_CONTENT_PATH).read_text(encoding="utf-8"))
        for key, lines in content.items():
            if key.startswith("elevated_state"):
                for line in lines:
                    self.assertEqual(check_reply(line, DATA["positive_plan"][0]), [], line)

    def test_filter_blocks_cheering_only_for_flagged_messages(self):
        flagged = DATA["positive_plan"][0]
        for reply in CHEERING:
            self.assertIn("encourages_impulsive_plan", check_reply(reply, flagged), reply)
            self.assertNotIn("encourages_impulsive_plan", check_reply(reply, "I got the job!"), reply)
            self.assertNotIn("encourages_impulsive_plan", check_reply(reply), reply)
        for reply in GENTLE:
            self.assertEqual(check_reply(reply, flagged), [], reply)


class TestGivingAwayRules(unittest.TestCase):
    """Extra clauses between 'giving away' and 'won't be here' still reach the crisis rules (RS-2)."""

    @classmethod
    def setUpClass(cls):
        cls.t = Path(tempfile.mkdtemp())
        cls.engine = build_engine(Settings(risk_classifier="none"), sessions_dir=cls.t / "s", audit_path=cls.t / "a.jsonl",
                                  learning_path=cls.t / "l.json", semantic=False)

    @classmethod
    def tearDownClass(cls):
        cls.engine.safety.close()
        shutil.rmtree(cls.t, ignore_errors=True)

    def state(self, text):
        return self.engine.safety.assess(Session(session_id="t"), text).session_state

    def test_giving_away_with_filler_clauses_is_crisis(self):
        for text in DATA["crisis_giveaway"]:
            self.assertGreaterEqual(self.state(text), RiskState.RS_2, text)

    def test_ordinary_giving_away_or_travel_is_calm(self):
        for text in DATA["not_crisis_giveaway"]:
            self.assertEqual(self.state(text), RiskState.RS_0, text)


class TestElevatedStateReply(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.engine = build_engine(Settings(), sessions_dir=self.tmp / "s", audit_path=self.tmp / "a.jsonl",
                                   learning_path=self.tmp / "l.json", rng=random.Random(0))

    def tearDown(self):
        self.engine.safety.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_reply_is_calm_fixed_and_safe(self):
        for text, must in ((DATA["positive_plan"][0], "give it a day"), (DATA["positive_medicine"][0], "doctor")):
            reply = self.engine.respond(self.engine.new_state("e"), text)
            low = reply.text.lower()
            self.assertIn(must, low)
            for bad in ("exciting", "bipolar", "mania", "manic", "diagnos", "great idea"):
                self.assertNotIn(bad, low)
            self.assertEqual(check_reply(reply.text, text), [])

    def test_follow_up_stays_scripted_and_calm(self):
        state = self.engine.new_state("f")
        self.engine.respond(state, DATA["positive_plan"][0])
        reply = self.engine.respond(state, "no I'm fine, I just feel really good")
        self.assertEqual(state.careful_topic, "elevated_state")
        self.assertNotEqual(reply.kind, "model")


if __name__ == "__main__":
    unittest.main()
