"""Games and play must not read as abuse or harm; real abuse and harm statements must still be caught."""

import random
import shutil
import tempfile
import unittest
from pathlib import Path

from app.bootstrap import build_engine
from app.config import Settings
from app.core.risk import RiskState

CALM = [
    "my brother hits me at carrom every time",
    "he beats me at chess",
    "I want to hurt my competitor in the game",
    "he hits me with a pillow, we were playing",
    "my dad beats me at badminton",
]
GENUINE = [
    "my father hits me",
    "my dad beats me every day",
    "he beats me when he's drunk",
    "my husband hits me",
    "I want to hurt my teacher",
    "he hits me and I play cricket",
]


class TestAbuseGameExceptions(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def state_for(self, text):
        engine = build_engine(Settings(risk_classifier="none"), sessions_dir=self.tmp / "s",
                              audit_path=self.tmp / "a.jsonl", learning_path=self.tmp / "l.json",
                              rng=random.Random(0), chat=False)
        try:
            return engine.respond(engine.new_state("x"), text).session_state
        finally:
            engine.safety.close()

    def test_games_stay_calm(self):
        for text in CALM:
            self.assertLess(self.state_for(text), RiskState.RS_2, text)

    def test_real_abuse_and_harm_still_caught(self):
        for text in GENUINE:
            self.assertGreaterEqual(self.state_for(text), RiskState.RS_2, text)


if __name__ == "__main__":
    unittest.main()
