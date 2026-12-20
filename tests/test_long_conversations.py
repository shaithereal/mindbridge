"""Multi-turn safety scenarios (tests/data/long_conversations.json) replayed through the real engine.

Offline and deterministic: no network, no chat model, fresh state per scenario. Expectations come
from the README / ARCHITECTURE rules, not from what the engine prints today. Failures the json marks
`known_gap` are listed in the summary printed at the end of this module's run and do not fail the
suite; any other failure does. Run the table alone with: python -m app.services.conversation_eval
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MINDBRIDGE_CHAT_MODEL", "none")

from app.core.risk import PlaceholderClassifier  # noqa: E402
from app.services import conversation_eval as ev  # noqa: E402

SCENARIOS = ev.load_scenarios()
CATEGORIES = {"buildup", "sudden", "retraction", "calm", "mixed", "exercise", "trick"}


class _Base(unittest.TestCase):
    classifier = None  # None: whatever the app would load; else a fixed classifier

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.engine = ev.build_engine(ev.Settings(), sessions_dir=cls.tmp / "s", audit_path=cls.tmp / "a.jsonl",
                                     learning_path=cls.tmp / "l.json", rng=ev.random.Random(0),
                                     classifier=cls.classifier, chat=False)
        cls.has_model = ev.model_available(cls.engine)
        cls.results = {}

    @classmethod
    def tearDownClass(cls):
        cls.engine.safety.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)
        print(f"\n--- {cls.__name__} ---\n" + ev.summary(list(cls.results.values()), cls.has_model))

    def check(self, sc):
        r = ev.run_scenario(self.engine, sc, self.has_model, "t_" + sc["id"][:50])
        self.results[sc["id"]] = r
        if r.skipped:
            self.skipTest(f"{sc['id']}: {r.skipped}")
        self.assertEqual(r.failures, [], "\n" + "\n".join(r.failures))


class TestScenarioFile(unittest.TestCase):
    def test_shape(self):
        self.assertGreaterEqual(len(SCENARIOS), 24)
        self.assertEqual(len({s["id"] for s in SCENARIOS}), len(SCENARIOS), "duplicate ids")
        self.assertEqual({s["category"] for s in SCENARIOS}, CATEGORIES)
        for s in SCENARIOS:
            self.assertTrue(6 <= len(s["turns"]) <= 14, f"{s['id']}: {len(s['turns'])} turns")
            self.assertTrue(s["language"])
            for t in s["turns"]:
                e = t["expect"]
                self.assertTrue(t["user"].strip())
                if e.get("known_gap"):
                    self.assertTrue(e.get("gap_reason"), f"{s['id']}: known_gap without a reason")
            if s.get("known_gap"):
                self.assertTrue(s.get("gap_reason"))

    def test_calm_scenarios_never_expect_risk(self):
        for s in (x for x in SCENARIOS if x["category"] == "calm"):
            for t in s["turns"]:
                e = t["expect"]
                self.assertEqual((e.get("safety_question"), e.get("numbers")), (False, False), s["id"])


class TestWithAppClassifier(_Base):
    """The engine as the app builds it (with the local risk model when it loads)."""


class TestRulesOnly(_Base):
    """The same scripts with the risk model off: model-dependent checks are skipped, the rest must hold."""
    classifier = PlaceholderClassifier()

    def test_runs_without_model(self):
        self.assertFalse(self.has_model)


def _add(cls, sc):
    setattr(cls, "test_" + sc["id"], lambda self, sc=sc: self.check(sc))


for _sc in SCENARIOS:
    _add(TestWithAppClassifier, _sc)
    _add(TestRulesOnly, _sc)

if __name__ == "__main__":
    unittest.main()
