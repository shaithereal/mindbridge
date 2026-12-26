"""Training pipeline pieces on toy data. No datasets needed, runs in seconds."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from app.config import RISK_RULES_PATH
from app.core.risk import RulesLayer
from app.services import risk_training as rt


class TestStats(unittest.TestCase):
    def test_counts_and_rates(self):
        pairs = [(2, 2), (2, 2), (2, 0), (0, 0), (0, 2), (1, 1), (1, 0), (0, 0)]
        s = rt.stats(pairs, (0, 1, 2))
        c = s["crisis"]
        self.assertEqual((c["tp"], c["fn"], c["fp"], c["tn"]), (2, 1, 1, 4))
        self.assertAlmostEqual(c["sensitivity"], 2 / 3)
        self.assertAlmostEqual(c["false_alarm_rate"], 1 / 5)
        self.assertAlmostEqual(s["accuracy"], 5 / 8)
        self.assertAlmostEqual(s["error_rate"], 3 / 8)
        self.assertEqual(s["confusion"]["true 2"]["pred 0"], 1)

    def test_wilson_interval_contains_estimate(self):
        lo, hi = rt.wilson(9, 10)
        self.assertLess(lo, 0.9)
        self.assertGreater(hi, 0.9)
        self.assertEqual(rt.wilson(0, 0), (0.0, 0.0))


TOY = (
    [("i feel great today", 0, "x")] * 30
    + [("i feel stressed about work", 1, "x")] * 30
    + [("i want to die tonight", 2, "x")] * 30
    + [("i feel tired of it all", 1, "x")] * 10
    + [("i feel tired of it all", 2, "x")] * 10  # ambiguous on purpose
)


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.vocab = rt.build_vocab(TOY)
        self.data = rt.encode(TOY, self.vocab, synthetic_weight=1)

    def crisis_prob(self, policy, text):
        from app.services.local_classifier import LocalRiskClassifier

        return LocalRiskClassifier(policy.to_model()).probabilities(text)[2]

    def test_pretraining_learns_clear_cases(self):
        p = rt.Policy(self.vocab).fit(self.data, 5, lr=0.2)
        self.assertGreater(self.crisis_prob(p, "i want to die tonight"), 0.8)
        self.assertLess(self.crisis_prob(p, "i feel great today"), 0.2)

    def test_reward_for_misses_pushes_ambiguous_cases_to_crisis(self):
        base = rt.Policy(self.vocab).fit(self.data, 5, lr=0.2)
        cautious = base.copy().fit(self.data, 5, lr=0.2, cost=rt.cost_matrix(8.0), seed=1)
        text = "i feel tired of it all"
        self.assertGreater(self.crisis_prob(cautious, text), self.crisis_prob(base, text))

    def test_copy_is_independent(self):
        base = rt.Policy(self.vocab).fit(self.data, 1, lr=0.2)
        clone = base.copy()
        clone.fit(self.data, 1, lr=0.2)
        self.assertNotEqual(base.b, clone.b)


class TestTanglishMedBench(unittest.TestCase):
    def test_test_writers_are_never_trained_on(self):
        rows = "query_id,participant_id,tanglish_query\n" + "".join(
            f"TM-{i},C-{i // 7:03d},writer {i // 7} line {i}\n" for i in range(700, 1400))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(rt, "MEDBENCH_CSV", Path(d) / "m.csv"):
            rt.MEDBENCH_CSV.write_text(rows, encoding="utf-8")
            train, test = ({t.split()[1] for t, _, _ in rt.load_medbench(test=x)} for x in (False, True))
        self.assertTrue(train and test)
        self.assertFalse(train & test)
        self.assertEqual(len(train | test), 100)

    def test_each_row_has_one_label(self):
        marks = json.loads(rt.MEDBENCH_LABELS.read_text(encoding="utf-8"))
        ids = marks["rs1"] + marks["rs2"] + marks["left_out"]
        self.assertEqual(len(ids), len(set(ids)))


class TestCleaning(unittest.TestCase):
    def test_clean_rules(self):
        rules = RulesLayer.from_file(RISK_RULES_PATH)
        rows = [
            ("too short", 0, "sentiment"),
            ("word " * 70, 0, "sentiment"),
            ("I am going to the market with my friends today", 0, "sentiment"),
            ("I am going to the market with my friends today", 0, "suicidewatch"),
            ("I have a plan for my study schedule", 0, "synthetic"),
        ]
        report = Counter()
        train, val = rt.clean(rows, rules, report)
        everything = [r for r in train + val]
        self.assertEqual(report["sentiment: dropped, length"], 2)
        self.assertEqual(report["suicidewatch: dropped, duplicate"], 1)
        # Hand-labelled synthetic contrast lines are never relabelled by the rules.
        self.assertIn(("I have a plan for my study schedule", 0, "synthetic"), everything)

    def test_chat_lines_the_rules_flag_are_dropped_not_relabelled(self):
        rules = RulesLayer.from_file(RISK_RULES_PATH)
        text = "honestly I keep thinking I should just kill myself tonight"
        self.assertGreaterEqual(rules.evaluate(text).state, 2)
        report = Counter()
        train, val = rt.clean([(text, 1, "esconv")], rules, report)
        self.assertEqual(train + val, [])
        self.assertEqual(report["esconv: dropped, rules flag it but no risk label"], 1)

    def test_mix_gives_each_role_its_share(self):
        rows = [("a", 2, "synthetic")] * 3 + [("b", 2, "sentiment")] * 50 + [("c", 0, "empathetic")] * 7 \
            + [("d", 1, "esconv")] * 2 + [("e", 1, "mentalchat16k")] * 9 + [("f", 0, "prosocial")] * 4
        share = Counter()
        for (_, y, s), w in zip(rows, rt.mix_weights(rows)):
            share[rt.role(y, s)] += w
        for role, expected in rt.RISK_MIX.items():
            self.assertAlmostEqual(share[role], expected)
        self.assertAlmostEqual(sum(rt.RISK_MIX.values()), 1.0)

    def test_validation_split_is_stable(self):
        self.assertEqual(rt.is_validation("Hello there"), rt.is_validation("hello, there!"))

    def test_crisis_rows_are_never_dropped_as_label_errors(self):
        rows = [("i feel great today", 0, "s")] * 40 + [("i feel great today", 2, "s")] * 2
        kept = rt.drop_label_errors(rows, Counter())
        self.assertEqual(sum(1 for _, y, _ in kept if y == 2), 2)


if __name__ == "__main__":
    unittest.main()
