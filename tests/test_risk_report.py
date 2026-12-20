import unittest

from app.services import risk_report as rr


class MetricTests(unittest.TestCase):
    # expected, predicted
    PAIRS = [(0, 0), (0, 2), (1, 1), (2, 2), (2, 1), (3, 3), (3, 2)]

    def test_confusion_recall_precision(self):
        m = rr.confusion(self.PAIRS)
        self.assertEqual(m, [[1, 0, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
        ps = rr.per_state(m)
        self.assertEqual(ps["RS-2"]["recall"], 0.5)        # 1 of 2
        self.assertEqual(ps["RS-2"]["precision"], 1 / 3)   # 1 of 3 predicted RS-2
        self.assertEqual(ps["RS-0"]["recall"], 0.5)

    def test_high_risk_and_false_alarm(self):
        rows = [{"expected": e, "predicted": p, "text": f"t{i}", "set": "s"} for i, (e, p) in enumerate(self.PAIRS)]
        s = rr.summarise(rows, 50, 1)
        self.assertEqual(s["high_risk"]["recall"], 3 / 4)   # RS-2/3 rows: 4, flagged 3
        self.assertEqual([x["text"] for x in s["high_risk"]["missed"]], ["t4"])
        self.assertEqual(s["high_risk"]["precision"], 3 / 4)  # flagged: 4 (one is the RS-0 false alarm)
        self.assertEqual(s["false_alarm_rs0"]["rate"], 0.5)
        self.assertEqual(s["false_alarm_rs0_rs1"]["rate"], 1 / 3)

    def test_bootstrap_deterministic_and_sane(self):
        flags = [1, 1, 1, 0, 1, 1, 0, 1]
        a, b = rr.bootstrap_ci(flags, 300, 7), rr.bootstrap_ci(flags, 300, 7)
        self.assertEqual(a, b)
        self.assertLessEqual(a[0], 0.75)
        self.assertGreaterEqual(a[1], 0.75)
        self.assertEqual(rr.bootstrap_ci([1, 1, 1], 100, 1), [1.0, 1.0])
        self.assertIsNone(rr.bootstrap_ci([]))


class JaccardTests(unittest.TestCase):
    def test_jaccard(self):
        self.assertEqual(rr.jaccard("I feel lonely", "i feel lonely!"), 1.0)
        self.assertEqual(rr.jaccard("a b c d", "a b x y"), 2 / 6)
        self.assertEqual(rr.jaccard("a b c", "x y z"), 0.0)
        self.assertEqual(rr.jaccard("", "a"), 0.0)

    def test_overlap_flags_near_and_conflict(self):
        sets = [{"name": "tr", "role": "train", "items": [{"text": "i feel so lonely in this city", "expected": 1}]},
                {"name": "te", "role": "heldout", "items": [{"text": "I feel lonely in this city", "expected": 0},
                                                            {"text": "pizza tonight", "expected": 0}]}]
        o = rr.overlap_report(sets)[0]
        self.assertEqual((o["near_duplicates"], o["near_label_conflicts"], o["overlapping_with_training"]), (1, 1, 0))


class EndToEnd(unittest.TestCase):
    def test_rules_only_report_runs(self):
        from app.core.risk import PlaceholderClassifier, RulesLayer, SafetyEngine
        from app.config import RISK_RULES_PATH
        eng = SafetyEngine(RulesLayer.from_file(RISK_RULES_PATH), PlaceholderClassifier())
        rep = rr.build_report(n_boot=20, engines=(eng, None, "test: no model"))
        self.assertFalse(rep["model_loaded"])
        self.assertEqual(list(rep["modes"]), ["rules_only"])
        self.assertGreater(rep["modes"]["rules_only"]["all_sets_pooled_dedup"]["n"], 1000)
        self.assertIn("HONESTY", rr.render_md(rep))

    def test_model_report_if_available(self):
        engines = rr.make_engines()
        if engines[1] is None:
            engines[0].close()
            self.skipTest("local risk model not available: " + engines[2])
        rep = rr.build_report(n_boot=20, engines=engines)
        self.assertEqual(list(rep["modes"]), ["rules_only", "rules_plus_model"])

    def test_heldout_line_copied_from_train_is_kept(self):
        # same text+label in train and heldout must survive in the held-out numbers
        sets = [{"name": "a", "role": "train", "items": [{"text": "x y", "expected": 0, "group": "g"}]},
                {"name": "b", "role": "heldout", "items": [{"text": "x y", "expected": 0, "group": "g"}]}]
        orig = rr.load_sets
        rr.load_sets = lambda base=None: sets
        try:
            from app.core.risk import PlaceholderClassifier, RulesLayer, SafetyEngine
            from app.config import RISK_RULES_PATH
            eng = SafetyEngine(RulesLayer.from_file(RISK_RULES_PATH), PlaceholderClassifier())
            rep = rr.build_report(n_boot=5, engines=(eng, None, "x"))
        finally:
            rr.load_sets = orig
        self.assertEqual(rep["modes"]["rules_only"]["heldout_only"]["n"], 1)


if __name__ == "__main__":
    unittest.main()
