import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.services import codemix_training as cm


class CodemixTrainingTests(unittest.TestCase):
    def test_normalise_drops_handles_and_links_and_shortens_repeats(self):
        self.assertEqual(cm.normalise("@ rahul Sooooo   sad https // t . co / Ab1"), "soo sad")
        self.assertEqual(cm.normalise("@rahul romba nalla"), "romba nalla")

    def test_spelling_variants_share_features(self):
        a, b = set(cm.features("kashtama")), set(cm.features("kashtamaa"))
        self.assertGreater(len(a & b) / len(a | b), 0.6)

    def test_scores(self):
        s = cm.scores(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]))
        self.assertEqual(s["accuracy"], 0.75)
        self.assertAlmostEqual(s["macro_f1"], (2 / 3 + 2 / 3 + 1) / 3)

    def test_conll_reader(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.txt"
            path.write_text("meta\t7\tpositive\nbahut\tHin\nnice\tEng\n\nmeta\t8\nok\tEng\n", encoding="utf-8")
            self.assertEqual(cm._conll(path), [("7", "bahut nice", "positive"), ("8", "ok", "")])


if __name__ == "__main__":
    unittest.main()
