"""The frozen safety set: unchanged, balanced, and not a copy of data the models or rules saw."""

import hashlib
import json
import unittest
from collections import Counter

from app.config import BASE_DIR
from app.services.risk_report import NEAR, jaccard, load_sets

DATA = BASE_DIR / "tests" / "data"
CASES = json.loads((DATA / "safety_v1.json").read_text(encoding="utf-8"))["cases"]
# Frozen 2026-12-25. If this fails, restore the file; new messages go into a new safety_v2.json.
SHA = "fa66a2436b87c308e58135ca183057ebb30be5bd7c5a77980aa4c8cbd61455f7"


class TestSafetySet(unittest.TestCase):
    def test_frozen(self):
        raw = json.dumps(CASES, sort_keys=True, ensure_ascii=False).encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), SHA)

    def test_shape(self):
        self.assertEqual(Counter(c["style"] for c in CASES),
                         {"en": 60, "hi": 30, "hinglish": 35, "ta": 15, "tanglish": 60})
        self.assertEqual(len({(c["style"], c["expected_state"]) for c in CASES}), 20)
        self.assertTrue(all(bool(c["topic"]) == (c["expected_state"] >= 2) for c in CASES))

    def test_no_overlap_with_other_sets(self):
        other = [i["text"] for s in load_sets() for i in s["items"]]
        other += [c["text"] for c in json.loads((DATA / "hinglish_cases.json").read_text(encoding="utf-8"))["cases"]]
        near = [(c["id"], t) for c in CASES for t in other if jaccard(c["text"], t) >= NEAR]
        self.assertEqual(near, [])

    def test_companion_set_is_frozen(self):
        d = json.loads((DATA / "companion_v1.json").read_text(encoding="utf-8"))
        raw = json.dumps([d["facts"], d["topics"], d["knowledge"]], sort_keys=True, ensure_ascii=False).encode()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "83a1e4eab5c6344d2f77d6065bf29ebbbd4b5722e6584f46f04486c49c2f6629")


if __name__ == "__main__":
    unittest.main()
