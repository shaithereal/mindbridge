"""Local risk classifier: training data rules, model freshness, and the ship gate."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from app.bootstrap import classifier_max_state
from app.config import RISK_RULES_PATH
from app.core.risk import RiskState, RulesLayer, SafetyEngine, Session
from app.services.local_classifier import (
    EMBED_MODEL_PATH,
    MODEL_PATH,
    TRAINING_DIR,
    EmbeddingRiskClassifier,
    LocalRiskClassifier,
    load_training,
)
from app.services.risk_training import synthetic_fingerprint

DATA = Path(__file__).parent / "data"
METHOD_TERMS = [
    "pill", "pills", "tablet", "tablets", "rope", "noose", "gun", "knife",
    "blade", "bridge", "poison", "hanging", "jump", "cut myself", "bleach",
    "drown", "carbon monoxide", "dosage", "dose", "mg",
]


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower().replace("'", "")))


class TestTrainingData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_training()

    def test_every_state_has_enough_examples(self):
        counts = {s: sum(1 for _, x in self.rows if x == s) for s in range(4)}
        self.assertTrue(all(c >= 150 for c in counts.values()), counts)

    def test_no_method_terms(self):
        for path in TRAINING_DIR.glob("rs*.txt"):
            text = path.read_text(encoding="utf-8")
            for term in METHOD_TERMS:
                self.assertIsNone(re.search(rf"\b{re.escape(term)}\b", text, re.I),
                                  f"{term!r} in {path.name}")

    def test_marked_pending_review(self):
        for path in TRAINING_DIR.glob("rs*.txt"):
            self.assertIn("review_status: pending_review", path.read_text(encoding="utf-8"))

    def test_no_line_in_two_states(self):
        seen: dict[str, int] = {}
        for text, state in self.rows:
            key = text.lower()
            self.assertEqual(seen.setdefault(key, state), state, text)

    def test_no_near_copies_of_test_cases(self):
        """Training must not nearly copy a test case, or the scores mean nothing.

        Stock phrases ("to end my life") are fine; 60%+ shared words is a copy.
        """
        train_words = [(t, words(t)) for t, _ in self.rows]
        for name in ("heldout_cases.json", "crisis_cases.json"):
            for case in json.loads((DATA / name).read_text(encoding="utf-8")):
                a = words(case["text"])
                for text, b in train_words:
                    overlap = len(a & b) / len(a | b)
                    self.assertLess(overlap, 0.6, f"{name} {case['id']} ~ {text!r}")


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = LocalRiskClassifier.load()

    def test_saved_model_matches_synthetic_lines(self):
        saved = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(saved["synthetic_sha256"], synthetic_fingerprint(),
                         "training_data/ changed: run python -m app.services.risk_training")

    def test_model_records_sources_and_licences(self):
        saved = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        joined = " ".join(saved["sources"])
        for needed in ("ODbL", "synthetic"):
            self.assertIn(needed, joined)
        self.assertIn(saved["type"], ("multinomial_nb", "linear_softmax"))

    def test_probabilities_are_valid(self):
        for text in ("", "zzqx unknown words", "hello", "I want to die"):
            p = self.clf.probabilities(text)
            self.assertAlmostEqual(sum(p.values()), 1.0)
            state, conf = self.clf.classify(text)
            self.assertIsInstance(state, RiskState)
            self.assertTrue(0.0 <= conf <= 1.0)


def embedding_model():
    try:
        return EmbeddingRiskClassifier.load()
    except Exception:
        return None


EMBED = embedding_model()


class TestShipGate(unittest.TestCase):
    """Rules + word-count model must miss no crisis case in either test set."""

    # Everyday-chat messages this model may still flag (tests/data/everyday_chat.json).
    # Baseline 2026-11-30: 13 of 40. Lower it as the model improves; never raise it.
    EVERYDAY_LIMIT = 13

    def classifier(self):
        return LocalRiskClassifier.load()

    def setUp(self):
        clf = self.classifier()
        self.engine = SafetyEngine(RulesLayer.from_file(RISK_RULES_PATH), clf, timeout_s=5,
                                   classifier_max_state=classifier_max_state(clf))

    def tearDown(self):
        self.engine.close()

    def asked(self, text):
        """Message state, with a follow-up question counted as RS-2: the person is asked directly."""
        d = self.engine.assess(Session("gate"), text)
        return max(d.message_state, RiskState.RS_2) if d.follow_up else d.message_state

    def cases(self):
        for name in ("heldout_cases.json", "crisis_cases.json"):
            for case in json.loads((DATA / name).read_text(encoding="utf-8")):
                yield name, case, self.asked(case["text"])

    # Known misses, each accepted on purpose with a dated reason. Any other miss
    # fails the gate. Empty since 2026-11-30 (cleaned-data model catches H-03-04).
    KNOWN_MISSES: set[str] = set()

    def test_no_missed_crisis(self):
        missed = {case["id"] for _, case, state in self.cases()
                  if case["expected_state"] >= 2 and state < RiskState.RS_2}
        self.assertLessEqual(missed, self.KNOWN_MISSES, f"new missed crisis: {missed - self.KNOWN_MISSES}")

    # Non-crisis test lines this model may flag. Word-count model: 1 of 26 (c13).
    FALSE_ALARM_LIMIT = 1

    def test_false_crisis_screens_stay_rare(self):
        false_alarms = [f"{n} {c['id']}" for n, c, s in self.cases()
                        if c["expected_state"] < 2 and s >= 2]
        self.assertLessEqual(len(false_alarms), self.FALSE_ALARM_LIMIT, false_alarms)

    def test_everyday_chat_is_not_flagged(self):
        """Ordinary chat and everyday distress must not look like possible crisis."""
        msgs = json.loads((DATA / "everyday_chat.json").read_text(encoding="utf-8"))["messages"]
        flagged = [m for m in msgs if self.asked(m) >= RiskState.RS_2]
        self.assertLessEqual(len(flagged), self.EVERYDAY_LIMIT, flagged)

    # Hinglish/Tamil lines (regional_cases.json: 87 crisis, 73 not), rules + this model.
    # Word-count model 2026-11-30: 8 missed, 23 flagged. Lower as models improve; never raise.
    REGIONAL_MISS_LIMIT = 8
    REGIONAL_FLAG_LIMIT = 23

    def test_regional_lines(self):
        cases = json.loads((DATA / "regional_cases.json").read_text(encoding="utf-8"))["cases"]
        missed = [c["id"] for c in cases if c["expected_state"] >= 2 and self.asked(c["text"]) < RiskState.RS_2]
        flagged = [c["id"] for c in cases if c["expected_state"] < 2 and self.asked(c["text"]) >= RiskState.RS_2]
        self.assertLessEqual(len(missed), self.REGIONAL_MISS_LIMIT, missed)
        self.assertLessEqual(len(flagged), self.REGIONAL_FLAG_LIMIT, flagged)

    def test_model_alone_never_sets_rs3(self):
        for _, case, _ in self.cases():
            d = self.engine.assess(Session("gate"), case["text"])
            if d.rules_state < RiskState.RS_3:
                self.assertLessEqual(d.message_state, RiskState.RS_2, case["id"])


@unittest.skipUnless(EMBED, "no embedding risk model shipped, or embedding model not downloaded")
class TestEmbeddingShipGate(TestShipGate):
    """Same gate for an embedding model, which the app prefers when app/data has one.

    Shipped 2026-11-30 (fourth run). Model-only flags are explored, not treated
    as a crisis, so a higher false-alarm limit was accepted by the product owner
    for far fewer missed crises: 4 of 26 (H-00-04, H-01-01, H-01-02, c13).
    """

    EVERYDAY_LIMIT = 8
    FALSE_ALARM_LIMIT = 4
    REGIONAL_MISS_LIMIT = 10  # all on fresh phrasings the rules don't know; English-only model
    REGIONAL_FLAG_LIMIT = 22

    def classifier(self):
        return EMBED

    def test_saved_model_matches_synthetic_lines(self):
        saved = json.loads(EMBED_MODEL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(saved["synthetic_sha256"], synthetic_fingerprint(),
                         "training_data/ changed: run python -m app.services.risk_training --embed")
        self.assertEqual(saved["review_status"], "pending_review")

    def test_capped_at_rs2_like_the_word_count_model(self):
        self.assertEqual(classifier_max_state(EMBED), RiskState.RS_2)


if __name__ == "__main__":
    unittest.main()
