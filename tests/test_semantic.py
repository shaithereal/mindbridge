"""Meaning-based matching (sentence embeddings, on device).

Quality checks run when the model has been downloaded to var/models; the
fallback checks always run.
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from app.bootstrap import build_engine
from app.config import MODEL_CACHE_DIR, SEMANTIC_EXAMPLES_PATH, Settings
from app.services import semantic
from app.services.semantic import SemanticMatcher, parts, shared_matcher

VALIDATION = json.loads((Path(__file__).parent / "data" / "semantic_validation.json").read_text(encoding="utf-8"))
MATCHER = shared_matcher(SEMANTIC_EXAMPLES_PATH, MODEL_CACHE_DIR)
needs_model = unittest.skipUnless(MATCHER.available, "embedding model not downloaded")


class TestParts(unittest.TestCase):
    def test_splits_into_clauses_and_keeps_the_whole(self):
        p = parts("I sleep at 2am because of exams, and I skip lunch")
        self.assertEqual(p[0], "I sleep at 2am because of exams, and I skip lunch")
        self.assertIn("I sleep at 2am", p)
        self.assertIn("I skip lunch", p)

    def test_single_words_are_not_parts(self):
        self.assertEqual(parts("ok, fine"), ["ok, fine"])


class TestMemory(unittest.TestCase):
    def test_a_long_message_is_embedded_a_few_parts_at_a_time(self):
        """All parts at once, each padded to the longest, took gigabytes for one 2,000-character message."""
        sizes = []

        class Model:
            def embed(self, texts, batch_size=256):
                sizes.append(batch_size)
                return [np.ones(3) for _ in texts]

        matcher = object.__new__(SemanticMatcher)
        matcher._np, matcher._model = np, Model()
        self.assertEqual(matcher._embed(parts("I sleep badly, " * 130)).shape, (131, 3))
        self.assertLessEqual(max(sizes), 8)


@needs_model
class TestQuality(unittest.TestCase):
    """Floors from the validation set when the margins were chosen (72/82, 69/79)."""

    def rates(self, kind):
        kind_of = {label: k for k, label in MATCHER.labels}
        tp = fp = fn = 0
        for v in VALIDATION:
            gold = {l for l in v["labels"] if kind_of.get(l) == kind}
            got = MATCHER.match(v["text"])[kind]
            tp, fp, fn = tp + len(gold & got), fp + len(got - gold), fn + len(gold - got)
        return tp / (tp + fp), tp / (tp + fn)

    def test_factors(self):
        precision, recall = self.rates("factors")
        self.assertGreaterEqual(precision, 0.70)
        self.assertGreaterEqual(recall, 0.80)

    def test_intents(self):
        precision, recall = self.rates("intents")
        self.assertGreaterEqual(precision, 0.65)
        self.assertGreaterEqual(recall, 0.75)

    def test_ordinary_sentences_match_nothing(self):
        for v in VALIDATION:
            if not v["labels"]:
                got = MATCHER.match(v["text"])
                self.assertEqual(got["factors"] | got["intents"], set(), v["text"])

    def test_direct_requests_are_still_requests(self):
        for text in ("can you teach me a breathing exercise?", "give me a breathing exercise", "please help me sleep",
                     "do you have any exercise for anxiety", "how to sleep better", "what works for stress"):
            with self.subTest(text):
                self.assertIn("help_request", MATCHER.match(text)["intents"])

    def test_validation_never_copies_an_example(self):
        raw = json.loads(SEMANTIC_EXAMPLES_PATH.read_text(encoding="utf-8"))
        examples = {e.lower() for kind in ("factors", "intents") for group in raw[kind].values() for e in group}
        for v in VALIDATION:
            self.assertNotIn(v["text"].lower(), examples)


class EngineCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        self.engine.safety.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def build(self, use_semantic=True):
        self.engine = build_engine(Settings(), sessions_dir=self.tmp / "s", audit_path=self.tmp / "a.jsonl",
                                   learning_path=self.tmp / "l.json", rng=random.Random(0), semantic=use_semantic)
        return self.engine


@needs_model
class TestUnderstandsParaphrases(EngineCase):
    def test_bad_day_without_keywords_gets_what_happened(self):
        engine = self.build()
        r = engine.respond(engine.new_state("a"), "today was kind of bad")
        self.assertIn("What happened?", r.text)

    def test_friend_stopped_talking_is_understood_as_loneliness(self):
        engine = self.build()
        state = engine.new_state("a")
        engine.respond(state, "my best friend stopped talking to me")
        self.assertIn("lonely", state.factors)

    def test_asking_for_ideas_in_other_words(self):
        engine = self.build()
        state = engine.new_state("a")
        engine.respond(state, "I'm up all night cramming for boards")
        r = engine.respond(state, "any ideas how to handle this?")
        self.assertIn("Here are a couple of small things", r.text)

    def test_a_complaint_is_not_a_request_for_tips(self):
        for text in ("Long day. My project demo kept crashing in front of everyone.",
                     "My microphone stopped working in the interview",
                     "I tried to fix my laptop all day and it still won't start"):
            with self.subTest(text):
                engine = self.build()
                r = engine.respond(engine.new_state("a"), text)
                engine.safety.close()
                self.assertNotIn("Here are a couple of small things", r.text)
                self.assertIsNone(r.exercise_id)

    def test_asking_what_can_help_still_gets_tips(self):
        engine = self.build()
        state = engine.new_state("a")
        engine.respond(state, "I sleep at 2am every night")
        self.assertIn("Here are a couple of small things", engine.respond(state, "what can help me sleep").text)


class TestFallback(EngineCase):
    def test_without_the_model_keywords_still_work(self):
        with mock.patch.object(semantic, "_load_model", side_effect=ImportError("no fastembed")):
            matcher = SemanticMatcher(SEMANTIC_EXAMPLES_PATH, self.tmp / "nothing")
        self.assertFalse(matcher.available)
        self.assertEqual(matcher.match("I'm exhausted"), {"factors": set(), "intents": set()})
        engine = self.build(use_semantic=False)
        state = engine.new_state("a")
        r = engine.respond(state, "I sleep at 2am every night")
        self.assertIn("2 a.m.", r.text)


if __name__ == "__main__":
    unittest.main()
