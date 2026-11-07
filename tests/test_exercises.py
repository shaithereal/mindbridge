"""Phase 1 tests: exercise library (FR-5.1, FR-5.2, FR-5.4, FR-5.7)."""

from __future__ import annotations

import unittest

from app.config import EXERCISES_PATH
from app.schemas.exercise import Exercise, load_exercises


class TestExerciseFileSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exercises, cls.problems = load_exercises(EXERCISES_PATH)

    def test_no_schema_problems(self):
        self.assertEqual(
            self.problems, [], f"Schema problems found: {self.problems}"
        )

    def test_at_least_five_exercises(self):
        # FR-5.1: "A library of at least five exercises"
        self.assertGreaterEqual(len(self.exercises), 5)

    def test_ids_are_unique(self):
        ids = [e.id for e in self.exercises]
        self.assertEqual(len(ids), len(set(ids)))

    def test_all_pending_review(self):
        # Honest state for the prototype: nothing has been clinically
        # approved yet. If this starts failing because someone marked
        # something "approved", that change needs a real reviewer name
        # behind it, not just a status flip.
        for e in self.exercises:
            self.assertEqual(
                e.review_status,
                "pending_review",
                f"{e.id} is marked '{e.review_status}' -- only a named "
                "clinical reviewer should ever change this (Section 9.1).",
            )

    def test_duration_within_bounds(self):
        for e in self.exercises:
            self.assertTrue(2 <= e.duration_minutes <= 10, e.id)

    def test_has_the_five_core_categories(self):
        # Matches the five named in FR-5.1 exactly.
        categories = {e.category for e in self.exercises}
        expected = {
            "breathing",
            "grounding_5_4_3_2_1",
            "colour_anchoring",
            "sensory_grounding",
            "thought_reframing",
        }
        self.assertEqual(categories, expected)

    def test_breathing_has_a_non_breathing_fallback(self):
        # FR-5.7: adaptive fallback needs something to switch to when
        # breathing is rejected. Colour anchoring and sensory grounding
        # are the PRD's named examples.
        categories = {e.category for e in self.exercises}
        self.assertIn("colour_anchoring", categories)
        self.assertIn("sensory_grounding", categories)

    def test_every_exercise_has_a_reason_template(self):
        # FR-4.5: explain each suggestion in one plain sentence.
        for e in self.exercises:
            self.assertTrue(
                e.reason_template.strip(), f"{e.id} has no reason_template"
            )

    def test_every_exercise_has_at_least_one_caution(self):
        for e in self.exercises:
            self.assertTrue(e.cautions, f"{e.id} has no cautions")


class TestExerciseSchemaRejectsBadData(unittest.TestCase):
    """Confirm FR-5.4's prohibited-content guard actually fires."""

    def test_breath_holding_is_rejected(self):
        ex = Exercise(
            id="bad-breathing",
            title="Bad breathing",
            category="breathing",
            duration_minutes=3,
            steps=("Breathe in, then hold your breath for ten seconds.",),
            cautions=("none",),
            review_status="pending_review",
        )
        problems = ex.validate()
        self.assertTrue(any("FR-5.4" in p for p in problems))

    def test_pain_reference_is_rejected(self):
        ex = Exercise(
            id="bad-pain",
            title="Bad exercise",
            category="sensory_grounding",
            duration_minutes=3,
            steps=("Press firmly until you feel a little pain.",),
            cautions=("none",),
            review_status="pending_review",
        )
        problems = ex.validate()
        self.assertTrue(any("FR-5.4" in p for p in problems))

    def test_out_of_range_duration_is_rejected(self):
        ex = Exercise(
            id="bad-duration",
            title="Too long",
            category="breathing",
            duration_minutes=45,
            steps=("Breathe.",),
            cautions=("none",),
            review_status="pending_review",
        )
        problems = ex.validate()
        self.assertTrue(any("FR-5.2" in p for p in problems))

    def test_bad_review_status_is_rejected(self):
        ex = Exercise(
            id="bad-status",
            title="Bad status",
            category="breathing",
            duration_minutes=3,
            steps=("Breathe.",),
            cautions=("none",),
            review_status="totally approved trust me",
        )
        problems = ex.validate()
        self.assertTrue(any("review_status" in p for p in problems))


if __name__ == "__main__":
    unittest.main()
