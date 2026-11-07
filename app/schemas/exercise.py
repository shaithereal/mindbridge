"""Schema and validation for the coping-exercise library.

PRD references:
  FR-5.1  At least five exercises; each has id, steps, duration, cautions
          and review_status. Not "approved" -> demo-only with a
          pending-review note.
  FR-5.2  2-10 minute duration, a Stop control (assumed always present in
          the UI; this schema doesn't encode UI, but duration bounds are
          checked here), pre/post mood rating (handled by the engine, not
          this file).
  FR-5.4  No exercise may involve pain, physical shock, fasting,
          strenuous exertion or breath-holding.
  FR-5.7  Adaptive fallback needs at least one exercise outside the
          "breathing" category to offer when breathing is rejected.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = (
    "id",
    "title",
    "category",
    "duration_minutes",
    "steps",
    "cautions",
    "review_status",
)

VALID_REVIEW_STATUSES = {"pending_review", "approved", "rejected"}
VALID_CATEGORIES = {
    "breathing",
    "grounding_5_4_3_2_1",
    "colour_anchoring",
    "sensory_grounding",
    "thought_reframing",
}

# FR-5.4: exercise content must never instruct any of these. Matched as
# whole-word-ish substrings against the joined step text; this is a
# coarse guard for Phase 1, not a replacement for the Section 9.1
# clinical review every exercise ultimately needs before "approved".
PROHIBITED_PATTERNS = [
    re.compile(r"\bhold(ing)?\s+your\s+breath\b", re.I),
    re.compile(r"\bbreath[- ]?hold", re.I),
    re.compile(r"\bice\b|\bice cube", re.I),
    re.compile(r"\bpain\b", re.I),
    re.compile(r"\bfast(ing)?\b", re.I),
    re.compile(r"\bstrenuous\b|\bsprint\b|\bintense exercise\b", re.I),
    re.compile(r"\bsnap(ping)? a rubber band\b", re.I),
]


class ExerciseValidationError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


@dataclass(frozen=True)
class Exercise:
    id: str
    title: str
    category: str
    duration_minutes: int
    steps: tuple[str, ...]
    cautions: tuple[str, ...]
    review_status: str
    reason_template: str = ""

    def validate(self) -> list[str]:
        problems: list[str] = []

        if self.category not in VALID_CATEGORIES:
            problems.append(
                f"{self.id}: category '{self.category}' not in "
                f"{sorted(VALID_CATEGORIES)}"
            )
        if self.review_status not in VALID_REVIEW_STATUSES:
            problems.append(
                f"{self.id}: review_status '{self.review_status}' not in "
                f"{sorted(VALID_REVIEW_STATUSES)}"
            )
        if not (2 <= self.duration_minutes <= 10):
            problems.append(
                f"{self.id}: duration_minutes={self.duration_minutes} "
                "outside the 2-10 minute range (FR-5.2)"
            )
        if not self.steps:
            problems.append(f"{self.id}: steps must not be empty")

        joined = " ".join(self.steps)
        for pattern in PROHIBITED_PATTERNS:
            if pattern.search(joined):
                problems.append(
                    f"{self.id}: step text matches prohibited pattern "
                    f"'{pattern.pattern}' -- violates FR-5.4"
                )

        return problems


def _exercise_from_dict(d: dict[str, Any]) -> tuple[Exercise | None, list[str]]:
    missing = [f for f in REQUIRED_FIELDS if f not in d]
    if missing:
        eid = d.get("id", "<unknown>")
        return None, [f"{eid}: missing required field(s) {missing}"]

    steps = d["steps"]
    cautions = d["cautions"]
    if not isinstance(steps, list):
        return None, [f"{d['id']}: steps must be a list"]
    if not isinstance(cautions, list):
        return None, [f"{d['id']}: cautions must be a list"]

    ex = Exercise(
        id=d["id"],
        title=d["title"],
        category=d["category"],
        duration_minutes=d["duration_minutes"],
        steps=tuple(steps),
        cautions=tuple(cautions),
        review_status=d["review_status"],
        reason_template=d.get("reason_template", ""),
    )
    return ex, []


def load_exercises(path: Path) -> tuple[list[Exercise], list[str]]:
    """Load and validate the exercise library. Returns (exercises, problems)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return [], ["exercises.json must contain a JSON list at the top level"]

    ids_seen: set[str] = set()
    exercises: list[Exercise] = []
    problems: list[str] = []

    for entry in raw:
        ex, entry_problems = _exercise_from_dict(entry)
        problems.extend(entry_problems)
        if ex is None:
            continue
        if ex.id in ids_seen:
            problems.append(f"{ex.id}: duplicate exercise id")
        ids_seen.add(ex.id)
        exercises.append(ex)

    for ex in exercises:
        problems.extend(ex.validate())

    return exercises, problems
