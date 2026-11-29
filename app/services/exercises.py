"""Phase 3: exercise selection (PRD FR-5.3, FR-5.7, FR-4.5).

Selection is a fixed decision table: for each emotion, an ordered preference
list of exercise categories. The first category whose exercise has not been
rejected in this session is chosen. Rejecting breathing therefore always moves
to a non-breathing exercise, as FR-5.7 requires.

The table is a placeholder design choice and needs clinical review.
"""

from __future__ import annotations

import re

from app.schemas.exercise import Exercise

PREFERENCE = {
    "anxiety": [
        "breathing", "grounding_5_4_3_2_1", "sensory_grounding",
        "colour_anchoring", "thought_reframing",
    ],
    "overwhelm": [
        "grounding_5_4_3_2_1", "breathing", "colour_anchoring",
        "sensory_grounding", "thought_reframing",
    ],
    "anger": [
        "breathing", "sensory_grounding", "grounding_5_4_3_2_1",
        "colour_anchoring", "thought_reframing",
    ],
    "sadness": [
        "thought_reframing", "colour_anchoring", "grounding_5_4_3_2_1",
        "breathing", "sensory_grounding",
    ],
    "hopelessness": [
        "thought_reframing", "grounding_5_4_3_2_1", "sensory_grounding",
        "breathing", "colour_anchoring",
    ],
    "neutral": [
        "breathing", "grounding_5_4_3_2_1", "colour_anchoring",
        "sensory_grounding", "thought_reframing",
    ],
}

REJECTION = re.compile(
    r"(not (helping|working)|didn'?t (help|work)|doesn'?t (help|work)|"
    r"still shaking|it'?s not working|isn'?t working)",
    re.I,
)

# Plain word used in reason sentences, such as "You mentioned feeling anxious".
EMOTION_WORD = {
    "anxiety": "anxious",
    "overwhelm": "overwhelmed",
    "anger": "frustrated",
    "sadness": "low",
    "hopelessness": "stuck",
    "neutral": "unsettled",
}


def is_rejection(text: str) -> bool:
    return REJECTION.search(text) is not None


def select_exercise(
    emotion: str, exercises: list[Exercise], rejected: set[str]
) -> Exercise | None:
    by_category = {e.category: e for e in exercises}
    for category in PREFERENCE.get(emotion, PREFERENCE["neutral"]):
        ex = by_category.get(category)
        if ex is not None and ex.id not in rejected:
            return ex
    return None


def render_reason(ex: Exercise, emotion: str) -> str:
    if not ex.reason_template:
        return ""
    word = EMOTION_WORD.get(emotion, "unsettled")
    return ex.reason_template.replace("{stressor}", word)
