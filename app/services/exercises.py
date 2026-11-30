"""Exercise preferences and rejection detection (PRD FR-5.3, FR-5.7).

PREFERENCE is the reviewed decision table: for each emotion, an ordered list of
exercise categories. It is the starting point (prior) for the learning bandit
in learning.py, which then adapts to what actually helps. A rejected exercise
is never offered again in that session (FR-5.7).

The table is a placeholder design choice and needs clinical review.
"""

from __future__ import annotations

import re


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


def is_rejection(text: str) -> bool:
    return REJECTION.search(text) is not None
