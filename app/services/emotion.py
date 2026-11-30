"""Phase 3: emotion, intensity and stressor classification (PRD FR-4.1, FR-4.2).

Rule-based and deliberately simple. The confidence values are heuristics for
choosing between a reflection and a clarifying question. They are not
validated accuracy scores (PRD Section 8.3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Priority order when several emotions match. Earlier entries win.
EMOTION_ORDER = ["hopelessness", "overwhelm", "anxiety", "anger", "sadness"]

EMOTION_PATTERNS = {
    "hopelessness": re.compile(
        r"\b(hopeless|pointless|nothing will (ever )?(get better|change))\b", re.I
    ),
    "overwhelm": re.compile(
        r"\b(overwhelm\w*|too much|can'?t cope|pressure|stress\w*|exhausted|burn(ed|t)? out)\b",
        re.I,
    ),
    "anxiety": re.compile(
        r"\b(anxious|anxiety|worr(y|ied|ying)|nervous|panick\w*|shaking|scared)\b", re.I
    ),
    "anger": re.compile(r"\b(angry|furious|annoyed|frustrat\w*|irritated)\b", re.I),
    "sadness": re.compile(r"\b(sad|down|lonely|alone|isolated|useless|worthless|embarrass\w*|ashamed|humiliated|miserable|unhappy|cry\w*)\b", re.I),
}

INTENSITY_HIGH = re.compile(
    r"\b(completely|extremely|can'?t|cannot|every (day|night)|all the time|so much)\b", re.I
)
INTENSITY_MEDIUM = re.compile(r"\b(really|very|so|quite)\b", re.I)

STRESSOR_PATTERNS = {
    "exams": re.compile(r"\b(exams?|tests?|revision|study|deadlines?|assignments?)\b", re.I),
    "work": re.compile(r"\b(work|job|boss|office|workload)\b", re.I),
    "relationships": re.compile(r"\b(partner|friend|family|parents|breakup|relationship)\b", re.I),
    "money": re.compile(r"\b(money|rent|bills|debt)\b", re.I),
    "health": re.compile(r"\b(sick|illness|pain|doctor)\b", re.I),
    "loss": re.compile(r"\b(died|death|lost)\b", re.I),
}


@dataclass(frozen=True)
class EmotionResult:
    emotion: str  # one of EMOTION_ORDER, "neutral" or "uncertain"
    intensity: str  # low | medium | high
    stressor: str | None
    confidence: float


def classify_emotion(text: str) -> EmotionResult:
    words = re.findall(r"[A-Za-z']+", text)

    emotion = None
    for name in EMOTION_ORDER:
        if EMOTION_PATTERNS[name].search(text):
            emotion = name
            break

    if emotion is None:
        if len(words) < 3:
            return EmotionResult("uncertain", "low", None, 0.3)
        emotion = "neutral"
        base = 0.7
    else:
        base = 0.8

    if INTENSITY_HIGH.search(text):
        intensity = "high"
    elif INTENSITY_MEDIUM.search(text):
        intensity = "medium"
    else:
        intensity = "low"

    stressor = next(
        (name for name, pat in STRESSOR_PATTERNS.items() if pat.search(text)), None
    )

    confidence = base
    if intensity != "low":
        confidence += 0.05
    if stressor:
        confidence += 0.05
    return EmotionResult(emotion, intensity, stressor, round(min(confidence, 0.9), 2))
