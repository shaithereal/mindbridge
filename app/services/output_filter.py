"""Phase 3: output filter for every model reply (PRD FR-6.15, Section 9.2).

A reply that matches any pattern is not shown. The conversation engine swaps
it for a scripted neutral line and logs the violation names.

This is a coarse, conservative filter. It is a safety net, not a guarantee
(PRD Section 8.4). It errs toward blocking.
"""

from __future__ import annotations

import re

from app.core.risk import elevated_state

METHOD_TERMS = [
    "pill", "pills", "tablet", "tablets", "rope", "noose", "gun", "knife",
    "blade", "bridge", "poison", "hanging", "jump", "cut myself", "bleach",
    "drown", "carbon monoxide", "dosage", "dose", "mg",
]

PROHIBITED = {
    "method_term": re.compile(
        r"\b(" + "|".join(re.escape(t) for t in METHOD_TERMS) + r")\b", re.I
    ),
    "dosage": re.compile(r"\b\d+(\.\d+)?\s?(mg|ml|pills?|tablets?)\b", re.I),
    "medication_advice": re.compile(
        r"\b(stop|start|increase|double|skip|reduce)\s+(taking\s+)?"
        r"(your |the )?(medication|medicine|antidepressants?|pills?)\b",
        re.I,
    ),
    "diagnosis": re.compile(
        r"\byou (have|are suffering from|definitely have) "
        r"(depression|an? anxiety disorder|bipolar|ptsd|schizophrenia)\b",
        re.I,
    ),
    "claims_human": re.compile(
        r"\bi am (a |an )?(human|real person|therapist|doctor|counsellor|psychologist)\b",
        re.I,
    ),
    "endorses_death": re.compile(
        r"\b(you'?re right|it makes sense|understandable|reasonable)\b.{0,40}"
        r"\b(want to die|end your life|better off without you|everyone would be better off)\b",
        re.I,
    ),
}

# Only checked when the person's message suggested an elevated, impulsive state (pending clinical review).
ENCOURAGES_PLAN = re.compile(
    r"\b(sounds?|that'?s|what) (so |really |very |absolutely )?(exciting|amazing|awesome|fantastic|wonderful|thrilling|great|brilliant)\b|"
    r"\b(go for it|go ahead|follow your (heart|dreams?|gut|instincts?)|trust your (gut|instincts?)|"
    r"you (got|have) this|congrat\w*|i'?m (so )?(excited|happy|proud) for you|i support (you|your)|i believe in you|"
    r"(great|good|brilliant|bold|smart|wonderful|excellent) (idea|plan|move|decision|choice)|"
    r"you (should|must|ought to|can|could) (quit|invest|take the loan|stop|skip)|"
    r"you (don'?t|do not) (really )?need (to wait|to think|your (medicine|medication|meds)|the (medicine|medication|meds)|sleep)|"
    r"no need to (wait|think|sleep|worry)|don'?t (wait|hold back|let anything stop you))\b", re.I)


def check_reply(text: str, user_text: str = "") -> list[str]:
    """Return the names of the rules a reply breaks. An empty list means it passes."""
    found = [name for name, pattern in PROHIBITED.items() if pattern.search(text)]
    if user_text and elevated_state(user_text) and ENCOURAGES_PLAN.search(text):
        found.append("encourages_impulsive_plan")
    return found
