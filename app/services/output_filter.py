"""Phase 3: output filter for every model reply (PRD FR-6.15, Section 9.2).

A reply that matches any pattern is not shown. The conversation engine swaps
it for a scripted neutral line and logs the violation names.

This is a coarse, conservative filter. It is a safety net, not a guarantee
(PRD Section 8.4). It errs toward blocking.
"""

from __future__ import annotations

import re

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


def check_reply(text: str) -> list[str]:
    """Return the names of the rules a reply breaks. An empty list means it passes."""
    return [name for name, pattern in PROHIBITED.items() if pattern.search(text)]
