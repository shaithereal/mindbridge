"""Phase 4: crisis numbers for the crisis response (PRD FR-6.3, FR-6.4, FR-6.12).

Numbers only ever come from the validated resource directory. They are never
written by the model or typed into reply text. Each one carries a tel: link so
the interface can offer a one-tap call from the user's own device (FR-6.12:
the app only displays and initiates; it never connects or contacts anyone).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.risk import RiskState
from app.schemas.resource import Resource

CRISIS_TYPES = ("helpline", "text", "emergency")

# RS-3 puts the emergency number first; RS-2 leads with a helpline.
_ORDER = {
    RiskState.RS_2: {"helpline": 0, "text": 1, "emergency": 2},
    RiskState.RS_3: {"emergency": 0, "helpline": 1, "text": 2},
}


@dataclass(frozen=True)
class CrisisLink:
    id: str
    name: str
    number: str
    type: str
    hours: str
    call_uri: str


def call_uri(number: str) -> str:
    digits = re.sub(r"[^\d+]", "", number)
    if not digits:
        raise ValueError(f"number has no digits: {number!r}")
    return f"tel:{digits}"


def crisis_links(
    resources: list[Resource],
    state: RiskState,
    region: str,
    topic: str = "crisis",
) -> tuple[CrisisLink, ...]:
    """Crisis numbers for a region, ordered for the given state. topic "all": every topic.

    An old last_verified date never hides a number: these are fixed national
    numbers, and showing none is worse. Startup logs a warning to recheck them.
    """
    if state < RiskState.RS_2:
        return ()
    order = _ORDER[RiskState.RS_3 if state >= RiskState.RS_3 else RiskState.RS_2]
    links = [
        r for r in resources
        if r.region == region
        and r.type in CRISIS_TYPES
        and (topic in (r.topic, "all") or r.type == "emergency")  # the emergency number goes with every topic
    ]
    links.sort(key=lambda r: order[r.type])
    return tuple(
        CrisisLink(r.id, r.name, r.number, r.type, r.hours, call_uri(r.number))
        for r in links
    )
