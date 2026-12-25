"""Phase 4: session state that survives a restart (PRD 6.7).

Only safety and routing state is written to disk: the risk state, the safety
answer, and exercise choices. Message text and chat history are never stored
here, so a restart keeps the crisis state without keeping what the person said
(PRD Section 10; consent and retention are still open decisions).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path

from app.core.risk import RiskState, Session

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class SessionStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        if not _SAFE_ID.match(session_id):
            raise ValueError("session id must be 1-64 letters, digits, '-' or '_'")
        return self.directory / f"{session_id}.json"

    def load(self, session_id: str) -> dict | None:
        path = self._path(session_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def purge(self, max_age_days: int) -> int:
        """Delete saved sessions not touched for max_age_days. Returns how many.

        Run at startup (shortcut: restart to apply; move to a daily job when the
        server runs for weeks). The retention length is an open PRD decision.
        """
        cutoff = time.time() - max_age_days * 86400
        removed = 0
        for path in self.directory.glob("*.json"):
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
                removed += 1
        return removed

    def delete(self, session_id: str) -> bool:
        path = self._path(session_id)
        existed = path.exists()
        path.unlink(missing_ok=True)
        return existed

    def save(self, session_id: str, data: dict) -> None:
        path = self._path(session_id)
        # Write then rename, so a crash never leaves a half-written file that
        # would load as RS-0.
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def dump_state(state) -> dict:
    """ChatState -> dict, without history or any message text."""
    return {
        "risk_state": int(state.risk.state),
        "safety_answer": state.risk.safety_answer,
        "rejected": sorted(state.rejected),
        "last_exercise_id": state.last_exercise_id,
        "last_emotion": state.last_emotion,
        "consent": state.consent,
        "moods": state.moods,
        "factors": state.factors,
        "asked": state.asked,
        "awaiting_permission": state.awaiting_permission,
        "profile": state.profile,
        "topic_stage": state.topic_stage,
        "recent": state.recent,
        "offer_emotion": state.offer_emotion,
        "awaiting_offer": state.awaiting_offer,
        "suggested": state.suggested,
        "feedback_for": state.feedback_for,
        "careful_until": state.careful_until,
        "careful_topic": state.careful_topic,
        "crisis_topic": state.crisis_topic,
        "self_harm_history": state.self_harm_history,
        "no_offers": state.no_offers,
        "turn": state.turn,
        "resources_turn": state.resources_turn,
        "pending_check": state.pending_check,
        "explore": state.explore,
        "explore_turn": state.explore_turn,
        "clarify_turn": state.clarify_turn,
        "person": state.person,
    }


def restore_session(session_id: str, data: dict) -> tuple[Session, dict]:
    session = Session(
        session_id=session_id,
        state=RiskState(int(data["risk_state"])),
        safety_answer=data.get("safety_answer"),
    )
    return session, {
        "rejected": set(data.get("rejected", [])),
        "last_exercise_id": data.get("last_exercise_id"),
        "last_emotion": data.get("last_emotion", "neutral"),
        "consent": data.get("consent"),
        "moods": data.get("moods", []),
        "factors": data.get("factors", {}),
        "asked": data.get("asked", []),
        "awaiting_permission": data.get("awaiting_permission", False),
        "profile": data.get("profile", {}),
        "topic_stage": data.get("topic_stage", 0),
        "recent": data.get("recent", []),
        "offer_emotion": data.get("offer_emotion"),
        "awaiting_offer": data.get("awaiting_offer", False),
        "suggested": data.get("suggested", []),
        "feedback_for": data.get("feedback_for"),
        "careful_until": data.get("careful_until", 0),
        "careful_topic": data.get("careful_topic", ""),
        "crisis_topic": data.get("crisis_topic", ""),
        "self_harm_history": data.get("self_harm_history", False),
        "no_offers": data.get("no_offers", False),
        "turn": data.get("turn", 0),
        "resources_turn": data.get("resources_turn", -100),
        "pending_check": data.get("pending_check", False),
        "explore": data.get("explore", 0),
        "explore_turn": data.get("explore_turn", 0),
        "clarify_turn": data.get("clarify_turn", -100),
        "person": data.get("person", ""),
    }
