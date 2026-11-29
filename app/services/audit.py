"""Phase 4: audit log for RS-2 and RS-3 events (PRD FR-6.9).

One JSON line per event. Records what the safety engine decided and why
(state change, rule ids, classifier failure), never what the person wrote.
"""

from __future__ import annotations

import datetime as _dt
import json
import threading
from pathlib import Path

from app.core.risk import RiskState


class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(
        self,
        event: str,
        session_id: str,
        from_state: RiskState,
        to_state: RiskState,
        **details,
    ) -> None:
        entry = {
            "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "session_id": session_id,
            "from_state": f"RS-{int(from_state)}",
            "to_state": f"RS-{int(to_state)}",
            **details,
        }
        line = json.dumps(entry, sort_keys=True)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
