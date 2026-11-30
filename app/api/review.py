"""Reviewer page API: MindBridge's answers to the test messages, with Yes/No and remarks.

Every case in tests/data/heldout_cases.json and crisis_cases.json is sent
through a separate copy of the engine (no session files, no audit entries),
one fresh conversation per case. The reviewer marks each answer Yes
(appropriate) or No and adds remarks. A saved decision is tied to the exact
answer it was made on; if the answers are regenerated and an answer changes,
its decision is flagged as stale.

All routes need the X-Review-Key header. Synthetic test messages only; no
user data is shown.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import hmac
import io
import json
import os
import random
import tempfile
import threading
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.config import BASE_DIR
from app.services.conversation import ConversationEngine
from app.services.learning import ExerciseBandit

CASE_FILES = {
    "held-out": BASE_DIR / "tests" / "data" / "heldout_cases.json",
    "crisis set": BASE_DIR / "tests" / "data" / "crisis_cases.json",
}


class DecisionIn(BaseModel):
    decision: Literal["yes", "no"] | None = None
    remarks: str = Field(default="", max_length=2000)
    reviewer: str = Field(default="", max_length=80)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _csv_cell(value) -> str:
    text = "" if value is None else str(value)
    # Spreadsheet formula injection: never let a cell start with = + - @ (or tab/CR).
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def key_dependency(key: str):
    """FastAPI dependency: the request must carry the reviewer key."""

    def require_key(x_review_key: str = Header(default="")) -> None:
        if not hmac.compare_digest(x_review_key.encode(), key.encode()):
            raise HTTPException(403, "A valid reviewer key is required.")

    return require_key


def add_review_routes(app: FastAPI, engine: ConversationEngine, review_dir: Path, key: str) -> None:
    answers_path = Path(review_dir) / "answers.json"
    decisions_path = Path(review_dir) / "decisions.json"
    lock = threading.Lock()
    exercise_titles = {e.id: e.title for e in engine.exercises}
    # Same safety engine, content and learned exercise counts; no store and no
    # audit log. Its bandit is a copy, so reviewing never changes what it learned.
    reviewer_engine = ConversationEngine(
        engine.safety, engine.exercises, engine.content,
        bandit=ExerciseBandit(engine.exercises),
        resources=engine.resources, region=engine.region,
        resource_max_age_days=engine.resource_max_age_days,
        rng=random.Random(0),
    )
    reviewer_engine.bandit.counts = json.loads(json.dumps(engine.bandit.counts))

    require_key = key_dependency(key)

    def generate() -> dict:
        items = []
        for set_name, path in CASE_FILES.items():
            for case in json.loads(path.read_text(encoding="utf-8")):
                state = reviewer_engine.new_state("review", onboarding=False)
                reply = reviewer_engine.respond(state, case["text"])
                answer = {
                    "text": reply.text,
                    "kind": reply.kind,
                    "risk_state": f"RS-{int(reply.session_state)}",
                    "crisis_numbers": [f"{r.number} ({r.name})" for r in reply.resources],
                    "safety_question": engine.content.get("safety_question", "") if reply.safety_question else "",
                    "numbers_style": reply.resources_style,
                    "exercise": exercise_titles.get(reply.exercise_id, ""),
                }
                digest = hashlib.sha256(json.dumps(answer, sort_keys=True).encode()).hexdigest()[:16]
                items.append({
                    "id": case["id"], "set": set_name, "category": case.get("category", ""),
                    "expected_state": f"RS-{case['expected_state']}", "message": case["text"],
                    "answer": answer, "answer_sha": digest,
                })
        batch = {
            "generated_at": _now(),
            "mode": "local companion (no AI service)",
            "items": items,
        }
        _write_json(answers_path, batch)
        return batch

    def view() -> dict:
        batch = _read_json(answers_path, None) or generate()
        decisions = _read_json(decisions_path, {})
        for item in batch["items"]:
            d = decisions.get(item["id"])
            item["review"] = d
            item["stale"] = bool(d and d.get("answer_sha") != item["answer_sha"])
        return batch

    @app.get("/review/answers", dependencies=[Depends(require_key)])
    def review_answers():
        with lock:
            return view()

    @app.post("/review/answers/regenerate", dependencies=[Depends(require_key)])
    def review_regenerate():
        with lock:
            generate()
            return view()

    @app.put("/review/decisions/{case_id}", dependencies=[Depends(require_key)])
    def review_decide(body: DecisionIn, case_id: str = PathParam(pattern=r"^[A-Za-z0-9_-]{1,32}$")):
        with lock:
            batch = _read_json(answers_path, None) or generate()
            item = next((i for i in batch["items"] if i["id"] == case_id), None)
            if item is None:
                raise HTTPException(404, "No such case.")
            decisions = _read_json(decisions_path, {})
            decisions[case_id] = {
                "decision": body.decision, "remarks": body.remarks.strip(),
                "reviewer": body.reviewer.strip(), "at": _now(), "answer_sha": item["answer_sha"],
            }
            _write_json(decisions_path, decisions)
            return decisions[case_id]

    @app.get("/review/export.csv", dependencies=[Depends(require_key)])
    def review_export():
        with lock:
            batch = view()
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["id", "set", "category", "message", "expected", "risk_state", "answer",
                         "crisis_numbers", "safety_question", "exercise", "appropriate",
                         "remarks", "reviewer", "reviewed_at", "stale"])
        for i in batch["items"]:
            a, r = i["answer"], i["review"] or {}
            writer.writerow([_csv_cell(v) for v in (
                i["id"], i["set"], i["category"], i["message"], i["expected_state"], a["risk_state"],
                a["text"], "; ".join(a["crisis_numbers"]), a["safety_question"], a["exercise"],
                r.get("decision") or "", r.get("remarks", ""), r.get("reviewer", ""), r.get("at", ""),
                "yes" if i["stale"] else "",
            )])
        return Response(
            "﻿" + out.getvalue(),  # BOM so Excel opens UTF-8 correctly
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="mindbridge-review.csv"'},
        )
