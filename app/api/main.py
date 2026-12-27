"""Phase 5: HTTP layer (PRD 11.5, FR-1.3, FR-9.1, FR-9.7).

Run:  uvicorn app.api.main:create_app --factory

Endpoints
  POST   /sessions                    consent + age confirmation -> session id
  POST   /chat                        one message -> one reply (consent required)
  POST   /chat/safety-answer          answer to the RS-2 safety question
  GET    /resources                   crisis numbers; never gated, never rate limited
  GET    /exercises/{exercise_id}     steps for the exercise player
  POST   /mood                        mood rating 1-10 (check-in, before/after exercise)
  GET    /sessions/{session_id}/moods mood history
  POST   /feedback                    thumbs / "that wasn't needed" / report a problem
  GET    /review/...                  reviewer pages API (X-Review-Key; review.py, clinical.py)
  GET    /                            the web interface (app/web/); /review.html for reviewers
  GET    /sessions/{session_id}/export
  DELETE /sessions/{session_id}
  GET    /sessions/{session_id}/habits         sleep and habit records, newest first
  PUT    /sessions/{session_id}/habits/{date}  correct or remove one day

Request logs carry method, route template, status and duration only. Message
text is never logged.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import secrets
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.api.clinical import add_clinical_routes
from app.api.playground import add_playground_routes
from app.api.review import add_review_routes
from app.config import FEEDBACK_LOG_PATH, REVIEW_DIR, Settings
from app.core.risk import RiskState
from app.services.tracker import Habits
from app.services.conversation import ChatState, ConversationEngine, Reply
from app.services.crisis import crisis_links
from app.services.session_store import dump_state

CONSENT_VERSION = "2026-12-draft"  # wording pending counsel review (PRD 11.6)
SESSION_ID = r"^[A-Za-z0-9_-]{1,64}$"
MAX_MESSAGE_CHARS = 2000
MAX_BODY_BYTES = 64 * 1024  # the longest message, every character escaped, is about 24 KB
MAX_LIVE_SESSIONS = 2000  # idle ones beyond this are dropped from memory and reload from disk
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
SECURITY_HEADERS = {
    # Everything is served from this origin; tel: links are navigation, not fetches.
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
                               "object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

log = logging.getLogger("mindbridge.http")


# ----- request bodies -------------------------------------------------------


class ConsentIn(BaseModel):
    accepted: bool
    age_confirmed: bool  # FR-1.4
    consent_version: str = Field(max_length=32)
    person: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")  # this browser's earlier records


class ChatIn(BaseModel):
    session_id: str = Field(pattern=SESSION_ID)
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class SafetyAnswerIn(BaseModel):
    session_id: str = Field(pattern=SESSION_ID)
    answer: Literal["yes", "no", "not_sure", "prefer_not_to_say"]


class MoodIn(BaseModel):
    session_id: str = Field(pattern=SESSION_ID)
    rating: int = Field(ge=1, le=10)
    context: Literal["check_in", "before_exercise", "after_exercise"] = "check_in"
    exercise_id: str | None = Field(default=None, max_length=64)


class FeedbackIn(BaseModel):
    session_id: str = Field(pattern=SESSION_ID)
    kind: Literal["thumbs_up", "thumbs_down", "not_needed", "report_problem"]
    reply_kind: str | None = Field(default=None, max_length=32)


# ----- helpers --------------------------------------------------------------


class RateLimiter:
    """Sliding window per key.

    shortcut: in-memory and per process; move to the gateway or Redis before
    running more than one worker.
    """

    def __init__(self, limit: int, window_s: float = 60.0, clock=time.monotonic):
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


def reply_json(r: Reply, question_text: str = "") -> dict:
    return {
        "text": r.text,
        "kind": r.kind,
        "exercise_id": r.exercise_id,
        "risk_state": f"RS-{int(r.session_state)}",
        "resources": [asdict(link) for link in r.resources],
        "resources_style": r.resources_style,
        "resources_note": r.resources_note,
        "quick_replies": list(r.quick_replies),
        "safety_question": r.safety_question,
        "safety_question_text": (r.safety_prompt or question_text) if r.safety_question else "",
        "safety_options": list(r.safety_options),
        "safety_labels": dict(r.safety_labels),
        "saved": r.saved,
        "language": r.language,
        "original": r.original,
    }


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _jsonl_rows(path: Path):
    """Rows of a .jsonl file. A line cut short by a crash is skipped, not fatal."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            yield json.loads(line)
        except ValueError:
            continue


def _read_jsonl(path: Path, session_id: str) -> list[dict]:
    return [row for row in _jsonl_rows(path) if row.get("session_id") == session_id]


# ----- app ------------------------------------------------------------------


def create_app(
    engine: ConversationEngine | None = None,
    *,
    feedback_path: Path = FEEDBACK_LOG_PATH,
    chat_limit_per_min: int = 20,
    session_limit_per_min: int = 5,
    review_dir: Path = REVIEW_DIR,
    review_key: str | None = None,
) -> FastAPI:
    if engine is None:
        from app.bootstrap import build_engine

        settings = Settings()
        engine = build_engine(settings, chat=settings.chat_model != "none")

    app = FastAPI(title="MindBridge prototype API", version="0.5")

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError):
        # The default handler echoes the input back; a lone surrogate in it crashed the response (500).
        return JSONResponse({"detail": [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]}, 422)
    app.state.engine = engine
    chats: OrderedDict[str, ChatState] = OrderedDict()  # live sessions (in-memory history), oldest first
    session_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
    cache_lock = threading.Lock()
    file_lock = threading.Lock()
    chat_limit = RateLimiter(chat_limit_per_min)
    session_limit = RateLimiter(session_limit_per_min)
    feedback_path = Path(feedback_path)
    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    question = engine.content.get("safety_question", "")
    exercises = {e.id: e for e in engine.exercises}

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            size = request.headers.get("content-length", "")
            if "transfer-encoding" in request.headers:  # no size given: the web page always sends one
                response = JSONResponse({"detail": "Send the size of the request."}, 411)
            elif size.isdigit() and int(size) > MAX_BODY_BYTES:  # refused before it is read into memory
                response = JSONResponse({"detail": "That request is too large."}, 413)
            else:
                response = await call_next(request)
            status = response.status_code
            response.headers.update(SECURITY_HEADERS)
            return response
        finally:
            route = request.scope.get("route")
            log.info(json.dumps({
                "method": request.method,
                "route": getattr(route, "path", "unmatched"),
                "status": status,
                "ms": round((time.perf_counter() - start) * 1000, 1),
            }))

    def client_key(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def limit(limiter: RateLimiter, request: Request) -> None:
        if not limiter.allow(client_key(request)):
            raise HTTPException(
                429, "Too many requests. The Get support numbers stay available at GET /resources."
            )

    def consented_state(session_id: str) -> ChatState:
        with cache_lock:
            state = chats.get(session_id)
            if state is None:
                state = engine.load_state(session_id)  # resumes after a restart
                if state.consent is None:
                    raise HTTPException(403, "Consent is required before chatting.")
                chats[session_id] = state
            chats.move_to_end(session_id)
            for old in list(chats):  # drop the longest-idle sessions; their state is on disk
                if len(chats) <= MAX_LIVE_SESSIONS:
                    break
                if old != session_id and not session_locks[old].locked():
                    del chats[old]
                    session_locks.pop(old, None)
            return state

    @contextmanager
    def locked_state(session_id: str):
        """The session, one request at a time. Looked up again inside the lock: it may have been deleted while waiting."""
        consented_state(session_id)  # an unknown id never gets a lock
        with session_locks[session_id]:
            yield consented_state(session_id)

    @app.post("/sessions", status_code=201)
    def create_session(body: ConsentIn, request: Request):
        limit(session_limit, request)
        if not body.accepted:
            raise HTTPException(403, "Consent was not given.")
        if not body.age_confirmed:
            raise HTTPException(403, "MindBridge is for adults only.")
        state = engine.new_state(uuid.uuid4().hex)
        state.person = body.person or uuid.uuid4().hex
        state.consent = {"version": body.consent_version, "at": _now()}
        with cache_lock:
            chats[state.risk.session_id] = state
            chats.move_to_end(state.risk.session_id)
        opening = engine.opening(state)  # MindBridge starts the conversation (also saves)
        return {"session_id": state.risk.session_id, "person": state.person, "current_consent_version": CONSENT_VERSION,
                "opening": reply_json(opening, question)}

    @app.post("/chat")
    def chat(body: ChatIn, request: Request):
        limit(chat_limit, request)
        with locked_state(body.session_id) as state:
            return reply_json(engine.respond(state, body.message), question)

    @app.post("/chat/safety-answer")
    def safety_answer(body: SafetyAnswerIn, request: Request):
        limit(chat_limit, request)
        with locked_state(body.session_id) as state:
            if state.risk.state < RiskState.RS_2 and not state.pending_check:
                raise HTTPException(409, "No safety question is open for this session.")
            return reply_json(engine.answer_safety_question(state, body.answer), question)

    @app.get("/resources")
    def resources(region: str | None = None, topic: Literal["crisis", "abuse"] = "crisis"):
        links = crisis_links(
            engine.resources,
            RiskState.RS_3,
            region or engine.region,
            topic=topic,
        )
        return {"region": region or engine.region, "resources": [asdict(x) for x in links], "demo": engine.demo}

    @app.get("/exercises/{exercise_id}")
    def exercise(exercise_id: str = PathParam(max_length=64)):
        ex = exercises.get(exercise_id)
        if ex is None:
            raise HTTPException(404, "No such exercise.")
        return {"id": ex.id, "title": ex.title, "category": ex.category, "duration_minutes": ex.duration_minutes,
                "steps": list(ex.steps), "cautions": list(ex.cautions),
                "review_status": ex.review_status}

    @app.post("/mood", status_code=201)
    def mood(body: MoodIn):
        with locked_state(body.session_id) as state:
            moods = engine.record_mood(state, body.rating, body.context, body.exercise_id, at=_now())
            return {"moods": moods}

    @app.get("/sessions/{session_id}/moods")
    def moods(session_id: str = PathParam(pattern=SESSION_ID)):
        return {"moods": consented_state(session_id).moods}

    @app.get("/sessions/{session_id}/habits")
    def habits(session_id: str = PathParam(pattern=SESSION_ID)):
        state = consented_state(session_id)
        return {"days": engine.tracker.recent(state.person) if engine.tracker and state.person else []}

    @app.put("/sessions/{session_id}/habits/{date}")
    def put_habits(body: Habits, date: _dt.date, session_id: str = PathParam(pattern=SESSION_ID)):
        """Replace one day with what the person typed; an empty body removes the day."""
        with locked_state(session_id) as state:
            if not engine.tracker or not state.person:
                raise HTTPException(409, "This conversation started before sleep records existed. Start a new one.")
            if date > _dt.date.today():
                raise HTTPException(422, "That day hasn't happened yet.")
            engine.tracker.put(state.person, date.isoformat(), body.model_dump(exclude_none=True))
            return {"days": engine.tracker.recent(state.person)}

    @app.post("/feedback", status_code=201)
    def feedback(body: FeedbackIn):
        row = {"ts": _now(), "session_id": body.session_id, "kind": body.kind,
               "reply_kind": body.reply_kind}
        with file_lock:
            consented_state(body.session_id)  # inside the lock: a delete removes these rows under the same lock
            with feedback_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        return {"ok": True}

    @app.get("/sessions/{session_id}/export")
    def export(session_id: str = PathParam(pattern=SESSION_ID)):
        state = consented_state(session_id)
        reminder = engine.reminder(state)
        return {
            "session": dump_state(state),
            "reminder": reminder and reply_json(reminder, question),
            "history": list(state.history),  # held in memory only, this process
            "feedback": _read_jsonl(feedback_path, session_id),
            "habits": engine.tracker.recent(state.person, 100_000) if engine.tracker and state.person else [],
            "audit": _read_jsonl(engine.audit.path, session_id) if engine.audit else [],
        }

    @app.delete("/sessions/{session_id}")
    def delete(session_id: str = PathParam(pattern=SESSION_ID)):
        # Waits for a reply being written: that reply saves the session when it is done.
        with session_locks[session_id]:
            with cache_lock:  # file and memory together, so nothing can load the session back in between
                person = (chats.pop(session_id, None) or engine.load_state(session_id)).person
                existed = engine.store.delete(session_id) if engine.store else False
            if engine.tracker and person:
                engine.tracker.delete(person)
            session_locks.pop(session_id, None)
        with file_lock:
            if feedback_path.exists():
                keep = [row for row in _jsonl_rows(feedback_path) if row.get("session_id") != session_id]
                tmp = feedback_path.with_suffix(".tmp")  # write then rename: a crash never half-deletes
                tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in keep), encoding="utf-8")
                os.replace(tmp, feedback_path)
        if not existed:
            raise HTTPException(404, "No such session.")
        return {
            "deleted": ["session state", "chat history", "feedback", "sleep and habit records"],
            # Retention for safety records is an open PRD decision (Section 16).
            "kept": ["audit entries (risk-state changes, no message text)"],
        }

    # Reviewer page API (/review.html). Key from MINDBRIDGE_REVIEW_KEY, else a
    # fresh one per start, printed once so a local reviewer can paste it in.
    key = review_key or os.environ.get("MINDBRIDGE_REVIEW_KEY") or ""
    if not key:
        key = secrets.token_urlsafe(18)
        logging.getLogger("mindbridge.review").warning(
            "Reviewer key for /review.html, /clinical.html and /playground.html (this run only): %s", key)
    add_review_routes(app, engine, review_dir, key)
    add_clinical_routes(app, engine, review_dir, key)
    add_playground_routes(app, engine, key)

    # The web interface (Phase 6). Mounted last so API routes win.
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app

