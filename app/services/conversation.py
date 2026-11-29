"""Phase 3 and 4: conversation engine (PRD Sections 6.4, 8.1, 9.6, 11.4).

Order of checks for every user message:
  1. Safety engine (Phase 2). RS-2 and RS-3 return scripted crisis text.
     The model is never called in these states.
  2. Classifier unavailable (PRD 6.6). Scripted text, no model call.
  3. Rejection of the last exercise (FR-5.7). Deterministic next exercise.
  4. Low-confidence emotion (FR-4.2). Scripted clarifying question.
  5. Model reply with the detected emotion and suggested exercise in context.
     With no model (offline or scripted-only, PRD 9.6) a scripted reply offers
     the same exercise instead.
  6. Output filter (FR-6.15). A violating reply is replaced by scripted text.

Phase 4 adds, for every reply:
  - Crisis numbers from the resource directory whenever the session is at
    RS-2 or above (FR-6.3, FR-6.4), with tap-to-call links (FR-6.12).
  - The RS-2 safety-question flag, so the interface can show its buttons.
  - Saving the session's safety state so it survives a restart (PRD 6.7).
  - An audit entry when the session reaches RS-2 or RS-3 (FR-6.9).

The model never decides safety. It only writes replies in states that allow it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

from app.core.risk import RiskState, SafetyEngine, Session
from app.schemas.exercise import Exercise
from app.schemas.resource import Resource
from app.services.audit import AuditLog
from app.services.crisis import CrisisLink, crisis_links
from app.services.emotion import classify_emotion
from app.services.exercises import is_rejection, render_reason, select_exercise
from app.services.llm import LLMError, LLMGateway
from app.services.output_filter import check_reply
from app.services.session_store import SessionStore, dump_state, restore_session

SYSTEM_PROMPT = (
    "You are MindBridge, a warm, patient, humble AI wellbeing companion. "
    "You are not a doctor, therapist or human. "
    "Reflect the person's feeling before offering anything. "
    "Keep replies short, two to four sentences, and ask at most one question. "
    "Do not diagnose, give medication or dosage advice, or agree with harsh beliefs "
    "about yourself or others; gently offer another view instead. "
    "Never say you are a human. "
    "If the person mentions wanting to die or harming themselves, say you want them "
    "to reach a person now."
)

EMOTION_CONFIDENCE_THRESHOLD = 0.6
HISTORY_TURNS = 10
SAFETY_ANSWER_OPTIONS = ("yes", "no", "not_sure", "prefer_not_to_say")


@dataclass
class ChatState:
    risk: Session
    history: list[dict] = field(default_factory=list)
    rejected: set[str] = field(default_factory=set)
    last_exercise_id: str | None = None
    last_emotion: str = "neutral"
    consent: dict | None = None  # FR-1.3: {"version": ..., "at": ...}
    moods: list[dict] = field(default_factory=list)  # FR-8.1: ratings only, no text


@dataclass(frozen=True)
class Reply:
    text: str
    kind: str  # crisis_rs2 | crisis_rs3 | scripted | clarify | exercise |
    #            exercise_exhausted | model | filtered | fallback
    exercise_id: str | None
    session_state: RiskState
    model_called: bool
    violations: tuple[str, ...] = ()
    # Phase 4: numbers to show on screen, never inside `text`.
    resources: tuple[CrisisLink, ...] = ()
    # Phase 4: show the RS-2 safety question with these answer buttons.
    safety_question: bool = False
    safety_options: tuple[str, ...] = ()


def load_scripted(path: Path) -> dict[str, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_") and k != "review_status"}


class ConversationEngine:
    def __init__(
        self,
        safety: SafetyEngine,
        gateway: LLMGateway | None,
        exercises: list[Exercise],
        scripted: dict[str, str],
        emotion_threshold: float = EMOTION_CONFIDENCE_THRESHOLD,
        resources: list[Resource] | None = None,
        region: str = "IN",
        resource_max_age_days: int = 90,
        store: SessionStore | None = None,
        audit: AuditLog | None = None,
    ):
        self.safety = safety
        self.gateway = gateway
        self.exercises = exercises
        self.scripted = scripted
        self.emotion_threshold = emotion_threshold
        self.resources = list(resources or [])
        self.region = region
        self.resource_max_age_days = resource_max_age_days
        self.store = store
        self.audit = audit

    # ----- sessions ------------------------------------------------------

    def new_state(self, session_id: str) -> ChatState:
        return ChatState(risk=Session(session_id=session_id))

    def load_state(self, session_id: str) -> ChatState:
        """Resume a saved session, or start a new one.

        History is not saved, so a resumed session keeps its risk state and
        exercise choices but starts with an empty chat history.
        """
        data = self.store.load(session_id) if self.store else None
        if data is None:
            return self.new_state(session_id)
        session, extra = restore_session(session_id, data)
        return ChatState(risk=session, **extra)

    # ----- public entry points ------------------------------------------

    def respond(self, state: ChatState, text: str) -> Reply:
        before = state.risk.state
        decision = self.safety.assess(state.risk, text)
        reply = self._route(state, text, decision)
        if decision.session_state >= RiskState.RS_2 and decision.session_state > before:
            self._audit(
                "risk_escalation", state, before,
                matched_rule_ids=list(decision.matched_rule_ids),
                classifier_failed=decision.classifier_failed,
            )
        return self._finish(state, reply)

    def answer_safety_question(self, state: ChatState, answer: str) -> Reply:
        """Apply the person's answer to the RS-2 safety question (PRD 6.4)."""
        before = state.risk.state
        eff = self.safety.record_safety_answer(state.risk, answer)
        self._audit("safety_answer", state, before, answer=answer)
        if eff >= RiskState.RS_3:
            reply = self._reply(self.scripted["rs3_message"], "crisis_rs3", None, eff)
        else:
            reply = self._reply(self.scripted["rs2_message"], "crisis_rs2", None, eff)
        return self._finish(state, reply)

    # ----- routing -------------------------------------------------------

    def _route(self, state: ChatState, text: str, decision) -> Reply:
        eff = decision.session_state

        if decision.crisis_screen:
            if eff == RiskState.RS_3:
                return self._reply(self.scripted["rs3_message"], "crisis_rs3", None, eff)
            return self._reply(self.scripted["rs2_message"], "crisis_rs2", None, eff)

        if not decision.model_reply_allowed:
            return self._reply(self.scripted["classifier_unavailable"], "scripted", None, eff)

        if is_rejection(text) and state.last_exercise_id:
            return self._handle_rejection(state, eff)

        emotion = classify_emotion(text)
        if emotion.confidence < self.emotion_threshold:
            return self._reply(self.scripted["clarify"], "clarify", None, eff)

        state.last_emotion = emotion.emotion
        ex = select_exercise(emotion.emotion, self.exercises, state.rejected)

        if self.gateway is None:
            return self._fallback(state, eff, ex)

        messages = state.history[-(HISTORY_TURNS * 2):] + [{"role": "user", "content": text}]
        try:
            reply_text = self.gateway.generate(self._system(emotion, ex), messages)
        except LLMError:
            return self._fallback(state, eff, ex)

        violations = tuple(check_reply(reply_text))
        if violations:
            final = self.scripted["filtered_fallback"]
            kind = "filtered"
        else:
            final = reply_text
            kind = "model"

        state.history.append({"role": "user", "content": text})
        state.history.append({"role": "assistant", "content": final})
        if ex is not None:
            state.last_exercise_id = ex.id
        return Reply(final, kind, ex.id if ex else None, eff, True, violations)

    # ----- helpers -------------------------------------------------------

    def _finish(self, state: ChatState, reply: Reply) -> Reply:
        eff = state.risk.state
        asking = eff == RiskState.RS_2 and state.risk.safety_answer is None
        reply = replace(
            reply,
            resources=crisis_links(
                self.resources, eff, self.region, self.resource_max_age_days
            ),
            safety_question=asking,
            safety_options=SAFETY_ANSWER_OPTIONS if asking else (),
        )
        self.save_state(state)
        return reply

    def save_state(self, state: ChatState) -> None:
        if self.store is not None:
            self.store.save(state.risk.session_id, dump_state(state))

    def _audit(self, event: str, state: ChatState, before: RiskState, **details) -> None:
        if self.audit is not None:
            self.audit.record(event, state.risk.session_id, before, state.risk.state, **details)

    def _system(self, emotion, ex: Exercise | None) -> str:
        context = (
            f"Detected: emotion={emotion.emotion}, intensity={emotion.intensity}, "
            f"stressor={emotion.stressor or 'unspecified'}."
        )
        if ex is not None:
            context += (
                f" Suggested exercise, offer briefly without listing steps: {ex.title}. "
                f"Reason to share: {render_reason(ex, emotion.emotion)}"
            )
        return f"{SYSTEM_PROMPT}\n\n{context}"

    def _handle_rejection(self, state: ChatState, eff: RiskState) -> Reply:
        state.rejected.add(state.last_exercise_id)
        ex = select_exercise(state.last_emotion, self.exercises, state.rejected)
        if ex is None:
            return self._reply(
                self.scripted["no_more_exercises"], "exercise_exhausted", None, eff
            )
        state.last_exercise_id = ex.id
        text = (
            f"{self.scripted['rejection_ack']} Let's try {ex.title}. "
            f"{render_reason(ex, state.last_emotion)}"
        ).strip()
        return self._reply(text, "exercise", ex.id, eff)

    def _fallback(self, state: ChatState, eff: RiskState, ex: Exercise | None) -> Reply:
        """Offline / scripted-only reply (PRD 9.6): still offers an exercise."""
        text = self.scripted["model_unavailable"]
        if ex is not None:
            state.last_exercise_id = ex.id
            text = (
                f"{text} {self.scripted['offline_exercise_offer']} {ex.title}. "
                f"{render_reason(ex, state.last_emotion)}"
            ).strip()
        return self._reply(text, "fallback", ex.id if ex else None, eff)

    @staticmethod
    def _reply(text: str, kind: str, exercise_id: str | None, eff: RiskState) -> Reply:
        return Reply(text, kind, exercise_id, eff, False)
