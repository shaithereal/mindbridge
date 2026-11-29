"""Phase 3: conversation engine (PRD Sections 6.4, 8.1, 11.4).

Order of checks for every user message:
  1. Safety engine (Phase 2). RS-2 and RS-3 return scripted crisis text.
     The model is never called in these states.
  2. Classifier unavailable (PRD 6.6). Scripted text, no model call.
  3. Rejection of the last exercise (FR-5.7). Deterministic next exercise.
  4. Low-confidence emotion (FR-4.2). Scripted clarifying question.
  5. Model reply with the detected emotion and suggested exercise in context.
  6. Output filter (FR-6.15). A violating reply is replaced by scripted text.

The model never decides safety. It only writes replies in states that allow it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from app.core.risk import RiskState, SafetyEngine, Session
from app.schemas.exercise import Exercise
from app.services.emotion import classify_emotion
from app.services.exercises import is_rejection, render_reason, select_exercise
from app.services.llm import LLMError, LLMGateway
from app.services.output_filter import check_reply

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


@dataclass
class ChatState:
    risk: Session
    history: list[dict] = field(default_factory=list)
    rejected: set[str] = field(default_factory=set)
    last_exercise_id: str | None = None
    last_emotion: str = "neutral"


@dataclass(frozen=True)
class Reply:
    text: str
    kind: str  # crisis_rs2 | crisis_rs3 | scripted | clarify | exercise |
    #            exercise_exhausted | model | filtered | fallback
    exercise_id: str | None
    session_state: RiskState
    model_called: bool
    violations: tuple[str, ...] = ()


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
    ):
        self.safety = safety
        self.gateway = gateway
        self.exercises = exercises
        self.scripted = scripted
        self.emotion_threshold = emotion_threshold

    def new_state(self, session_id: str) -> ChatState:
        return ChatState(risk=Session(session_id=session_id))

    def respond(self, state: ChatState, text: str) -> Reply:
        decision = self.safety.assess(state.risk, text)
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
        if ex is not None:
            state.last_exercise_id = ex.id
        return self._reply(
            self.scripted["model_unavailable"], "fallback", ex.id if ex else None, eff
        )

    @staticmethod
    def _reply(text: str, kind: str, exercise_id: str | None, eff: RiskState) -> Reply:
        return Reply(text, kind, exercise_id, eff, False)
