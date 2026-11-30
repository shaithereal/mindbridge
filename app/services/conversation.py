"""Conversation engine (PRD Sections 6.4, 11.4). No AI model: everything runs on
this server and every reply comes from reviewed wording (companion_content.json).

For every message:
  1. Safety engine (rules + local risk model). Monitors every message, including
     answers to the get-to-know-you questions.
  2. RS-3, a sure crisis: clear tap-to-call numbers the first time; afterwards
     supportive replies with a small reminder line.
  3. RS-2, possible risk: listen and ask what is happening, ask the safety
     question; the helpline is offered as one quiet line when risk first
     appears or comes up again, not on every reply. No exercises.
  4. Risk check unavailable: a short scripted line, no exercises.
  5. Otherwise the companion: get-to-know-you questions, listening, asking
     what happened, then gently offering an exercise the bandit has learned
     tends to help.

Pending clinical review (changes to PRD decisions made for the no-model design):
  - RS-2 no longer pins crisis numbers on screen for the rest of the session;
    they are offered once, quietly, and the "Get support" button stays visible.
  - The conversation continues with listening replies at RS-2 and RS-3.

Each session's safety state, profile and exercise choices are saved, never
message text; history is kept in memory for export only.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.core.risk import RiskState, SafetyEngine, Session
from app.schemas.exercise import Exercise
from app.schemas.resource import Resource
from app.services.audit import AuditLog
from app.services.companion import Companion, Turn, is_short_reply
from app.services.crisis import CrisisLink, crisis_links
from app.services.learning import ExerciseBandit
from app.services.session_store import SessionStore, dump_state, restore_session

SAFETY_ANSWER_OPTIONS = ("yes", "no", "not_sure", "prefer_not_to_say")
HISTORY_LIMIT = 200
RESHOW_AFTER = 3  # at RS-2, numbers and the safety question come back at most every 3 replies
CHECK_IN_GAP = 5  # replies between two check-ins after model-only signals
# Everyday replies the local risk model cannot judge (it raised false alarms on
# "Not really" and "ok"); for these exact replies the rules alone decide.
EVERYDAY_REPLIES = {
    "ok", "okay", "k", "kk", "yes", "yeah", "yep", "yup", "no", "nope", "fine", "good",
    "thanks", "thank you", "sure", "maybe", "idk", "i dont know", "not sure", "hmm",
    "hi", "hello", "hey", "alright", "cool", "nothing", "same", "not really", "sometimes",
    "how are you", "whats up", "good morning", "good night", "bye", "im good", "im fine",
}


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z]+", text.lower().replace("'", "").replace("’", "")))


@dataclass
class ChatState:
    risk: Session
    history: list[dict] = field(default_factory=list)  # in memory only, for export
    rejected: set[str] = field(default_factory=set)
    last_exercise_id: str | None = None
    last_emotion: str = "neutral"
    consent: dict | None = None  # FR-1.3: {"version": ..., "at": ...}
    moods: list[dict] = field(default_factory=list)  # FR-8.1: ratings only, no text
    profile: dict = field(default_factory=dict)  # e.g. {"sleep": "poor", "day": "study"}
    factors: dict = field(default_factory=dict)  # what affects them, e.g. {"late_sleep": "2 a.m."}
    asked: list[str] = field(default_factory=list)  # follow-up questions already asked
    awaiting_permission: bool = False  # asked "would you like a couple of ideas?"
    topic_stage: int = 0  # 0 open, 1 asked what happened, 2 understood -> offer next
    recent: list[str] = field(default_factory=list)  # wording variants used lately
    offer_emotion: str | None = None  # feeling the last exercise was offered for
    awaiting_offer: bool = False  # the last reply suggested an exercise
    turn: int = 0  # replies so far
    resources_turn: int = -100  # reply at which crisis numbers were last shown
    pending_check: bool = False  # asked the safety question after a model-only signal


@dataclass(frozen=True)
class Reply:
    text: str
    kind: str  # small_talk | listen | clarify | offer | exercise_exhausted |
    #            crisis_rs2 | crisis_rs3 | support | scripted
    exercise_id: str | None
    session_state: RiskState
    resources: tuple[CrisisLink, ...] = ()
    resources_style: str = ""  # "" | "quiet" (one small line) | "prominent" (call buttons)
    resources_note: str = ""
    safety_question: bool = False
    safety_options: tuple[str, ...] = ()
    quick_replies: tuple[str, ...] = ()
    safety_prompt: str = ""  # replaces the standard safety question text (follow-up question)
    safety_labels: tuple[tuple[str, str], ...] = ()  # (answer, button label) for the follow-up


def load_content(path: Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_") and k != "review_status"}


class ConversationEngine:
    def __init__(
        self,
        safety: SafetyEngine,
        exercises: list[Exercise],
        content: dict,
        bandit: ExerciseBandit | None = None,
        resources: list[Resource] | None = None,
        region: str = "IN",
        resource_max_age_days: int = 90,
        store: SessionStore | None = None,
        audit: AuditLog | None = None,
        rng: random.Random | None = None,
        semantic=None,
    ):
        self.safety = safety
        self.exercises = exercises
        self.content = content
        self.bandit = bandit or ExerciseBandit(exercises)
        self.companion = Companion(content, exercises, self.bandit, rng, semantic)
        self.resources = list(resources or [])
        self.region = region
        self.resource_max_age_days = resource_max_age_days
        self.store = store
        self.audit = audit
        self.everyday = set(EVERYDAY_REPLIES)

    # ----- sessions ------------------------------------------------------

    def new_state(self, session_id: str) -> ChatState:
        return ChatState(risk=Session(session_id=session_id))

    def load_state(self, session_id: str) -> ChatState:
        """Resume a saved session, or start a new one (history is not saved)."""
        data = self.store.load(session_id) if self.store else None
        if data is None:
            return self.new_state(session_id)
        session, extra = restore_session(session_id, data)
        return ChatState(risk=session, **extra)

    def save_state(self, state: ChatState) -> None:
        if self.store is not None:
            self.store.save(state.risk.session_id, dump_state(state))

    # ----- public entry points ------------------------------------------

    def opening(self, state: ChatState) -> Reply:
        """MindBridge starts the conversation."""
        reply = self._from_turn(self.companion.opening(state), state.risk.state)
        return self._finish(state, reply)

    def respond(self, state: ChatState, text: str) -> Reply:
        state.turn += 1
        before = state.risk.state
        everyday = _normalise(text) in self.everyday or is_short_reply(text)
        decision = self.safety.assess(state.risk, text, use_classifier=not everyday,
                                      check_in_model_only=True)
        if decision.check_in and state.pending_check:
            # Second model-only signal while the check-in is unanswered: treat as possible risk.
            decision = self.safety.escalate(state.risk, RiskState.RS_2, decision)
        reply = self._route(state, text, decision, before)
        if decision.session_state >= RiskState.RS_2 and decision.session_state > before:
            self._audit(
                "risk_escalation", state, before,
                matched_rule_ids=list(decision.matched_rule_ids),
                classifier_failed=decision.classifier_failed,
            )
        state.history = (state.history + [{"role": "user", "content": text},
                                          {"role": "assistant", "content": reply.text}])[-HISTORY_LIMIT:]
        return self._finish(state, reply)

    def answer_safety_question(self, state: ChatState, answer: str) -> Reply:
        """Apply the person's answer to the safety question (PRD 6.4)."""
        if answer not in SAFETY_ANSWER_OPTIONS:
            raise ValueError(f"unknown safety answer: {answer!r}")
        before = state.risk.state
        if state.pending_check and before < RiskState.RS_2:
            state.pending_check = False
            if answer in ("no", "prefer_not_to_say"):  # check-in answered: carry on normally
                self._audit("check_in_answer", state, before, answer=answer)
                return self._finish(state, Reply(self.content["check_in_no"], "listen", None, before))
        eff = self.safety.record_safety_answer(state.risk, answer)
        self._audit("safety_answer", state, before, answer=answer)
        if eff >= RiskState.RS_3 and before < RiskState.RS_3:
            reply = self._crisis(state, self.content["rs3_first"], "crisis_rs3", eff, "prominent")
        else:
            reply = Reply(self.content["rs2_after_answer"], "support", None, eff)
        return self._finish(state, reply)

    def record_mood(self, state: ChatState, rating: int, context: str,
                    exercise_id: str | None = None, at: str | None = None) -> list[dict]:
        """Save a mood rating; after an exercise, it teaches the bandit whether it helped."""
        state.moods.append({"at": at, "rating": rating, "context": context, "exercise_id": exercise_id})
        if context == "after_exercise" and exercise_id:
            before = next((m["rating"] for m in reversed(state.moods[:-1])
                           if m["context"] == "before_exercise" and m["exercise_id"] == exercise_id), None)
            if before is not None:
                emotion = state.offer_emotion or state.last_emotion or "neutral"
                self.bandit.record(emotion, exercise_id, helped=rating - before >= 1)
        self.save_state(state)
        return state.moods

    # ----- routing -------------------------------------------------------

    def _route(self, state: ChatState, text: str, decision, before: RiskState) -> Reply:
        eff = decision.session_state
        if decision.check_in and state.turn - state.resources_turn >= CHECK_IN_GAP:
            # Only the risk model (not the rules) saw risk: not a sure crisis.
            # Check in gently instead of switching the whole chat to crisis mode.
            state.pending_check = True
            if decision.follow_up:  # just under the crisis line: ask what they meant, no numbers yet
                state.resources_turn = state.turn
                options = self.content["follow_up_options"]
                return Reply(self.content["follow_up"], "follow_up", None, eff, safety_question=True,
                             safety_options=tuple(options), safety_prompt=self.content["follow_up_question"],
                             safety_labels=tuple(options.items()))
            return self._crisis(state, self.content["check_in"], "check_in", eff, "quiet",
                                self.content["rs2_resource_line"], ask=True,
                                links_for=RiskState.RS_2)
        if eff >= RiskState.RS_2:
            escalated = eff > before
            risky_now = decision.message_state >= RiskState.RS_2
            if eff >= RiskState.RS_3:
                if escalated:
                    return self._crisis(state, self.content["rs3_first"], "crisis_rs3", eff, "prominent")
                return self._crisis(state, self.companion.pick(state, "rs3_listen"), "support", eff,
                                    "quiet", self.content["rs3_resource_line"])
            unanswered = state.risk.safety_answer is None
            if escalated:
                state.last_emotion = "neutral"
                state.topic_stage = 0
                return self._crisis(state, self.content["rs2_first"], "crisis_rs2", eff,
                                    "quiet", self.content["rs2_resource_line"], unanswered)
            if risky_now:  # risk words again: reviewed RS-2 wording, never a generic reflection
                text_out = self.companion.pick(state, "rs2_listen")
                if state.turn - state.resources_turn >= RESHOW_AFTER:
                    return self._crisis(state, text_out, "support", eff, "quiet",
                                        self.content["rs2_resource_line"], unanswered)
                return Reply(text_out, "support", None, eff)
            # Keep listening and asking what happened; no exercises at RS-2.
            return self._from_turn(self.companion.respond(state, text, allow_offer=False), eff)

        if not decision.model_reply_allowed:  # risk check failed: no exercises
            return Reply(self.content["classifier_unavailable"], "scripted", None, eff)

        return self._from_turn(self.companion.respond(state, text), eff)

    # ----- helpers -------------------------------------------------------

    def _crisis(self, state, text: str, kind: str, eff: RiskState, style: str,
                note: str = "", ask: bool = False, links_for: RiskState | None = None) -> Reply:
        links = crisis_links(self.resources, links_for or eff, self.region, self.resource_max_age_days)
        state.resources_turn = state.turn
        return Reply(text, kind, None, eff, resources=links, resources_style=style if links else "",
                     resources_note=note if links else "", safety_question=ask,
                     safety_options=SAFETY_ANSWER_OPTIONS if ask else ())

    @staticmethod
    def _from_turn(turn: Turn, eff: RiskState) -> Reply:
        return Reply(turn.text, turn.kind, turn.exercise_id, eff, quick_replies=turn.quick_replies)

    def _finish(self, state: ChatState, reply: Reply) -> Reply:
        self.save_state(state)
        return reply

    def _audit(self, event: str, state: ChatState, before: RiskState, **details) -> None:
        if self.audit is not None:
            self.audit.record(event, state.risk.session_id, before, state.risk.state, **details)
