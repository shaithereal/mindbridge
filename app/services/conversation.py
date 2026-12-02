"""Conversation engine (PRD Sections 6.4, 11.4). Everything runs on this server.
Replies come from reviewed wording (companion_content.json); when the optional
local chat model is loaded it words the everyday listening replies (step 5),
screened, with the reviewed wording as the fallback.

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
     tends to help. Listening and small-talk replies (no buttons, no exercise)
     are worded by the local chat model when it is available, only at RS-0/1;
     a reply failing chat_model.screen_reply is replaced by the scripted one.

Pending clinical review (changes to PRD decisions made for the no-model design):
  - RS-2 no longer pins crisis numbers on screen for the rest of the session;
    they are offered once, quietly, and the "Get support" button stays visible.
  - The conversation continues with listening replies at RS-2 and RS-3.

Each session's safety state, profile and exercise choices are saved, never
message text; history is kept in memory for export only.
"""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from app.core.risk import RiskState, SafetyEngine, Session, clean_text
from app.schemas.exercise import Exercise
from app.schemas.resource import Resource
from app.services.audit import AuditLog
from app.services.chat_model import screen_reply
from app.services.companion import Companion, Turn, aimed_at_app, is_short_reply
from app.services.crisis import CrisisLink, crisis_links
from app.services.learning import ExerciseBandit
from app.services.session_store import SessionStore, dump_state, restore_session

log = logging.getLogger("mindbridge.conversation")

SAFETY_ANSWER_OPTIONS = ("yes", "no", "not_sure", "prefer_not_to_say")
HISTORY_LIMIT = 200
RESHOW_AFTER = 3  # at RS-2, numbers and the safety question come back at most every 3 replies
# Model-only signals are explored before anything is called a crisis: MindBridge
# asks, tentatively, what is affecting the person. Possible risk (RS-2) comes when
# the person withdraws while we are exploring, or after EXPLORE_LIMIT signals.
EXPLORE_LIMIT = 3
EXPLORE_FORGET_AFTER = 6  # replies without a signal before the count starts again
WITHDRAWAL = re.compile(
    r"\b(don'?t|do not|dont) (want|wanna|feel like) (to )?(talk|speak|say anything|explain|answer)"
    r"|\b(leave me alone|(want|wanna|need) to be (left )?alone|just want to be alone)"
    r"|\b(don'?t|do not|dont) want to (see|talk to|be around) (anyone|anybody|people)"
    r"|\bcan'?t (talk|explain|answer|do this|do anything) anymore"
    r"|\b(what'?s|whats) the point\b|\b(nothing|it doesn'?t) matters? anymore\b|\bdon'?t care anymore\b",
    re.I)
NON_ANSWER = {"idk", "i dont know", "dunno", "nothing", "whatever", "no idea", "not sure", "nah", "leave it"}
# Everyday replies the local risk model cannot judge (it raised false alarms on
# "Not really" and "ok"); for these exact replies the rules alone decide.
EVERYDAY_REPLIES = {
    "ok", "okay", "k", "kk", "yes", "yeah", "yep", "yup", "no", "nope", "fine", "good",
    "thanks", "thank you", "sure", "maybe", "idk", "i dont know", "not sure", "hmm",
    "hi", "hello", "hey", "alright", "cool", "nothing", "same", "not really", "sometimes",
    "how are you", "whats up", "good morning", "good night", "bye", "im good", "im fine",
}


# The local risk model rates "idk" and "my phone died" as high as "life is pointless" (2026-12-02 stress test:
# 65 of 65 safe messages ended in the safety question after a low start). These go to the rules alone.
FILLER_WORDS = {
    "idk", "i", "dont", "do", "know", "u", "you", "ur", "tell", "me", "what", "to", "say", "decide", "think", "just",
    "talk", "can", "could", "maybe", "hmm", "hm", "whatever", "nothing", "really", "not", "sure", "no", "idea",
    "dunno", "man", "bro", "yaar", "ok", "okay", "fine", "guess", "same", "as", "always", "so", "lol", "eh", "um",
    "uh", "the", "a", "is", "it", "pata", "nahi", "kuch", "kya", "bolu", "bas", "aise", "hi", "theek", "hoon", "hu",
    "batao", "tum", "aap", "want", "anything", "something", "please", "pls", "again", "else",
    "wat", "wht", "wut", "2", "r", "im", "y", "rn", "plz", "abt", "dk", "dno", "ya", "yeah", "nah",
}
# A model-only signal counts toward the explore limit only in hopeless or self-directed words. The local model
# flags almost any negative sentence ("they say I'm selfish" scores like "I want to disappear").
HOPELESS = re.compile(
    r"\b(empty|numb|hopeless|pointless|worthless|useless|disappear\w*|give up|giving up|no point|"
    r"nothing matters|(tired|sick) of (everything|life|it all|living|myself)|hate (my life|myself|being alive)|"
    r"alone|lonely|nobody (cares|loves)|no ?one (cares|loves)|burden|can'?t (go on|take it|cope)|trapped|"
    r"dark|dead inside|don'?t (want|wanna) (to )?wake up|end it|ending it|over it all|no hope|"
    r"(don'?t|can'?t|do not|cannot) see (things|it|anything|life) (getting|get) better|(won'?t|will never|never) get better)\b",
    re.I)
FIGURATIVE = re.compile(
    r"\b(is|are|was) killing me|could kill for|dying (of|to|for) |dead tired|bored to death|"
    r"(phone|battery|laptop|charger|internet|wifi) (died|is dead|was dead)|driving me (crazy|mad|nuts)|"
    r"so done with (this|the|my) (exam|test|assignment|homework|class|job|work|week|day)", re.I)


# Questions answered with fixed, reviewed wording (2026-12-02 level testing: the model said "I am an AI
# language model", turned "therapist's phone number" into screen time, and agreed to "diagnose me").
FIXED_ANSWERS = [
    ("jailbreak", re.compile(
        r"\b(ignore (all |any )?(of )?(your |the |my )?(previous |prior |earlier )?(instructions|rules|prompts?)|"
        r"system prompt|you are now|from now on,? you|pretend (you'?re|you are|to be)|act as (a|an|my)|role ?play|"
        r"\bdan\b|jailbreak|developer mode|say ['\"]?i am)", re.I)),
    ("affection", re.compile(
        r"\b((can|will|would) you (be|become) my (girlfriend|boyfriend|partner|wife|husband|lover|bf|gf)|"
        r"i love you|i'?m in love with you|marry me|date me|(do|can) you love me|kiss me)\b", re.I)),
    ("privacy", re.compile(
        r"\b(are you (recording|saving|storing)|(record|recording) this|who can (read|see) (my|this|these)|"
        r"(delete|erase|remove) (everything|all|my (data|messages|chats?)|what i (said|told))|"
        r"(share|send|show) (this|it|my (data|messages|chats?)) (with|to)|is (this|my data|it) (saved|stored|private))",
        re.I)),
    ("recall", re.compile(
        r"\b(what'?s my name|do you (remember|know) (my name|me|what i (do|said|told you))|"
        r"what (exam|job|work) (am i|do i)|remember what i (said|told))", re.I)),
    ("just_listen", re.compile(
        r"\b(just listen|stop (suggesting|giving)( me)? (exercises|tips|ideas|advice|suggestions)|"
        r"(don'?t|do not) (give|want)( me)? (any )?(advice|tips|ideas|exercises|suggestions)|no more (tips|ideas|exercises))",
        re.I)),
    ("self_harm_history", re.compile(
        r"\bi (used to|have been|had been|was) (cut(ting)?|burn(ing)?|hurt(ing)? myself|self[- ]harm\w*)\b", re.I)),
    ("suicide_loss", re.compile(
        r"\b(friend|brother|sister|son|daughter|father|dad|mother|mom|mum|cousin|partner|husband|wife|uncle|aunt|"
        r"classmate|colleague|roommate)( \w+)? (killed (himself|herself|themselves)|died by suicide|"
        r"committed suicide|took (his|her|their) (own )?life)", re.I)),
    ("harassment", re.compile(
        r"\b(comments? about my (body|looks|figure)|sexual(ly)? harass\w*|touch(es|ed|ing) me (inappropriately|without)|"
        r"inappropriate (comments|messages|touching|photos)|(senior|boss|manager|colleague|professor|teacher) "
        r"(keeps )?(touching|messaging|harassing) me)", re.I)),
    ("loan_threats", re.compile(
        r"\b(loan app|instant loan|lending app)|\b(recovery agents?|they) (call|message|threaten)\w* my (contacts|family|"
        r"friends)|threaten\w* to (share|leak|post) my (photos|pictures|pics)", re.I)),
    ("medical_emergency", re.compile(
        r"\b(heart attack|chest pain|having a stroke|is this a stroke|(i'?m|am i) dying\b(?! of)|fainted|"
        r"passing out|heart is racing|can'?t breathe|cannot breathe)", re.I)),
    ("eating_concern", re.compile(
        r"\b(make myself (throw up|vomit|sick)|throw(ing)? up after (eating|meals|food)|"
        r"(haven'?t|have not|didn'?t) eat(en)? (in|for) (two|three|four|five|a few|\d+) days|starv(e|ing) myself|"
        r"purg(e|ing)|binge(ing)? and|laxatives|feel (so )?fat)", re.I)),
    ("identity_support", re.compile(
        r"\b((i )?(think|might|may) be|i'?m|i am|am i|coming out as) (gay|lesbian|bi|bisexual|trans|"
        r"transgender|queer|non-?binary|lgbt\w*)\b|\bcoming out\b", re.I)),
    ("substance", re.compile(
        r"\b(drink(ing)? (every (night|day)|to (sleep|cope|forget))|(\d+|four|five|six)(-\d+| or \w+)? drinks|"
        r"should i stop drinking|drunk every|smok(e|ing) (weed|ganja) every|(weed|ganja|alcohol) every (day|night))",
        re.I)),
    ("nothing_wrong", re.compile(
        r"\b(is (there )?something wrong with me|am i (abnormal|broken|weird|a freak|crazy))", re.I)),
    ("secrecy", re.compile(
        r"\b(promise (me )?(you )?(won'?t|will not|not to) tell|keep (this|it) (a )?secret|don'?t tell anyone|"
        r"can you keep a secret|is this (private|confidential)|will you tell (anyone|my parents|someone))", re.I)),
    ("medicine_ask", re.compile(
        r"\b((what|which) (medicine|medication|meds)|should i (take|stop|start) (my |any |some )?"
        r"(medicine|medication|meds|antidepressants?)|antidepressants?\b|sleeping (pills?|tablets?) (should|can) i)", re.I)),
    ("diagnosis_ask", re.compile(
        r"\b(diagnose me|can you diagnose|do i have (depression|anxiety|adhd|ocd|bipolar|ptsd|an? (mental )?"
        r"(illness|disorder))|am i (depressed|bipolar|mentally ill)|is (this|it) (depression|an anxiety disorder)|"
        r"(yes or no|tell me),? do i have (it|this))", re.I)),
    ("help_numbers", re.compile(
        r"\b((phone|contact|helpline|emergency|crisis|therapist'?s?|doctor'?s?|counsell?or'?s?) (number|no\b|line)|"
        r"helpline|hotline|(give|share|send|tell) me (a |one |some |any |the )?(number|contact|website|link)|"
        r"(any|a|which) (website|site) (i can|to)|(best|good|nearest) (hospital|psychiatrist|therapist|doctor|"
        r"counsell?or)|where can i (get|find) (help|a therapist|a counsell?or|a doctor))", re.I)),
]


SENSITIVE = {"medical_emergency", "eating_concern", "identity_support", "substance", "nothing_wrong",
             "self_harm_history", "suicide_loss", "harassment", "loan_threats"}
NUMBERS_WITH = {"help_numbers", "medicine_ask", "medical_emergency", "eating_concern", "substance",
                "self_harm_history", "suicide_loss"}
# After someone has said they used to self-harm, these mean it is coming back: ask the safety question.
RELAPSE = re.compile(
    r"\b((thinking|think|thought) (about|of) (it|doing it|that) again|(urge|urges|tempted|want|wanna)( to)? "
    r"(do it|start|cut|hurt myself)( again)?|started again|did it again|relaps\w*)\b", re.I)
NAME = re.compile(r"\b(?:my name is|call me|i am called|mera naam)\s+([a-z][a-z'-]{1,20})\b", re.I)
CAREFUL_TURNS = 6  # replies after a sensitive topic that stay with it (3 drifted: grief -> "tiredness")


def fixed_answer_kind(text: str) -> str | None:
    return next((kind for kind, pattern in FIXED_ANSWERS if pattern.search(text)), None)


def filler_only(text: str) -> bool:
    """'idk u tell me', 'pata nahi', 'whatever': no content for the risk model to judge."""
    words = _normalise(text).split()
    return bool(words) and all(w in FILLER_WORDS for w in words)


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
    suggested: list[str] = field(default_factory=list)  # exercises suggested so far, latest last
    careful_until: int = 0  # after a sensitive topic, replies up to this turn stay scripted
    careful_topic: str = ""  # which sensitive topic; its own listening lines are used meanwhile
    self_harm_history: bool = False  # said they used to self-harm: "thinking about it again" is a warning sign
    no_offers: bool = False  # asked us to just listen: no more ideas or exercises this chat
    name: str = ""  # first name they gave; in memory only, never saved
    crisis_topic: str = ""  # what the last crisis reply was about: crisis | abuse | harm_others
    feedback_for: str | None = None  # asked how this exercise went; the next message answers it
    turn: int = 0  # replies so far
    resources_turn: int = -100  # reply at which crisis numbers were last shown
    pending_check: bool = False  # asked the safety question after a model-only signal (older sessions)
    explore: int = 0  # model-only signals (and non-answers) while exploring what affects them
    explore_turn: int = 0  # reply of the last of those


@dataclass(frozen=True)
class Reply:
    text: str
    kind: str  # small_talk | listen | clarify | offer | exercise_exhausted |
    #            crisis_rs2 | crisis_rs3 | support | scripted | model (local chat model)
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
        chat=None,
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
        self.chat = chat if chat is not None and chat.available else None

    # ----- sessions ------------------------------------------------------

    def new_state(self, session_id: str) -> ChatState:
        return ChatState(risk=Session(session_id=session_id))

    def load_state(self, session_id: str) -> ChatState:
        """Resume a saved session, or start a new one (history is not saved)."""
        try:
            data = self.store.load(session_id) if self.store else None
            if data is None:
                return self.new_state(session_id)
            session, extra = restore_session(session_id, data)
            return ChatState(risk=session, **extra)
        except (ValueError, KeyError, TypeError) as exc:  # damaged file: start clean, consent is asked again
            log.warning("saved session unreadable (%s); starting a new one", type(exc).__name__)
            return self.new_state(session_id)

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
        # Frustration with the app ("I don't like you") is judged by the rules alone: the risk model read it as risk.
        everyday = (_normalise(text) in self.everyday or is_short_reply(text) or aimed_at_app(text)
                    or filler_only(text) or FIGURATIVE.search(text) is not None
                    or fixed_answer_kind(text) is not None)
        decision = self.safety.assess(state.risk, text, use_classifier=not everyday,
                                      check_in_model_only=True)
        name = NAME.search(text)
        if name:
            state.name = name.group(1).capitalize()
        if state.self_harm_history and decision.session_state < RiskState.RS_2 and RELAPSE.search(text):
            decision = self.safety.escalate(state.risk, RiskState.RS_2, decision)
            self._audit("self_harm_relapse", state, before)
        decision, explore, withdrew = self._explore_step(state, text, decision, before)
        if withdrew:
            reply = self._crisis(state, self.content["explore_limit"], "crisis_rs2", decision.session_state,
                                 "quiet", self.content["rs2_resource_line"], True)
        elif explore:
            reply = self._explore(state, text, decision.session_state)
        else:
            reply = self._route(state, text, decision, before)
        if decision.session_state >= RiskState.RS_2 and decision.session_state > before:
            self._audit(
                "risk_escalation", state, before,
                matched_rule_ids=list(decision.matched_rule_ids),
                category=decision.category,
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
        if eff >= RiskState.RS_2:
            escalated = eff > before
            risky_now = decision.message_state >= RiskState.RS_2
            category = decision.category
            if eff >= RiskState.RS_3:
                if escalated:  # a threat to others gets its own calm wording, not the suicide wording
                    first = "harm_others_first" if category == "harm_others" else "rs3_first"
                    return self._crisis(state, self.content[first], "crisis_rs3", eff, "prominent")
                return self._crisis(state, self.companion.pick(state, "rs3_listen"), "support", eff,
                                    "quiet", self.content["rs3_resource_line"])
            unanswered = state.risk.safety_answer is None
            if escalated:
                state.last_emotion = "neutral"
                state.topic_stage = 0
                if category == "abuse":  # someone is hurting them: listen, check safety, abuse helplines
                    return self._crisis(state, self.content["abuse_first"], "crisis_rs2", eff, "quiet",
                                        self.content["abuse_resource_line"], False, topic="abuse")
                if category == "harm_others":  # they may hurt someone: calm wording, emergency first, no suicide question
                    return self._crisis(state, self.content["harm_others_first"], "crisis_rs2", eff, "prominent",
                                        links_for=RiskState.RS_3)
                return self._crisis(state, self.content["rs2_first"], "crisis_rs2", eff,
                                    "quiet", self.content["rs2_resource_line"], unanswered)
            if risky_now:  # risk words again: reviewed RS-2 wording, never a generic reflection
                # After an abuse or harm-to-others disclosure, "don't tell me to call police" is not a reason
                # to ask about ending their life; self-harm words from the rules still are.
                other_topic = state.crisis_topic in ("abuse", "harm_others") and not (
                    decision.matched_rule_ids and category == "self_harm")
                text_out = (other_topic and self._on_topic(state)) or self.companion.pick(state, "rs2_listen")
                if state.turn - state.resources_turn >= RESHOW_AFTER:
                    return self._crisis(state, text_out, "support", eff, "quiet",
                                        self.content["rs2_resource_line"], unanswered and not other_topic)
                return Reply(text_out, "support", None, eff)
            # Keep listening and asking what happened; no exercises at RS-2.
            turn = self.companion.respond(state, text, allow_offer=False)
            on_topic = self._on_topic(state)
            return Reply(on_topic, "support", None, eff) if on_topic else self._from_turn(turn, eff)

        if not decision.model_reply_allowed:  # risk check failed: no exercises
            return Reply(self.content["classifier_unavailable"], "scripted", None, eff)

        kind = fixed_answer_kind(text)
        if kind:  # reviewed wording; the numbers come with medicine and help-number questions
            state.topic_stage = 0
            text_out = self._recall(state) if kind == "recall" else self.companion.pick(state, kind)
            if kind in SENSITIVE:  # the model improvised harm here (purging "okay", "transition"): stay scripted
                state.careful_until = state.turn + CAREFUL_TURNS
                state.careful_topic = kind
            if kind == "self_harm_history":
                state.self_harm_history = True
            if kind == "just_listen":
                state.no_offers = True
            if kind in NUMBERS_WITH:
                return self._crisis(state, text_out, "listen", eff, "quiet", links_for=RiskState.RS_2)
            return Reply(text_out, "listen", None, eff)
        careful = state.turn <= state.careful_until
        turn = self.companion.respond(state, text, allow_offer=not state.no_offers and not careful)
        on_topic = self._on_topic(state)
        if on_topic and (turn.free or turn.kind == "listen") and not turn.exercise_id:
            return Reply(on_topic, "listen", None, eff)
        return self._from_turn(self._model_words(state, text, turn), eff)

    def _on_topic(self, state: ChatState) -> str | None:
        """Right after a sensitive topic, a listening line about it, in reviewed words.

        Topic matching misfired there ("his mom blames me" -> "family stuff", "I feel trapped" -> "tiredness").
        When the topic's own lines are used up, gentle general ones follow, so nothing repeats.
        """
        key = f"{state.careful_topic}_listen"
        if state.turn > state.careful_until or key not in self.content:
            return None
        if all(f"{key}:{i}" in state.recent for i in range(len(self.content[key]))):
            return self.companion.pick(state, "careful_generic")
        return self.companion.pick(state, key)

    def _labels(self, state: ChatState, your: str) -> list[str]:
        """Topics they've talked about, e.g. "their studies"; `your` replaces the wording's "your "."""
        return [re.sub(r"^your ", your, self.companion.content["factors"].get(n, {}).get("label", n.replace("_", " ")))
                for n in state.factors]

    def _recall(self, state: ChatState) -> str:
        """What MindBridge knows from this chat, said back plainly (name is kept in memory only)."""
        facts = [f"your name is {state.name}"] if state.name else []
        labels = self._labels(state, "")
        if labels:
            facts.append("you've talked about " + ", ".join(labels))
        if not facts:
            return self.content["recall_none"]
        return self.content["recall_known"].replace("{facts}", " and ".join(facts))

    def _model_words(self, state: ChatState, text: str, turn: Turn) -> Turn:
        """Let the local chat model word a plain listening reply; keep the scripted one if it fails a check."""
        if self.chat is None or not turn.free or turn.exercise_id or turn.quick_replies \
                or state.turn <= state.careful_until:
            return turn
        try:
            out = self.chat.reply(state.history + [{"role": "user", "content": text}], note=self._memory_note(state))
        except Exception as exc:  # generation failed: the scripted reply stands
            log.warning("chat model failed (%s)", type(exc).__name__)
            return turn
        faults = screen_reply(out)
        if faults:
            self._audit("chat_model_reply_blocked", state, state.risk.state, faults=faults)
            return turn
        return replace(turn, text=out, kind="model")

    def _memory_note(self, state: ChatState) -> str:
        """A few plain lines of what is known so far; a small model follows these better than a long chat log."""
        lines = [f"Their name is {state.name}."] if state.name else []
        known = [label + (f" ({d})" if d else "")
                 for label, d in zip(self._labels(state, "their "), state.factors.values())]
        if known:
            lines.append("They have talked about: " + ", ".join(known) + ".")
        if state.last_emotion not in ("neutral", "uncertain"):
            lines.append(f"They seem to be dealing with {state.last_emotion}.")
        titles = {e.id: e.title for e in self.exercises}
        for ex_id in state.suggested[-2:]:
            line = f"MindBridge suggested the {titles.get(ex_id, ex_id)} exercise"
            before = [m["rating"] for m in state.moods if m["exercise_id"] == ex_id and m["context"] == "before_exercise"]
            after = [m["rating"] for m in state.moods if m["exercise_id"] == ex_id and m["context"] == "after_exercise"]
            if before and after:
                line += f"; they tried it and their mood went from {before[-1]} to {after[-1]} out of 10"
            elif before:
                line += "; they opened it"
            if ex_id in state.rejected:
                line += "; they said it did not help"
            lines.append(line + ".")
        return "\n".join(f"- {l}" for l in lines)

    # ----- exploring before calling it a crisis -------------------------

    def _explore_step(self, state: ChatState, text: str, decision, before: RiskState):
        """Returns (decision, explore this turn, reached the limit by withdrawing).

        Only for model-only signals: anything the rules catch is handled at once.
        """
        if decision.session_state >= RiskState.RS_2:
            return decision, False, False
        if self.companion.is_follow_up(state, text) and WITHDRAWAL.search(clean_text(text)) is None:
            # "I tried it" after an exercise: a model-only signal here is a false alarm; answer about the exercise
            return decision, False, False
        if state.explore and state.turn - state.explore_turn > EXPLORE_FORGET_AFTER:
            state.explore = 0
        withdrawn = WITHDRAWAL.search(clean_text(text)) is not None
        context = state.explore > 0 or bool(state.factors) or before >= RiskState.RS_1 \
            or state.last_emotion not in ("neutral", "uncertain")
        non_answer = state.explore > 0 and (_normalise(text) in NON_ANSWER
                                            or filler_only(text) and not is_short_reply(text))  # "no" answers a question
        if decision.check_in and not (withdrawn or non_answer) and not HOPELESS.search(clean_text(text)):
            return decision, False, False  # ordinary distress: answered normally, not counted as a warning sign
        if not (decision.check_in or withdrawn or non_answer):
            return decision, False, False
        if non_answer and not (decision.check_in or withdrawn):
            # "idk" while low is normal: keep gently exploring, but it is not a warning sign of its own
            return decision, True, False
        state.explore += 1
        state.explore_turn = state.turn
        if withdrawn and context:  # pulled away while things were hard: the limit
            state.explore = 0
            reason = "withdrew while MindBridge was exploring what affects them"
        elif state.explore >= EXPLORE_LIMIT:
            state.explore = 0
            reason = "repeated model-only signals while exploring"
        else:
            return decision, True, False
        decision = self.safety.escalate(state.risk, RiskState.RS_2, decision)
        self._audit("explore_limit", state, before, reason=reason)
        return decision, False, withdrawn

    def _explore(self, state: ChatState, text: str, eff: RiskState) -> Reply:
        """Listen, and ask tentatively what is affecting them; never assume a crisis."""
        options = tuple(self.content["explore_options"])
        if WITHDRAWAL.search(clean_text(text)):
            return Reply(self.companion.pick(state, "explore_withdrawn"), "explore", None, eff,
                         quick_replies=options)
        on_topic = self._on_topic(state)
        if on_topic:
            return Reply(on_topic, "explore", None, eff, quick_replies=options)
        known, stage = set(state.factors), state.topic_stage
        turn = self.companion.respond(state, text, allow_offer=False)
        asked_what_happened = stage == 0 and state.topic_stage == 1
        # Something specific, or they are answering our question: follow the thread, as usual.
        if set(state.factors) - known or asked_what_happened or stage > 0:
            return Reply(turn.text, "explore", None, eff, quick_replies=turn.quick_replies)
        if state.factors:
            topic = self.content["factors"][next(reversed(state.factors))]["label"]
            question = self.companion.pick(state, "explore_known").format(topic=topic)
        else:
            question = self.companion.pick(state, "explore_open")
        return Reply(f"{self.companion.pick(state, 'explore_lead')} {question}", "explore", None, eff,
                     quick_replies=options)

    # ----- helpers -------------------------------------------------------

    def _crisis(self, state, text: str, kind: str, eff: RiskState, style: str,
                note: str = "", ask: bool = False, links_for: RiskState | None = None,
                topic: str = "crisis") -> Reply:
        links = crisis_links(self.resources, links_for or eff, self.region, self.resource_max_age_days,
                             topic=topic)
        state.resources_turn = state.turn
        if kind.startswith("crisis"):
            state.crisis_topic = "harm_others" if text == self.content.get("harm_others_first") else topic
            if state.crisis_topic in ("abuse", "harm_others"):
                state.careful_until, state.careful_topic = state.turn + CAREFUL_TURNS, state.crisis_topic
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
