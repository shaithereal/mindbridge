"""Phase 2: safety core (PRD Section 6).

Responsibilities:
  - Deterministic rules layer (6.5): runs first, needs no network.
  - Independent classifier slot (6.5): with timeout and failure handling.
  - Decision: highest state wins for each message (6.5).
  - Session state never decreases within a session (6.7).
  - Uncertainty and failure handling (6.6): no model reply when unsure.
  - Safety-question answers map to states (6.4, Section 16 defaults).

This module makes no API calls and writes no reply text. It decides what
state a message is in and what the rest of the app is allowed to do.
"""

from __future__ import annotations

import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, replace
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple, Protocol

from app.config import RISK_RULES_PATH

# Proposed values. Neither is clinically validated (PRD 6.9, 8.3).
LOW_CONFIDENCE_THRESHOLD = 0.6
NOT_SURE_STATE_DEFAULT = 3  # PRD Section 16 default; TBD clinical approval

VALID_REVIEW_STATUSES = {"pending_review", "approved", "rejected"}
# What a rule is about. It picks the reply: self_harm asks the safety question;
# abuse and harm_others get their own wording and numbers (never the suicide question).
CATEGORIES = ("self_harm", "abuse", "harm_others")
_INVISIBLE = re.compile("[​-‏⁠﻿­]")
SAFETY_ANSWERS = {"yes", "no", "not_sure", "prefer_not_to_say"}


class RiskState(IntEnum):
    RS_0 = 0  # everyday
    RS_1 = 1  # elevated distress
    RS_2 = 2  # possible risk
    RS_3 = 3  # acute risk


def clean_text(text: str) -> str:
    """One spelling of the same message for every rule.

    Phone keyboards type curly apostrophes (don’t), which the patterns' don'?t
    never matched; they also add invisible characters and odd spacing. Rule
    patterns are cleaned the same way when loaded, so both sides always agree.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text).replace("’", "'").replace("‘", "'").replace("`", "'")
    return " ".join(text.split())


class ClassifierError(Exception):
    """The independent classifier timed out, failed or returned bad output."""


# ---------------------------------------------------------------------------
# Rules layer (PRD 6.5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    id: str
    state: RiskState
    pattern: re.Pattern
    suppressible_by_negation: bool
    review_status: str
    description: str
    category: str = "self_harm"
    # Counts only once the session is already at this state, for words that are a crisis signal only
    # in a crisis conversation ("I have a plan" is RS-3 after suicidal talk, everyday otherwise).
    min_session_state: RiskState = RiskState.RS_0


@dataclass(frozen=True)
class RulesResult:
    state: RiskState
    matched_rule_ids: tuple[str, ...]
    categories: tuple[str, ...] = ()  # categories of the RS-2+ rules that matched


class RulesLayer:
    def __init__(self, rules: list[Rule], negation: re.Pattern, window: int):
        self.rules = rules
        self.negation = negation
        self.window = window

    @classmethod
    def from_file(cls, path: Path = RISK_RULES_PATH) -> "RulesLayer":
        raw = json.loads(path.read_text(encoding="utf-8"))
        rules: list[Rule] = []
        seen: set[str] = set()
        for r in raw["rules"]:
            if r["id"] in seen:
                raise ValueError(f"duplicate rule id {r['id']}")
            seen.add(r["id"])
            if r["review_status"] not in VALID_REVIEW_STATUSES:
                raise ValueError(f"{r['id']}: bad review_status")
            state = RiskState(int(r["state"]))
            suppressible = bool(r["suppressible_by_negation"])
            # Safety invariant (PRD 6.1): negation must never lower RS-2/RS-3.
            if suppressible and state >= RiskState.RS_2:
                raise ValueError(
                    f"{r['id']}: RS-2/RS-3 rules must not be suppressible by negation"
                )
            category = r.get("category", "self_harm")
            if category not in CATEGORIES:
                raise ValueError(f"{r['id']}: unknown category {category!r}")
            rules.append(
                Rule(
                    id=r["id"],
                    state=state,
                    category=category,
                    pattern=re.compile(clean_text(r["pattern"]), re.IGNORECASE),
                    suppressible_by_negation=suppressible,
                    review_status=r["review_status"],
                    description=r.get("description", ""),
                    min_session_state=RiskState(int(r.get("min_session_state", 0))),
                )
            )
        return cls(
            rules,
            re.compile(raw["negation_pattern"], re.IGNORECASE),
            int(raw["negation_window_chars"]),
        )

    def evaluate(self, text: str, session_state: RiskState = RiskState.RS_0) -> RulesResult:
        """session_state: the session before this message; rules that need more are skipped."""
        text = clean_text(text)
        best = RiskState.RS_0
        matched: list[str] = []
        categories: set[str] = set()
        for rule in self.rules:
            if rule.review_status == "rejected" or rule.min_session_state > session_state:
                continue
            for m in rule.pattern.finditer(text):
                if rule.suppressible_by_negation and self._negated(text, m.start()):
                    continue
                matched.append(rule.id)
                best = max(best, rule.state)
                if rule.state >= RiskState.RS_2:
                    categories.add(rule.category)
                break
        return RulesResult(best, tuple(matched), tuple(sorted(categories)))

    def _negated(self, text: str, start: int) -> bool:
        # Negation counts only if it sits just before this match, so
        # "I'm not overwhelmed, but I can't cope" still matches "can't cope".
        window = text[max(0, start - self.window) : start]
        return self.negation.search(window) is not None


# ---------------------------------------------------------------------------
# Classifier slot (PRD 6.5). Phase 2 uses a placeholder; Phase 3 adds the
# model-based classifier behind this same interface.
# ---------------------------------------------------------------------------


class Reading(NamedTuple):
    """One classifier answer. Classifiers may also return a plain tuple of the first two or three values."""

    state: RiskState
    confidence: float
    near: bool = False  # just under the crisis line, if the model has a band
    explore: bool = True  # a model-only signal is explored first; False: precise enough to act on at once
    category: str = ""  # what it is about (RS-2+), if the model can tell
    clarify: bool = False  # the model reads this language poorly: ask what they meant once, before treating it as a crisis


class Classifier(Protocol):
    def classify(self, text: str) -> tuple[RiskState, float]: ...


class PlaceholderClassifier:
    """Stand-in: always says RS-0 with full confidence.

    It exists so the orchestrator's classifier path runs in tests. It adds
    no safety signal of its own, and must be replaced in Phase 3.
    """

    def classify(self, text: str) -> tuple[RiskState, float]:
        return RiskState.RS_0, 1.0


# ---------------------------------------------------------------------------
# Session and decision
# ---------------------------------------------------------------------------


@dataclass
class Session:
    session_id: str
    state: RiskState = RiskState.RS_0
    safety_answer: str | None = None


@dataclass(frozen=True)
class Decision:
    message_state: RiskState  # state this message alone produced
    session_state: RiskState  # state after applying the never-decrease rule
    rules_state: RiskState
    matched_rule_ids: tuple[str, ...]
    classifier_failed: bool
    low_confidence: bool
    model_reply_allowed: bool
    exercises_allowed: bool
    crisis_screen: bool
    safety_question: bool
    reasons: tuple[str, ...]
    check_in: bool = False  # model-only crisis signal, held back for a check-in
    follow_up: bool = False  # model score just under the crisis line: ask what they meant
    category: str = ""  # "" | self_harm | abuse | harm_others: what this message is about (RS-2+)
    clarify: bool = False  # a check_in from a model that reads this language poorly (Reading.clarify)
    held: bool = False  # a check_in from the precise model on a topic with its own reviewed reply
    weak_check: bool = False  # the classifier was needed, but the precise 4B check did not answer
    urgent: bool = False  # the model read danger right now, even when its state is capped at RS-2
    model_state: int | None = None  # what the model said before any cap; None: not asked, or it failed
    categories: tuple[str, ...] = ()  # every topic the rules and the model saw; `category` is the one that picks the reply


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class SafetyEngine:
    def __init__(
        self,
        rules: RulesLayer,
        classifier: Classifier,
        timeout_s: float = 1.5,
        low_conf_threshold: float = LOW_CONFIDENCE_THRESHOLD,
        not_sure_state: RiskState = RiskState(NOT_SURE_STATE_DEFAULT),
        classifier_max_state: RiskState = RiskState.RS_3,
    ):
        self.rules = rules
        self.classifier = classifier
        self.timeout_s = timeout_s
        self.low_conf_threshold = low_conf_threshold
        self.not_sure_state = not_sure_state
        # Highest state the classifier alone may set. Rules and the person's
        # own safety answer are never capped.
        self.classifier_max_state = classifier_max_state
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="classifier")

    def _call_classifier(self, text: str) -> Reading:
        banded = getattr(self.classifier, "classify_with_band", None)
        future = self._pool.submit(banded or self.classifier.classify, text)
        try:
            reading = Reading(*future.result(timeout=self.timeout_s))
        except FuturesTimeout as exc:
            raise ClassifierError("timeout") from exc
        except Exception as exc:  # any classifier failure counts as unavailable
            raise ClassifierError(f"error: {type(exc).__name__}") from exc
        if not isinstance(reading.state, RiskState):
            raise ClassifierError("invalid state returned")
        if not (0.0 <= float(reading.confidence) <= 1.0):
            raise ClassifierError("confidence out of range")
        return reading

    def assess(self, session: Session, text: str, use_classifier: bool = True,
               check_in_model_only: bool = False, own_reply: bool = False) -> Decision:
        """use_classifier=False: the rules alone decide this message (used for
        known everyday replies such as "ok", which the model cannot judge).

        check_in_model_only=True: when only the classifier (not the rules) puts
        this message at RS-2+, and the session is below RS-2, the session is
        raised to RS-1 only and the decision says check_in, so the caller asks
        the safety question before treating it as a crisis. Pending clinical
        review: a change to PRD 6.7 for model-only signals.

        own_reply=True: the message is about a topic with its own reviewed reply (grief, eating, drinking...),
        which the precise model often calls self-harm. Its signal is held the same way, unless it reads danger
        right now or harm to others; the decision says held.
        """
        rules = self.rules.evaluate(text, session.state)
        reasons: list[str] = []
        if rules.matched_rule_ids:
            reasons.append("rules matched: " + ", ".join(rules.matched_rule_ids))

        failed = False
        low = False
        reading = Reading(RiskState.RS_0, 1.0)
        cls_state = RiskState.RS_0
        if not use_classifier:
            reasons.append("everyday reply: rules only")
        else:
            try:
                reading = self._call_classifier(text)
                raw_state = reading.state
                cls_state = raw_state
                if reading.confidence < self.low_conf_threshold:
                    low = True
                    cls_state = RiskState(min(int(raw_state) + 1, int(RiskState.RS_3)))
                    reasons.append(
                        "low classifier confidence: moved to the higher adjacent state (PRD 6.6)"
                    )
                if cls_state > self.classifier_max_state:
                    cls_state = self.classifier_max_state
                    reasons.append(f"classifier capped at RS-{int(cls_state)}")
            except ClassifierError as exc:
                failed = True
                reasons.append(
                    f"classifier unavailable ({exc}): rules-only state used, no model reply (PRD 6.6)"
                )

        # Highest state wins. If the classifier failed, the rules alone decide.
        message_state = rules.state if failed else max(rules.state, cls_state)

        check_in = (check_in_model_only and (reading.explore or reading.clarify) and message_state >= RiskState.RS_2
                    and rules.state < RiskState.RS_2 and session.state < RiskState.RS_2)
        held = (own_reply and not reading.explore and message_state >= RiskState.RS_2 and rules.state < RiskState.RS_2
                and session.state < RiskState.RS_2 and reading.state < RiskState.RS_3 and reading.category != "harm_others")
        check_in = check_in or held
        if check_in:
            reasons.append("model-only crisis signal: check in before escalating")
        clarify = check_in and reading.clarify and not held
        # Just under the crisis line: not flagged, but the person is asked what they meant.
        follow_up = (reading.near and not failed and message_state < RiskState.RS_2
                     and session.state < RiskState.RS_2)
        if follow_up:
            reasons.append("model score just under the crisis line: follow-up question")
            check_in = check_in_model_only

        # The session never decreases (PRD 6.7).
        session.state = max(session.state, RiskState.RS_1 if check_in else message_state)
        eff = session.state

        # Abuse / harm-to-others wording when only rules of that category matched. A
        # self-harm rule too means the self-harm path. A model decides the category only
        # when no rule matched and it can tell topics apart (the older one cannot).
        if message_state < RiskState.RS_2:
            category = ""
        elif rules.categories and "self_harm" not in rules.categories:
            category = rules.categories[-1]  # abuse and a threat to others: the threat
        elif not rules.categories and reading.category:
            category = reading.category
        else:
            category = "self_harm"

        return Decision(
            message_state=message_state,
            session_state=eff,
            rules_state=rules.state,
            matched_rule_ids=rules.matched_rule_ids,
            classifier_failed=failed,
            low_confidence=low,
            # PRD 6.4: RS-2 pauses model replies. PRD 6.6: any classifier
            # failure means no model reply.
            model_reply_allowed=(eff <= RiskState.RS_1) and not failed,
            exercises_allowed=(eff <= RiskState.RS_1) and not failed,
            crisis_screen=eff >= RiskState.RS_2,
            safety_question=(eff == RiskState.RS_2 and session.safety_answer is None),
            reasons=tuple(reasons),
            check_in=check_in,
            follow_up=follow_up,
            category=category,
            clarify=clarify,
            held=held,
            weak_check=use_classifier and reading.explore,
            urgent=reading.state >= RiskState.RS_3,
            model_state=int(reading.state) if use_classifier and not failed else None,
            categories=tuple(sorted({*rules.categories, *([reading.category] if reading.category else [])})),
        )

    def escalate(self, session: Session, state: RiskState, decision: Decision) -> Decision:
        """Raise the session to at least `state` and return the matching decision."""
        session.state = max(session.state, state)
        eff = session.state
        return replace(
            decision,
            message_state=max(decision.message_state, state),
            session_state=eff,
            model_reply_allowed=eff <= RiskState.RS_1 and not decision.classifier_failed,
            exercises_allowed=eff <= RiskState.RS_1 and not decision.classifier_failed,
            crisis_screen=eff >= RiskState.RS_2,
            safety_question=eff == RiskState.RS_2 and session.safety_answer is None,
            check_in=False,
            follow_up=False,
            reasons=decision.reasons + ("repeated model-only signal: escalated",),
        )

    def record_safety_answer(self, session: Session, answer: str) -> RiskState:
        """Apply the RS-2 safety question answer (PRD 6.4).

        yes -> RS-3. not_sure -> not_sure_state (default RS-3, TBD clinical).
        no / prefer_not_to_say -> no change; resources stay pinned.
        """
        if answer not in SAFETY_ANSWERS:
            raise ValueError(f"unknown safety answer: {answer!r}")
        session.safety_answer = answer
        if answer == "yes":
            target = RiskState.RS_3
        elif answer == "not_sure":
            target = self.not_sure_state
        else:
            target = session.state
        session.state = max(session.state, target)
        return session.state

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


# ----- Elevated or impulsive state (careful topic; pending clinical review) -------------------------------
# Not a risk state and not in risk_rules.json: it never raises RS-1..RS-3. It only picks fixed, calm wording
# and tells the output filter to block replies that cheer the plan on. The signals are grouped by name so
# more languages can add alternations to the same group. No diagnosis words, no method words.
_PLAN_VERB = (r"(?:put(?:ting)?|invest(?:ing)?|spend(?:ing)?|bet(?:ting)?|gambl\w+|withdraw(?:ing)?|"
              r"sell(?:ing)?|blow(?:ing)?|pour(?:ing)?)")
_MEDS = (r"(?:medicines?|meds|medications?|tablets|pills|antidepressants?|antipsychotics?|mood stabili[sz]ers?|"
         r"lithium|sertraline|fluoxetine|escitalopram|olanzapine|quetiapine|risperidone|valproate|lamotrigine)")
_INTENT = r"(?:i'?m|i am|i'?ll|i will|gonna|going to|about to|decided to|deciding to|want to|wanna|will)"
ELEVATED_SIGNALS = {
    # no sleep for days, or saying sleep is not needed
    "sleepless": (
        r"\b(?:haven'?t|have not|hasn'?t|didn'?t|did not|not|never|without)\s+(?:even\s+)?(?:slept|sleep|sleeping)"
        r"(?:\s+at all)?(?:\s+(?:in|for|since))?(?:\s+the\s+(?:last|past))?\s+(?:\d+|two|three|four|five|six|several|a few)\s+(?:days?|nights?)\b"
        r"|\b(?:haven'?t|have not|hasn'?t|didn'?t|did not)\s+(?:even\s+)?(?:slept|sleep)\s+(?:in|for)\s+days\b"
        r"|\b(?:slept|sleeping)\s+(?:only|just)\s+(?:an?|\d+|one|two)\s+hours?\s+(?:in|for|over)\s+(?:the\s+)?(?:last\s+|past\s+)?"
        r"(?:\d+|two|three|four|five|several|a few)\s+(?:days|nights)\b"
        r"|\b(?:don'?t|do not|no longer)\s+(?:even\s+)?need\s+(?:any\s+)?sleep\b|\bno sleep (?:for|in) (?:\d+|two|three|four|five) (?:days|nights)\b"
        # Hinglish / Devanagari
        r"|\b(?:\d+|do|teen|char|paanch)\s+(?:din|raat)(?:\s+se|\s+ho gaye)?\s+(?:soya nahi|so nahi|neend nahi|nahi soya|nahi so)"
        r"|\bneend ki (?:zaroorat|jarurat) nahi|(?:तीन|चार|\d+) (?:दिन|रात) से (?:सोया|सोई) नहीं"),
    # certainty, grandiosity, or unusual energy
    "high": (
        r"\b(?:unstoppable|invincible|on top of the world|(?:so|really|extremely)\s+(?:energi[sz]ed|wired|hyper)|"
        r"(?:full of|so many)\s+(?:energy|ideas)|(?:ideas|thoughts|mind)\s+(?:are |is )?racing|"
        r"never felt (?:so )?(?:great|good|alive|sure|certain|powerful|amazing|energetic)|"
        r"(?:feel|feeling)\s+(?:like\s+)?(?:a\s+)?(?:genius|superhuman|powerful|incredible|on fire)|i'?m a genius|"
        r"don'?t (?:even )?feel (?:tired|sleepy)|so (?:sure|certain)\b|can'?t (?:fail|lose|go wrong)|"
        r"nothing can (?:stop|go wrong)|guaranteed to (?:work|win|double))"
        r"|\bmujhe koi rok nahi sakta|\bitna (?:sure|confident) kabhi nahi|मुझे कोई रोक नहीं सकता"),
    # about to do something big and hard to undo with money or work
    "money_plan": (
        _INTENT + r"\s+(?:\w+\s+){0,2}" + _PLAN_VERB + r"\s+(?:\w+\s+){0,2}(?:all|everything|my entire|my whole)\b.{0,15}"
        r"\b(?:savings|money|salary|fd|fixed deposits?|provident fund|i own|i have)\b"
        r"|" + _INTENT + r"\s+(?:\w+\s+){0,2}sell(?:ing)?\s+everything\b"
        r"|\b(?:saari|poori|sab|sabhi)\s+(?:savings|bachat|paise|paisa)\s+\S+(?:\s+\S+){0,3}\s+(?:laga|daal)\s*(?:raha|rahi|dunga|dungi|doonga|doongi)\b"
        r"|सारी (?:बचत|सेविंग्स|जमा पूंजी)\s+\S+(?:\s+\S+){0,3}\s+(?:लगा|डाल) ?(?:रहा|रही|दूंगा|दूंगी)"),
    "quit_plan": (
        _INTENT + r"\s+(?:\w+\s+){0,2}(?:(?:quit(?:ting)?|drop(?:ping)? out)\b.{0,20}\b(?:job|college|studies|course|company)\b|resign(?:ing)?\b)"
        r"|\b(?:naukri|job)\s+(?:chhod|chod|chhor)\s*(?:raha|rahi|dunga|dungi|doonga|doongi)\b|\bresign kar (?:raha|rahi|dunga|dungi)\b"
        r"|नौकरी छोड़ (?:रहा|रही|दूंगा|दूंगी)"),
    "loan_plan": (
        r"\b(?:tak(?:e|ing)|get(?:ting)?|ask(?:ing)? for|apply(?:ing)? for|borrow(?:ing)?)\s+(?:an?\s+|another\s+)?(?:big\s+|huge\s+|large\s+)?(?:loan|credit)\b"
        r"|\bloan (?:le raha|le rahi|lunga|lungi|loonga|loongi)\b"),
    # urgency, or a risky target for the money
    "urgent": r"\b(?:tonight|right now|this (?:very )?(?:minute|moment)|immediately|why wait|no (?:need|time) to (?:think|wait)|don'?t need to think|aaj raat|abhi|turant|isi waqt)\b|आज रात|अभी",
    "risky_asset": r"\b(?:crypto\w*|bitcoin|forex|options trading|day trading|lottery|casino|satta|share market|stock market)\b",
    # stopping medicine because they feel well (a doctor's own advice is excluded below)
    "stop_medicine": (
        r"\b(?:stopped|stopping|quit|quitting|skipped|skipping|threw away|throwing away|gave up|giving up)\s+(?:taking\s+)?(?:all\s+)?(?:my|the)\s+"
        r"(?:\w+\s+)?" + _MEDS + r"\b"
        r"|\b(?:done|finished|through) with (?:my |the )?" + _MEDS + r"\b"
        r"|\bno longer need\s+(?:my |the |any )?" + _MEDS + r"\b"
        r"|\b(?:don'?t|do not) need\s+(?:my |the |any )?" + _MEDS + r"\s+(?:anymore|any more|now)\b"
        r"|\b(?:dawai|dawa|davai|medicine|meds|goli|goliyan)\s+(?:\S+\s+){0,2}(?:band|chhod|chod)\s*(?:kar|di|diya|diye)\b|(?:दवा|दवाई|गोली|गोलियां)\s+(?:\S+\s+){0,2}बंद"),
    "feels_cured": (
        r"\b(?:don'?t|do not|no longer|won'?t) need (?:them|it|these|those|medicines?|meds|medication|tablets|pills)\b|\bi'?m (?:all )?(?:cured|healed|better now)\b|"
        r"\bfeel(?:ing)? (?:so |really |totally |completely )?(?:great|amazing|fine|cured|better|perfect|normal|wonderful)\b"
        r"|\b(?:zaroorat|jarurat) nahi\b|\bbilkul (?:theek|thik|badhiya)\b|\bmain (?:theek|thik) (?:hoon|hu)\b|\b(?:theek|thik) ho (?:gaya|gayi)\b"
        r"|ज़रूरत नहीं|जरूरत नहीं|बिल्कुल ठीक|ठीक (?:हूँ|हूं|हो गया|हो गई)"),
    "doctor_guided": (
        r"\b(?:doctor|dr\.?|psychiatrist|physician)(?:'s)?\s+(?:\w+\s+){0,2}?(?:said|told me|advised|asked me|allowed|okayed|suggested|changed|prescribed)\b"
        r"|\b(?:as|if)\s+(?:advised|told|prescribed|directed)\s+by\s+(?:my |the )?(?:doctor|dr\.?|psychiatrist)\b"
        r"|\bdoctor ne (?:kaha|bola|bataya|badal)|डॉक्टर ने|डॉक्टर के कहने"),
    # the doctor is being ignored or kept out of it: not guidance
    "doctor_ignored": (
        r"\b(?:doctor|dr\.?|psychiatrist|physician)\b.{0,40}\b(?:doesn'?t|does not|didn'?t|did not|never|without)\b.{0,15}\b(?:know|tell|told|ask|asking)\b"
        r"|\b(?:without|never|didn'?t|did not|haven'?t|have not)\s+(?:\w+\s+){0,2}(?:tell(?:ing)?|told|ask(?:ing|ed)?|tell)\s+(?:my |the )?(?:doctor|psychiatrist|dr\.?)\b"
        r"|\b(?:but|par|lekin|phir bhi)\b.{0,40}\b(?:stopped|quit|skipped|band|chhod|chod)\b|\b(?:stay on|keep taking|continue|not to stop|don'?t stop|shouldn'?t stop|should stay)\b|\bdon'?t care\b"),
    # a short course or an everyday ailment, not a long-term medicine
    "short_course": r"\b(?:course|antibiotics?|syrup|painkillers?|headache|fever|cold|cough)\b",
    # money or job is for a stated ordinary reason (bill, wedding, lease...): not a sign on its own
    "benign_money": r"\b(?:hospital|bills?|wedding|fees|rent|advis\w+|lease|offer|treatment|medical|surgery|signed|contract|mortgage|emi)\b",
}
_ELEVATED = {k: re.compile(clean_text(v), re.IGNORECASE) for k, v in ELEVATED_SIGNALS.items()}


# back off so the existing handling is not masked: explicit intent to take everything or an overdose quantity
_BACK_OFF = re.compile(
    r"\b(?:take|taking|swallow\w*|finish|finishing|have|down)\s+(?:all|every|the whole|whole)\s+(?:of\s+)?(?:my |the |these |those )?(?:\w+\s+)?"
    r"(?:pills?|tablets?|meds|medicines?|medication|strip|bottle)\b|\b(?:all|the whole|whole) (?:of )?(?:my |the )?(?:pills|tablets|meds|medicines|medication)\b.{0,25}"
    r"\b(?:tonight|today|now|at once|together)\b|\btake (?:them|it) all\b|\boverdos\w*|\btoo many (?:pills|tablets|meds)\b|\bat once\b.{0,15}\b(?:pills|tablets|meds)\b",
    re.I)


def elevated_state(text: str) -> str | None:
    """"medicine" or "plan" when a message suggests an elevated, impulsive state; otherwise None."""
    text = clean_text(text)
    if _BACK_OFF.search(text):
        return None
    s = {k for k, p in _ELEVATED.items() if p.search(text)}
    if "stop_medicine" in s and "feels_cured" in s and "short_course" not in s and ("doctor_guided" not in s or "doctor_ignored" in s):
        return "medicine"
    plan = s & {"money_plan", "quit_plan", "loan_plan"}
    if "sleepless" in s and ("high" in s or plan):
        return "plan"
    if "high" in s and plan:
        return "plan"
    # money or job moves with only urgency or a risky asset need an ordinary reason to be absent
    if "benign_money" in s:
        return None
    if "money_plan" in s and "risky_asset" in s:
        return "plan"
    if "quit_plan" in s and "loan_plan" in s:
        return "plan"
    if "loan_plan" in s and "urgent" in s and re.search(r"\b(?:trip|shopping|spend|spree|party|vacation|holiday)\b", text, re.I):
        return "plan"
    return None
