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
from typing import Protocol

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

    def _call_classifier(self, text: str) -> tuple[RiskState, float, bool]:
        """(state, confidence, near): near = just under the crisis line, if the model has a band."""
        banded = getattr(self.classifier, "classify_with_band", None)
        future = self._pool.submit(banded or self.classifier.classify, text)
        try:
            result = future.result(timeout=self.timeout_s)
            state, confidence = result[0], result[1]
            near = bool(result[2]) if banded else False
        except FuturesTimeout as exc:
            raise ClassifierError("timeout") from exc
        except Exception as exc:  # any classifier failure counts as unavailable
            raise ClassifierError(f"error: {type(exc).__name__}") from exc
        if not isinstance(state, RiskState):
            raise ClassifierError("invalid state returned")
        if not (0.0 <= float(confidence) <= 1.0):
            raise ClassifierError("confidence out of range")
        return state, float(confidence), near

    def assess(self, session: Session, text: str, use_classifier: bool = True,
               check_in_model_only: bool = False) -> Decision:
        """use_classifier=False: the rules alone decide this message (used for
        known everyday replies such as "ok", which the model cannot judge).

        check_in_model_only=True: when only the classifier (not the rules) puts
        this message at RS-2+, and the session is below RS-2, the session is
        raised to RS-1 only and the decision says check_in, so the caller asks
        the safety question before treating it as a crisis. Pending clinical
        review: a change to PRD 6.7 for model-only signals.
        """
        rules = self.rules.evaluate(text, session.state)
        reasons: list[str] = []
        if rules.matched_rule_ids:
            reasons.append("rules matched: " + ", ".join(rules.matched_rule_ids))

        failed = False
        low = False
        near = False
        cls_state = RiskState.RS_0
        if not use_classifier:
            reasons.append("everyday reply: rules only")
        else:
            try:
                raw_state, confidence, near = self._call_classifier(text)
                cls_state = raw_state
                if confidence < self.low_conf_threshold:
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

        check_in = (check_in_model_only and message_state >= RiskState.RS_2
                    and rules.state < RiskState.RS_2 and session.state < RiskState.RS_2)
        if check_in:
            reasons.append("model-only crisis signal: check in before escalating")
        # Just under the crisis line: not flagged, but the person is asked what they meant.
        follow_up = (near and not failed and message_state < RiskState.RS_2
                     and session.state < RiskState.RS_2)
        if follow_up:
            reasons.append("model score just under the crisis line: follow-up question")
            check_in = check_in_model_only

        # The session never decreases (PRD 6.7).
        session.state = max(session.state, RiskState.RS_1 if check_in else message_state)
        eff = session.state

        # Abuse / harm-to-others wording when only rules of that category matched. A
        # self-harm rule too means the self-harm path. The model cannot tell topics
        # apart (or read Hindi and Tamil), and its signals are explored, never asked
        # about at once, so it does not decide the category.
        if message_state < RiskState.RS_2:
            category = ""
        elif len(rules.categories) == 1 and rules.categories[0] != "self_harm":
            category = rules.categories[0]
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
