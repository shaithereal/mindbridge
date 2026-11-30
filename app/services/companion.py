"""The local conversation partner (no AI model; all wording from companion_content.json).

Flow for everyday conversation (RS-0 / RS-1):
  1. Get to know you: a few skippable questions about sleep, daily routine,
     movement and support. Answers become a small profile used to personalise
     suggestions. If the person shares real distress mid-way, the questions
     stop and MindBridge listens instead.
  2. Listen: when something bad comes up, ask what happened before anything
     else; then reflect the feeling and ask a deeper question.
  3. Offer: only after listening, gently offer one exercise (chosen by the
     learning bandit) and say why it may help. Never an instruction.

Crisis wording (RS-2 / RS-3) is chosen by the conversation engine, which uses
pick() from here so variants rotate the same way.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from app.schemas.exercise import Exercise
from app.services.emotion import classify_emotion
from app.services.exercises import is_rejection
from app.services.learning import ExerciseBandit

EMOTION_CONFIDENCE_THRESHOLD = 0.6
RECENT_LIMIT = 12
DETAILED_WORDS = 12  # a message this long already says what happened

NEGATIVE_EVENT = re.compile(
    # Not "badly": it is an answer chip to the sleep question and must not stop the questions.
    r"\b(bad|awful\w*|terribl\w*|horribl\w*|worst|rough|hard day|something happened|"
    r"fight|fought|argument|argued|shouted|yelled|broke up|breakup|dumped|cheated|"
    r"failed|fail|rejected|fired|lost|bullied|insulted|humiliated|ignored|left me|"
    r"accident|sick|hospital|died|passed away|scolded|punished)\b",
    re.I,
)
ACCEPT = re.compile(r"^\s*(yes|yeah|yep|yup|ok(ay)?|sure|fine|alright|let'?s (try|do) it|i'?ll try( it)?|go on|why not)\W*\s*$", re.I)
DECLINE = re.compile(r"^\s*(no|nope|not now|maybe later|later|no thanks|not really|i'?d rather not)\W*\s*$", re.I)
# Struggles without a feeling word ("I can't sleep at all", "nobody cares").
STRUGGLE = re.compile(
    r"\b(can'?t sleep|cannot sleep|not sleeping|no sleep|insomnia|so tired|alone|useless|worthless|"
    r"no ?one cares|nobody cares|no friends|stuck|hurts?|pain|crying|cried|can'?t focus|can'?t concentrate)\b",
    re.I,
)
SKIP = re.compile(r"^\s*(skip|pass|rather not( say)?|prefer not( to say)?|no comment)\W*\s*$", re.I)
HOURS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", re.I)

# Checked in order; the first match wins ("not great" before "great").
ANSWERS = {
    "sleep": [
        ("poor", r"\b(not great|not (well|good|much)|bad(ly)?|poor(ly)?|terribl\w*|awful|"
                 r"can'?t sleep|insomnia|barely|hardly|no sleep|restless)\b"),
        ("good", r"\b(well|good|fine|okay|ok|great|alright|decent)\b"),
    ],
    "day": [
        ("study", r"\b(study\w*|student|college|school|universit\w*|exams?|class(es)?)\b"),
        ("work", r"\b(work\w*|job|office|shifts?|business)\b"),
        ("home", r"\b(home|house|homemaker|caring|looking after)\b"),
    ],
    "activity": [
        ("low", r"\b(rarely|never|not (much|really|often)|hardly|seldom)\b"),
        ("some", r"\b(sometimes|occasionally|a bit|few times)\b"),
        ("good", r"\b(most days|daily|every ?day|often|usually|a lot|regularly)\b"),
    ],
    "support": [
        ("no", r"\b(not really|no ?one|nobody|nope|no|alone|don'?t have)\b"),
        ("some", r"\b(sometimes|kind of|maybe)\b"),
        ("yes", r"\b(yes|yeah|yep|my (mom|mum|mother|dad|father|friends?|partner|sister|brother|wife|husband))\b"),
    ],
}
ACK_KEYS = {
    ("sleep", "poor"): "sleep_poor", ("sleep", "good"): "sleep_good",
    ("day", "study"): "day_study", ("day", "work"): "day_work", ("day", "home"): "day_home",
    ("activity", "low"): "activity_low", ("activity", "good"): "activity_good",
    ("support", "no"): "support_no", ("support", "yes"): "support_yes",
}


@dataclass(frozen=True)
class Turn:
    text: str
    kind: str  # onboarding | listen | clarify | offer | exercise_exhausted
    exercise_id: str | None = None
    quick_replies: tuple[str, ...] = ()


def is_short_reply(text: str) -> bool:
    """Yes/no/skip-style replies to MindBridge's own questions and suggestions."""
    return any(p.match(text) for p in (ACCEPT, DECLINE, SKIP))


def parse_answer(key: str, text: str) -> str | None:
    if key == "sleep":
        hours = HOURS.search(text)
        if hours:
            return "poor" if float(hours.group(1)) < 6 else "good"
    for value, pattern in ANSWERS.get(key, []):
        if re.search(pattern, text, re.I):
            return value
    return "other" if key == "day" and text.strip() else None


class Companion:
    def __init__(self, content: dict, exercises: list[Exercise], bandit: ExerciseBandit,
                 rng: random.Random | None = None):
        self.content = content
        self.questions = content["onboarding"]
        self.exercises = {e.id: e for e in exercises}
        self.bandit = bandit
        self.rng = rng or random.Random()

    # ----- helpers --------------------------------------------------------

    def pick(self, state, name: str) -> str:
        """Next unused variant of a list in the content, so replies don't repeat."""
        options = self.content[name]
        for i, text in enumerate(options):
            tag = f"{name}:{i}"
            if tag not in state.recent:
                break
        else:
            i = self.rng.randrange(len(options))
            text, tag = options[i], f"{name}:{i}"
        state.recent = (state.recent + [tag])[-RECENT_LIMIT:]
        return text

    def _reflect(self, state, emotion: str, stressor: str | None) -> str:
        options = self.content["reflections"].get(emotion) or self.content["reflections"]["neutral"]
        name = f"reflections.{emotion}"
        i = sum(1 for t in state.recent if t.startswith(name)) % len(options)
        state.recent = (state.recent + [f"{name}:{i}"])[-RECENT_LIMIT:]
        return options[i].replace("{about}", self.content["about"].get(stressor or "", ""))

    def _offer_text(self, state, ex: Exercise, emotion: str) -> str:
        note = ""
        for key, text in self.content["personal_notes"].items():
            tag, _, category = key.partition("|")  # e.g. "sleep_poor|breathing"
            if category == ex.category and _profile_tag(state.profile, tag):
                note = text
                break
        return (self.content["offer"]
                .replace("{title}", ex.title)
                .replace("{minutes}", str(ex.duration_minutes))
                .replace("{benefit}", self.content["benefits"].get(ex.category, ""))
                .replace("{note}", note))

    def _offer(self, state, lead: str) -> Turn:
        emotion = state.last_emotion if state.last_emotion not in ("uncertain",) else "neutral"
        ex = self.bandit.choose(emotion, state.profile, state.rejected, self.rng)
        if ex is None:
            return Turn(self.content["no_more_exercises"], "exercise_exhausted")
        state.last_exercise_id = ex.id
        state.offer_emotion = emotion
        state.awaiting_offer = True
        state.last_emotion = "neutral"  # topic closed; don't carry this feeling into the next one
        return Turn(f"{lead} {self._offer_text(state, ex, emotion)}".strip(), "offer", ex.id)

    # ----- conversation ---------------------------------------------------

    def opening(self, state) -> Turn:
        if state.onboarding_step == 0:
            q = self.questions[0]
            return Turn(f"{self.content['greeting']} {q['question']}", "onboarding",
                        quick_replies=tuple(q["chips"]))
        return Turn(self.pick(state, "open_prompts"), "listen")

    def respond(self, state, text: str, allow_offer: bool = True) -> Turn:
        """allow_offer=False (RS-2): keep listening, never offer an exercise."""
        step = state.onboarding_step
        emotion = classify_emotion(text)
        event = NEGATIVE_EVENT.search(text) is not None
        distressed = (emotion.emotion not in ("neutral", "uncertain") or event
                      or STRUGGLE.search(text) is not None)

        if step is not None and step < len(self.questions):
            if distressed and (emotion.intensity != "low" or event):
                state.onboarding_step = None  # stop asking; listen instead
            else:
                return self._onboarding(state, step, text)

        if allow_offer and is_rejection(text) and state.last_exercise_id:
            return self._rejection(state)
        if state.awaiting_offer:  # the reply right after a suggestion
            state.awaiting_offer = False
            if ACCEPT.match(text):
                return Turn(self.content["offer_accept"], "listen")
            if DECLINE.match(text):  # "not now" is not "it didn't help": no penalty
                return Turn(self.content["offer_decline"], "listen")

        if emotion.emotion not in ("neutral", "uncertain"):
            state.last_emotion = emotion.emotion
        feeling = state.last_emotion  # this message's feeling, else the topic's so far

        stage = state.topic_stage
        if stage == 0 and not distressed:
            if emotion.confidence < EMOTION_CONFIDENCE_THRESHOLD:
                return Turn(self.pick(state, "clarify"), "clarify")
            return Turn(self.pick(state, "open_prompts"), "listen")
        if stage == 0 and event and len(text.split()) < DETAILED_WORDS:
            state.topic_stage = 1
            return Turn(self.pick(state, "ask_what_happened"), "listen")
        if stage < 2:  # any answer to "what happened?" counts as the explanation
            state.topic_stage = 2
            reflection = self._reflect(state, feeling, emotion.stressor)
            return Turn(f"{reflection} {self.pick(state, 'ask_deeper')}", "listen")
        if not allow_offer:
            state.topic_stage = 1  # keep reflecting and asking
            return Turn(f"{self._reflect(state, feeling, emotion.stressor)} {self.pick(state, 'ask_deeper')}",
                        "listen")
        state.topic_stage = 0
        lead = self._reflect(state, feeling, emotion.stressor) if distressed else self.pick(state, "offer_leads")
        return self._offer(state, lead)

    def _onboarding(self, state, step: int, text: str) -> Turn:
        q = self.questions[step]
        skipped = SKIP.match(text) is not None
        value = None if skipped else parse_answer(q["key"], text)
        if value:
            state.profile[q["key"]] = value
        ack = "" if skipped else self.content["onboarding_acks"].get(
            ACK_KEYS.get((q["key"], value), ""), self.content["onboarding_acks"]["neutral"])
        nxt = step + 1
        if nxt < len(self.questions):
            state.onboarding_step = nxt
            following = self.questions[nxt]
            return Turn(f"{ack} {following['question']}".strip(), "onboarding",
                        quick_replies=tuple(following["chips"]))
        state.onboarding_step = None
        done = self.content["onboarding_done"] if state.profile else self.content["onboarding_skip_all"]
        return Turn(f"{ack} {done}".strip(), "onboarding")

    def _rejection(self, state) -> Turn:
        emotion = state.offer_emotion or state.last_emotion or "neutral"
        self.bandit.record(emotion, state.last_exercise_id, helped=False)
        state.rejected.add(state.last_exercise_id)
        turn = self._offer(state, self.content["rejection_ack"])
        if turn.kind == "exercise_exhausted":
            state.last_exercise_id = None
        return turn


def _profile_tag(profile: dict, tag: str) -> bool:
    """personal_notes keys look like 'sleep_poor'; match them against the profile."""
    key, _, value = tag.partition("_")
    return profile.get(key) == value
