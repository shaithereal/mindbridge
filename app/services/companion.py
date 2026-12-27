"""The local conversation partner (no AI model; all wording from companion_content.json).

It talks like a friendly chatbot and lets the person lead:
  - Small talk gets a natural reply ("hi", "how are you", "thanks", "bye").
  - It picks out what is affecting the person (late nights, studies, work,
    meals, no time for themselves, low mood, tiredness, loneliness, family,
    money, phone use) and asks about *that*, then links it to things that
    often go with it: late nights -> "what did you eat today?".
  - Something bad -> "What happened?" first.
  - After listening for a while it asks permission ("Would you like a couple
    of small ideas?") and only then suggests things tied to what was said,
    unless the person asks for tips themselves.
  - Replies end with a question related to what the person said.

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
RECENT_LIMIT = 16
DETAILED_WORDS = 12  # a message this long already says what happened
ASK_PERMISSION_AFTER = 3  # listening replies on a topic before offering ideas

NEGATIVE_EVENT = re.compile(
    # Not "badly" alone: "I slept badly" is a factor, not an event.
    r"\b(bad|awful\w*|terribl\w*|horribl\w*|worst|rough|hard day|something happened|"
    r"fight|fought|argument|argued|shouted|yelled|broke up|breakup|dumped|cheated|"
    r"failed|fail|rejected|fired|lost|bullied|insulted|humiliated|ignored|left me|"
    r"accident|sick|hospital|died|passed away|scolded|punished)\b",
    re.I,
)
ACCEPT = re.compile(r"^\s*(yes|yeah|yep|yup|ok(ay)?|sure|fine|alright|please|yes please|go ahead|"
                    r"let'?s (try|do) it|i'?ll try( it)?|go on|why not)"
                    r"(,? (maybe|i guess|sure|please|ok(ay)?|why not|that would help))?\W*\s*$", re.I)
DECLINE = re.compile(r"^\s*(no|nope|not now|maybe later|later|no thanks|not really|i'?d rather not)\W*\s*$", re.I)
HELP_REQUEST = re.compile(r"\b(what (should|can|do) i do|any (tips|ideas|advice)|(can|could) you (suggest|help)|"
                          r"suggest (me )?something|how (do|can) i (stop|fix|deal|cope|handle|manage))\b", re.I)
STRUGGLE = re.compile(
    r"\b(can'?t sleep|cannot sleep|not sleeping|no sleep|insomnia|so tired|alone|useless|worthless|"
    r"no ?one cares|nobody cares|no friends|stuck|hurts?|pain|crying|cried|can'?t focus|can'?t concentrate)\b",
    re.I,
)

# Talking about an exercise MindBridge suggested earlier ("I tried the breathing", "what was that exercise?").
# "exercise" alone is not enough: "I exercise every morning" is about the gym.
EXERCISE_REF = re.compile(
    r"\b((the|that|this|your|ur) (exercise|breathing|grounding|thing|one|technique|activity)|breath\w*|grounding|"
    r"5[- ]?4[- ]?3|colou?r anchor\w*|reframing|"
    r"(you|u) (gave|suggested|told|showed|mentioned|said)|"
    r"i (tried|did|finished|completed|followed|gave) (it|that|this|the|your|ur)|i tried)\b", re.I)
RECALL = re.compile(
    r"\b((what|which) (was|were|is) (the|that|those|this) (exercise|thing|one|technique|activity)s?|"
    r"(remind|tell) me (what|which|the|again)|what did you (suggest|tell|give|say|recommend)|"
    r"forgot (the|what|which)|what was it (called|again))", re.I)
# Checked before HELPED: "not better" contains "better".
NOT_HELPED = re.compile(
    r"\b(still (feel(ing)? |am |so |really |pretty )*(anxious|stressed|bad|low|sad|tense|worried|the same|awful|"
    r"panicky|nervous|upset|restless|scared|overwhelmed|not (ok|okay|fine|good|great))|"
    r"not (really |much |any )?(better|helping|working|any better)|didn'?t (really )?(help|work|do (anything|much))|"
    r"doesn'?t (help|work)|(no|not any) (different|better)|made (it|me|things) worse|feel(ing)? worse|"
    r"isn'?t working|not for me|not really (fine|ok|okay|good))\b", re.I)
HELPED = re.compile(
    r"\b(better|calmer|relaxed|lighter|helped|helps|helpful|worked|works|good|great|nice|easier|settled|"
    r"(ok|okay|fine) now|less (anxious|stressed|tense|worried))\b", re.I)
# Words that name each exercise, so "the breathing one" finds the right suggestion.
EXERCISE_WORDS = {
    "breathing": ("breath",),
    "grounding_5_4_3_2_1": ("5-4-3", "54321", "5 4 3", "grounding"),
    "colour_anchoring": ("colour", "color"),
    "sensory_grounding": ("sensory", "senses", "grounding"),
    "thought_reframing": ("reframing", "reframe", "thought"),
}
SUGGESTED_LIMIT = 5

# Frustration aimed at MindBridge itself ("I don't like you", "stupid bot"). Not a risk signal on its own:
# it once counted toward the explore limit and ended in "are you thinking about ending your life?".
AT_APP = re.compile(
    r"\b(i (don'?t|do not) (like|trust) (you|this app|this bot)|i hate (you|this app|this bot|talking to you)|"
    r"(you('re| are)|this (app|bot) is|ur) (so |really |such )?(a )?(useless|stupid|dumb|annoying|boring|pointless|"
    r"no help|not helping|not helpful|irritating|(stupid|useless|dumb) (bot|app|thing))|"
    r"(stupid|useless|dumb) (bot|app)|you (don'?t|do not|never) (understand|get it|listen|help)|"
    r"stop asking (me )?(so many )?questions|shut up|(that'?s|this is|it'?s|you'?re) not (helpful|helping)|"
    r"you('re| are)? (just )?(repeating|saying the same))\b", re.I)
# ...unless the same message also sounds like real distress ("you're useless, nobody cares about me anyway").
DISTRESS_TOO = re.compile(
    r"\b(nobody|no ?one|alone|lonely|anymore|no point|give up|hopeless|worthless|myself|my life|die|dead|end it|"
    r"can'?t (take|do) (it|this)|tired of (everything|life|living))\b", re.I)


def aimed_at_app(text: str) -> bool:
    return AT_APP.search(text) is not None and DISTRESS_TOO.search(text) is None


SMALL_TALK = [  # checked in order, short messages only
    ("bye", r"^(ok(ay)? )?(bye|good ?bye|good ?night|see (you|ya)|talk (to you )?later|gtg|got to go)\b"),
    ("thanks", r"\b(thanks?|thank you|thx|nandri|dhanyavaad|shukriya)\b"),
    ("no_thanks", r"^(no|nope|nah|not really|no thanks|not now)\W*$"),
    ("not_great", r"^(honestly )?(not (great|good|so good|too good|that good|(that )?well)|meh|so[- ]so|"
                  r"could be better|been better|eh|kinda (bad|meh))\b"),
    ("how_are_you", r"\b(how are you|how r u|how'?s it going|how are things|how do you do|what'?s up|wassup|sup)\b"),
    ("who_are_you", r"\b(who are you|what are you|are you (a )?(bot|human|real|person))\b|"
                    r"^\W*(nee(nga)? yaa?ru|yaa?ru nee(nga)?)( da| pa)?\W*$"),
    ("what_can_you_do", r"\b(what can you do|how does this work|what do you do|help me)\b"),
    ("bored", r"\b(bored|boring)\b"),
    ("greeting", r"^(hi+|hey+|hello+|hii+|heya|namaste|vanakkam|good (morning|afternoon|evening)|yo)\b"),
    ("doing_well", r"^(i'?m |i am )?(good|fine|great|okay|ok|alright|not bad|doing (well|good|great)|pretty good)\b"),
]
SMALL_TALK_MAX_WORDS = 8

TIME = re.compile(r"\b(\d{1,2})(?::\d{2})?\s*(a\.?m\.?)\b|\b(?:till|until|at|around|by)\s+(\d{1,2})\b", re.I)
LATE_WORDS = re.compile(r"\b(late at night|stay(ing)? up|up late|all ?night|all-nighter|sleep(ing)? late|"
                        r"go(ing)? to bed late|can'?t sleep|cannot sleep|not sleeping|insomnia|no sleep|midnight)\b", re.I)
SLEEP_WORDS = re.compile(r"\b(sleep|slept|sleeping|bed|up|awake)\b", re.I)

FACTOR_PATTERNS = {
    "studies": r"\b(stud(y|ies|ying)|exams?|assignments?|college|school|semester|tuition|coaching|neet|jee|"
               r"marks|syllabus|homework|revision)\b",
    "work": r"\b(work(ing)?|job|boss|office|shifts?|deadlines?|manager|overtime)\b",
    "food": r"\b(eat|ate|eating|meals?|food|hungry|breakfast|lunch|dinner|appetite|maggi|noodles|snacks?)\b"
            r"|\b(living|surviving|existing) on\b",
    "no_me_time": r"\b(no time|don'?t (have|get) (any )?time|never (have|get) (any )?time|time for myself|"
                  r"time to myself|feel myself|for myself)\b",
    "low_mood": r"\b(depress\w*|sad|low|empty|hopeless|miserable|unhappy|crying)\b",
    "tired": r"\b(tired|exhausted|drained|burn(t|ed) out|headaches?|fatigue|sleepy)\b",
    "lonely": r"\b(lonely|alone|no friends|isolated|nobody to talk)\b",
    "family": r"\b(parents?|family|mom|mum|dad|father|mother|relatives|in-laws)\b",
    "money": r"\b(money|rent|fees|loan|salary|debt|bills)\b",
    "screen": r"\b(phone|scrolling|instagram|reels|youtube|gaming|screen)\b",
}
# Most pressing first: which factor a reply focuses on.
PRIORITY = ["late_sleep", "low_mood", "no_me_time", "lonely", "studies", "work", "tired", "food",
            "family", "money", "screen"]
# Things that often go together: ask about these next.
LINKS = {
    "late_sleep": ["food", "tired", "screen"],
    "studies": ["late_sleep", "no_me_time", "food"],
    "work": ["no_me_time", "late_sleep", "food"],
    "low_mood": ["no_me_time", "lonely", "late_sleep"],
    "no_me_time": ["low_mood", "late_sleep"],
    "tired": ["late_sleep", "food"],
    "lonely": ["low_mood", "family"],
    "family": ["low_mood", "lonely"],
    "money": ["late_sleep", "low_mood"],
    "screen": ["late_sleep", "tired"],
    "food": ["tired", "late_sleep"],
}
CAUSES = ("studies", "work", "screen")  # reasons someone might be up late


@dataclass(frozen=True)
class Turn:
    text: str
    kind: str  # listen | small_talk | clarify | offer | exercise_exhausted
    exercise_id: str | None = None
    quick_replies: tuple[str, ...] = ()
    # The local chat model may reword this turn: plain conversation only, never
    # tips, permission questions or exercise steps the flow depends on.
    free: bool = False


def is_short_reply(text: str) -> bool:
    """Yes/no-style replies and casual mood answers ("not great", "meh")."""
    return (ACCEPT.match(text) is not None or DECLINE.match(text) is not None
            or small_talk_kind(text) in ("not_great", "doing_well", "greeting", "how_are_you", "thanks", "bye"))


def find_factors(text: str) -> dict[str, str]:
    """Life factors in a message, e.g. {"late_sleep": "2 a.m.", "studies": ""}."""
    found = {name: "" for name, pattern in FACTOR_PATTERNS.items() if re.search(pattern, text, re.I)}
    time = TIME.search(text)
    hour = int(time.group(1) or time.group(3)) if time else None
    if (hour is not None and hour <= 5 and SLEEP_WORDS.search(text)) or LATE_WORDS.search(text):
        found["late_sleep"] = f"{hour} a.m." if hour is not None and hour <= 5 else ""
    return found


def small_talk_kind(text: str) -> str | None:
    clean = text.strip().lower()
    if len(clean.split()) > SMALL_TALK_MAX_WORDS:
        return None
    return next((kind for kind, pattern in SMALL_TALK if re.search(pattern, clean)), None)


_ABOUT_ME = re.compile(r"\b(i|im|ive|ill|me|my|mine|myself)\b", re.I)


def says_more(text: str) -> bool:
    """A short line that goes on about the person after the greeting, thanks or complaint: "thanks, I'm done living"."""
    if ACCEPT.match(text) or DECLINE.match(text):
        return False
    rest = text.strip()
    for pattern in (*(p for _, p in SMALL_TALK), AT_APP):
        rest = re.sub(pattern, " ", rest, flags=0 if pattern is AT_APP else re.I)
    return _ABOUT_ME.search(rest) is not None


class Companion:
    def __init__(self, content: dict, exercises: list[Exercise], bandit: ExerciseBandit,
                 rng: random.Random | None = None, semantic=None):
        self.content = content
        self.semantic = semantic if semantic is not None and semantic.available else None
        self.exercises = {e.id: e for e in exercises}
        self.bandit = bandit
        self.rng = rng or random.Random()

    # ----- helpers --------------------------------------------------------

    def _choose(self, state, tag: str, options: list[str]) -> str:
        """Next variant not used lately, so replies don't repeat."""
        for i, text in enumerate(options):
            if f"{tag}:{i}" not in state.recent:
                break
        else:  # all used lately: the one said longest ago, never the one just said
            last = {j: max(k for k, t in enumerate(state.recent) if t == f"{tag}:{j}") for j in range(len(options))}
            i = min(last, key=last.get)
            text = options[i]
        state.recent = (state.recent + [f"{tag}:{i}"])[-RECENT_LIMIT:]
        return text

    def _choose_one(self, state, tag: str, every: list[str], allowed: list[str]) -> str:
        """Like _choose, but only from `allowed`, keeping tags indexed by position in `every`."""
        for text in allowed:
            if f"{tag}:{every.index(text)}" not in state.recent:
                state.recent = (state.recent + [f"{tag}:{every.index(text)}"])[-RECENT_LIMIT:]
                return text
        return allowed[0]

    def pick(self, state, name: str) -> str:
        return self._choose(state, name, self.content[name])

    def _factor(self, name: str) -> dict:
        return self.content["factors"][name]

    def _reflect(self, state, emotion: str, stressor: str | None) -> str:
        options = self.content["reflections"].get(emotion) or self.content["reflections"]["neutral"]
        text = self._choose(state, f"reflections.{emotion}", options)
        return text.replace("{about}", self.content["about"].get(stressor or "", ""))

    def _empathy(self, state, main: str, now: dict[str, str]) -> str:
        f = self._factor(main)
        time = now.get("late_sleep") or state.factors.get("late_sleep") or "that late"
        if main == "late_sleep":
            cause = next((c for c in CAUSES if c in now), None)
            if cause:
                return f["because"].replace("{time}", time).replace("{cause}", self._factor(cause)["label"])
        options = f["empathy"]
        if time == "that late":  # no time given: skip lines that need one
            options = [o for o in options if "{time}" not in o] or options
        tag = f"factors.{main}.empathy"
        if all(f"{tag}:{f['empathy'].index(o)}" in state.recent for o in options):
            return self.pick(state, "acks")  # topic already acknowledged: don't say the same line again
        i = f["empathy"].index(self._choose_one(state, tag, f["empathy"], options))
        return f["empathy"][i].replace("{time}", time)

    def _question(self, state, main: str, now: dict[str, str]) -> str:
        """A question about this factor, or about one that often goes with it."""
        late_cause_known = main == "late_sleep" and any(c in now for c in CAUSES)
        if not late_cause_known:
            for i, q in enumerate(self._factor(main)["ask"]):
                if f"ask:{main}:{i}" not in state.asked:
                    state.asked.append(f"ask:{main}:{i}")
                    return q
        for linked in LINKS.get(main, []):
            if linked not in state.factors and f"link:{linked}" not in state.asked:
                state.asked.append(f"link:{linked}")
                return self._factor(linked)["link_ask"]
        return self.pick(state, "follow_ups")

    def _suggest(self, state) -> Turn:
        state.topic_stage = 0
        names = [n for n in PRIORITY if n in state.factors][:2]
        tips = [self._factor(n)["tip"] for n in names] or [self.content["general_tip"]]
        lines = [self.content["suggest_lead"]] + [f"• {t}" for t in tips]
        emotion = state.last_emotion if state.last_emotion != "uncertain" else "neutral"
        ex = self.bandit.choose(emotion, state.profile, state.rejected, self.rng)
        if ex is not None:
            state.last_exercise_id = ex.id
            state.offer_emotion = emotion
            state.awaiting_offer = True
            self._remember(state, ex.id)
            lines.append(self.content["suggest_exercise"]
                         .replace("{title}", ex.title)
                         .replace("{minutes}", str(ex.duration_minutes))
                         .replace("{benefit}", self.content["benefits"].get(ex.category, "")))
        lines.append(self.pick(state, "suggest_close"))
        return Turn("\n".join(lines), "offer" if ex else "listen", ex.id if ex else None)

    def _note_factors(self, state, now: dict[str, str]) -> None:
        for name, detail in now.items():
            if detail or name not in state.factors:
                state.factors[name] = detail
        if "late_sleep" in now:  # gives the learning bandit its profile nudges
            state.profile["sleep"] = "poor"
        for name in ("studies", "work"):
            if name in now:
                state.profile["day"] = "study" if name == "studies" else "work"

    # ----- conversation ---------------------------------------------------

    def opening(self, state) -> Turn:
        return Turn(self.content["greeting"], "small_talk")

    def respond(self, state, text: str, allow_offer: bool = True) -> Turn:
        """allow_offer=False (RS-2): keep listening; never suggest or offer exercises."""
        if state.awaiting_permission:  # answer to "would you like a couple of ideas?"
            state.awaiting_permission = False
            if ACCEPT.match(text) and allow_offer:
                return self._suggest(state)
            if DECLINE.match(text):
                return Turn(self.content["permission_no"], "listen")
        if state.awaiting_offer:  # reply right after an exercise suggestion
            state.awaiting_offer = False
            if ACCEPT.match(text):
                return Turn(self.content["offer_accept"], "listen")
            if DECLINE.match(text):  # "not now" is not "it didn't help": nothing is learned
                return Turn(self.content["offer_decline"], "listen")
        if state.feedback_for:  # answer to "how did you feel after the exercise?"
            ex, state.feedback_for = self.exercises.get(state.feedback_for), None
            if ex is not None and allow_offer:
                turn = self._feedback(state, text, ex, ask=False)
                if turn is not None:
                    return turn
        if allow_offer and self.is_follow_up(state, text):
            turn = self._follow_up(state, text)
            if turn is not None:
                return turn
        if allow_offer and is_rejection(text) and state.last_exercise_id:
            return self._rejection(state)
        if aimed_at_app(text):  # a calm, honest answer; never read as a warning sign
            state.topic_stage = 0
            return Turn(self.pick(state, "at_app"), "listen")

        now = find_factors(text)
        meaning = self.semantic.match(text) if self.semantic else {"factors": set(), "intents": set()}
        guessed = not now
        if not now:  # keyword hits are surer; meaning-based matches fill in only when there are none
            now = {name: "" for name in PRIORITY if name in meaning["factors"]}
        self._note_factors(state, now)
        emotion = classify_emotion(text)
        if emotion.emotion not in ("neutral", "uncertain"):
            state.last_emotion = emotion.emotion
        event = NEGATIVE_EVENT.search(text) is not None or "bad_event" in meaning["intents"]
        distressed = bool(now) or event or emotion.emotion not in ("neutral", "uncertain") \
            or STRUGGLE.search(text) is not None

        if HELP_REQUEST.search(text) or "help_request" in meaning["intents"]:
            if allow_offer and (state.factors or distressed):
                return self._suggest(state)
            if not distressed:
                return Turn(self.content["help_without_context"], "listen")

        chat = small_talk_kind(text) or next(  # "idk" once matched "who are you" by meaning
            (i for i in meaning["intents"] if i in self.content["small_talk"]
             and i not in ("who_are_you", "what_can_you_do", "thanks")), None)
        if chat and not distressed:
            free = chat not in ("who_are_you", "what_can_you_do")  # what MindBridge is: exact wording only
            return Turn(self._choose(state, f"small_talk.{chat}", self.content["small_talk"][chat]), "small_talk",
                        free=free)

        if not distressed:
            if state.topic_stage == 1:  # the answer to "what happened?"
                return self._next_on_topic(state, "", self.pick(state, "after_what_happened"), allow_offer)
            if state.topic_stage:  # answering one of our questions: keep the thread going
                return self._next_on_topic(state, "", self.pick(state, "follow_ups"), allow_offer)
            if emotion.confidence < EMOTION_CONFIDENCE_THRESHOLD:
                return Turn(self.pick(state, "clarify"), "clarify", free=True)
            return Turn(self.pick(state, "open_prompts"), "listen", free=True)

        if event and not now and state.topic_stage == 0 and len(text.split()) < DETAILED_WORDS:
            state.topic_stage = 1
            return Turn(self.pick(state, "ask_what_happened"), "listen", free=True)

        if now:
            main = next(n for n in PRIORITY if n in now)
            if (main in CAUSES and not guessed and "late_sleep" in state.factors and "ask:late_sleep:0" in state.asked
                    and "because:late_sleep" not in state.asked):  # "because of X" only for an X they named
                # The answer to "what keeps you up that late?": connect the two.
                state.asked.append("because:late_sleep")
                now = {**now, "late_sleep": state.factors["late_sleep"]}
                main = "late_sleep"
            return self._next_on_topic(state, self._empathy(state, main, now),
                                       lambda: self._question(state, main, now), allow_offer)
        feeling = state.last_emotion if state.last_emotion != "uncertain" else "neutral"
        return self._next_on_topic(state, self._reflect(state, feeling, emotion.stressor),
                                   lambda: self.pick(state, "follow_ups"), allow_offer)

    def _next_on_topic(self, state, empathy: str, question, allow_offer: bool) -> Turn:
        """Count listening replies on a topic; after a few, ask before offering ideas."""
        state.topic_stage += 1
        if allow_offer and state.topic_stage >= ASK_PERMISSION_AFTER:
            state.topic_stage = 0
            state.awaiting_permission = True
            return Turn(f"{empathy} {self.pick(state, 'ask_permission')}".strip(), "listen")
        q = question() if callable(question) else question
        return Turn(f"{empathy} {q}".strip(), "listen", free=True)

    def _rejection(self, state, ack: str | None = None) -> Turn:
        emotion = state.offer_emotion or state.last_emotion or "neutral"
        if not self._rated_after(state, state.last_exercise_id):  # the mood slider already taught the bandit
            self.bandit.record(emotion, state.last_exercise_id, helped=False)
        state.rejected.add(state.last_exercise_id)
        ex = self.bandit.choose(emotion, state.profile, state.rejected, self.rng)
        if ex is None:
            state.last_exercise_id = None
            return Turn(self.content["no_more_exercises"], "exercise_exhausted")
        state.last_exercise_id = ex.id
        state.awaiting_offer = True
        self._remember(state, ex.id)
        retry = (self.content["retry_exercise"].replace("{title}", ex.title)
                 .replace("{minutes}", str(ex.duration_minutes))
                 .replace("{benefit}", self.content["benefits"].get(ex.category, "")))
        return Turn(f"{ack or self.content['rejection_ack']} {retry}", "offer", ex.id)

    # ----- exercises suggested earlier --------------------------------------

    @staticmethod
    def is_follow_up(state, text: str) -> bool:
        """About an exercise MindBridge suggested earlier, or the answer to "how did it go?"."""
        return bool(state.feedback_for) or bool(state.suggested) and bool(
            EXERCISE_REF.search(text) or RECALL.search(text))

    @staticmethod
    def _remember(state, exercise_id: str) -> None:
        state.suggested = ([i for i in state.suggested if i != exercise_id] + [exercise_id])[-SUGGESTED_LIMIT:]

    @staticmethod
    def _rated_after(state, exercise_id: str | None) -> bool:
        return any(m["context"] == "after_exercise" and m["exercise_id"] == exercise_id for m in state.moods)

    def _fill(self, key: str, ex: Exercise) -> str:
        name = ex.title[0].lower() + ex.title[1:]  # used mid-sentence: "the paced breathing"
        return (self.content[key].replace("{name}", name).replace("{minutes}", str(ex.duration_minutes))
                .replace("{benefit}", self.content["benefits"].get(ex.category, "")))

    def _referred_exercise(self, state, text: str) -> Exercise | None:
        """The suggested exercise the person means: the latest one they name, else the latest suggested."""
        lower = text.lower()
        named = lambda ex: ex is not None and any(w in lower for w in EXERCISE_WORDS.get(ex.category, ()))
        for ex_id in reversed(state.suggested):
            if named(self.exercises.get(ex_id)):
                return self.exercises[ex_id]
        # They named one we never suggested (perhaps from the exercise list): that is the one they did.
        other = next((ex for ex in self.exercises.values() if named(ex)), None)
        return other or self.exercises.get(state.suggested[-1])

    def _follow_up(self, state, text: str) -> Turn | None:
        """Answer about an exercise suggested earlier: what it was, or how it went."""
        ex = self._referred_exercise(state, text)
        if ex is None:
            return None
        state.topic_stage = 0
        if RECALL.search(text):
            state.last_exercise_id, state.awaiting_offer = ex.id, True
            return Turn(self._fill("exercise_recall", ex), "offer", ex.id)
        return self._feedback(state, text, ex, ask=True)

    def _feedback(self, state, text: str, ex: Exercise, ask: bool) -> Turn | None:
        """How the exercise went: learn from it, and offer another one if it did not help."""
        if NOT_HELPED.search(text):
            state.last_exercise_id = ex.id
            return self._rejection(state, ack=self._fill("exercise_not_helped", ex))
        if HELPED.search(text):
            if not self._rated_after(state, ex.id):
                self.bandit.record(state.offer_emotion or state.last_emotion or "neutral", ex.id, helped=True)
            return Turn(self._fill("exercise_helped", ex), "listen")
        if not ask:
            return None
        state.feedback_for = ex.id
        return Turn(self._fill("exercise_how_was_it", ex), "listen")
