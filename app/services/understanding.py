"""What one everyday message is for, and the sleep and habit facts in it. English, Hindi and Tamil, one model call."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.services import ollama
from app.services.llm_classifier import HEAVY, TANGLISH
from app.services.tanglish import meanings
from app.services.tracker import Habits, valid_fields

INTENTS = ("talk", "question", "records", "medical", "off_topic")
DAYS = ("last_night", "today", "yesterday", "usual", "unclear", "none")
_FACT = f"({'|'.join(Habits.model_fields)})=[0-9a-z:]{{1,5}}"
# One compact line, facts as a list. As JSON the model spent half its time on indentation, and given one optional key
# per fact it filled in times and zeros nobody had said.
_LINE = (f"language: (en|hi|ta); intent: ({'|'.join(INTENTS)}); facts: (none|{_FACT}(, {_FACT}){{0,9}}); "
         f"day: (?P<day>{'|'.join(DAYS)}); question: (?P<question>[A-Za-z0-9 ,.?']{{0,160}})")
SCHEMA = {"type": "string", "pattern": "^" + re.sub(r"\?P<\w+>", "", _LINE) + "$"}
PROMPT = """Read ONE chat message to a sleep and daily-habits companion. It may be English, Hindi, Hinglish, Tamil or Tanglish. Answer with one line in the form shown in the examples.

language: en, hi (Hindi or Hinglish) or ta (Tamil or Tanglish).
intent:
- question: asks for information or tips about sleep, naps, caffeine, tea, food at night, exercise, screens, bedtime or routine
- records: asks about their own saved sleep or habits ("how did I sleep this week")
- medical: asks about a medicine, pill, dose, supplement, diagnosis or treating an illness (not tea, coffee or food)
- off_topic: asks for something unrelated, such as general knowledge, news, sums, code, homework, recipes, writing
- talk: everything else, including feelings, their day, small talk and telling you what they did
facts: what the writer says THEY did, as name=value, separated by commas. Most messages have none. List a fact only if the message states it. Never guess, never add a zero or a "no" that was not said, never work out a duration from two times. Ignore wishes, plans ("I'll sleep at 9"), jokes and other people.
- bed_time, wake_time, last_caffeine_time = 24-hour HH:MM
- sleep_minutes, nap_minutes (all naps added up), exercise_minutes (walking, gym, yoga, sport) = minutes
- awakenings = times they woke in the night
- sleep_quality = 1 to 5, only if they rate it out of 5
- caffeine_cups = cups of coffee or tea, 0 only if they say they had none
- screen_in_bed = yes or no, using a phone or screen in bed
day: which day the facts are about. last_night = the most recent night ("last night", "kal raat", "nethu night", or a night with no day given), today (also naps, drinks and exercise with no day given), yesterday = the day before, usual = a habit, unclear, none = no facts.
question: only for intent question, the question in short plain English. Otherwise empty.

Examples:
"slept at 2, up at 9, woke once" -> language: en; intent: talk; facts: bed_time=02:00, wake_time=09:00, awakenings=1; day: last_night; question:
"ran 20 min today, no tea" -> language: en; intent: talk; facts: exercise_minutes=20, caffeine_cups=0; day: today; question:
"I usually sleep at 11" -> language: en; intent: talk; facts: bed_time=23:00; day: usual; question:
"mom sleeps at 9" -> language: en; intent: talk; facts: none; day: none; question:
"feeling tired and sad" -> language: en; intent: talk; facts: none; day: none; question:
"phone dekhte dekhte 1 baje soya" -> language: hi; intent: talk; facts: screen_in_bed=yes, bed_time=01:00; day: last_night; question:
"madhyanam thoongradhu nalladha" -> language: ta; intent: question; facts: none; day: none; question: Is it good to sleep in the afternoon?
"who won the election" -> language: en; intent: off_topic; facts: none; day: none; question:"""

# "I am coming / going / doing": a clause ending in a Tamil first-person verb, typed in English letters.
_TELLING = re.compile(r"\w{2,}en(?: (?:da|di|pa|ma|bro))?\s*(?:[,.!]|$)", re.I)
_ASKING = re.compile(
    r"\?|\b(y?enna\w*|y?epp?a?di\w*|epp?o\w*|yeppo\w*|ev[av]?lo\w*|edhu\w*|yae?n|yen|yaaru?\w*|y?enga|sollu\w*|tips?|"
    r"what|why|how|when|which|can|should|is it)\b", re.I)
# "Ok, talk to you later", as the end of a message. The group that matches is the language. "I'll talk to him later" and "avan
# kitta apram pesuren" (I'll talk to him later) are not a goodbye to the app: only fullmatch, or work before it, counts.
_GAP = r"[\s,.!]+"
_TALK_LATER = re.compile(
    rf"[\s,.!]*(?:(?P<en>(?:(?:ok|okay|sure|alright|bye|i'?ll|i will|let'?s|we'?ll){_GAP})*(?:(?:talk|speak|chat)(?: (?:to|with) (?:you|u))? later|ttyl))|"
    rf"(?P<ta>(?:(?:ok|okay|sari|seri|naan|naama|da|di|pa|ma|bro|சரி|ஓகே|நான்|நாம){_GAP})*(?:app?u?r[ao]m|naa?laik+u|அப்புறம்|அப்பறம்|பிறகு|நாளைக்கு){_GAP}"
    r"(?:pesuren|pesuven|pesa?laa?m|paa?kk?alaa?m|பேசுகிறேன்|பேசுறேன்|பேசறேன்|பேசலாம்|பார்க்கலாம்))|"
    rf"(?P<hi>(?:(?:ok|okay|accha|acha|theek|thik|hai|chalo|main|hum|yaar|ठीक|है|अच्छा|ओके|चलो|मैं|हम){_GAP})*(?:baad me(?:in)?|kal|phir|fir|बाद में|कल|फिर){_GAP}"
    r"(?:baa?t|बात) (?:kart[aei]|karenge|karu+ng[ai]|करत[ेाी]|करेंगे|करू[ंँ]ग[ाी])(?: (?:hai|hain|hoon|hu|hun|हैं|हूँ|हूं))?))"
    r"(?:[\s,.!]+(?:da|di|pa|ma|bro|yaar))?[\s,.!।]*$", re.I)
# Work, study, travel or an errand: a plain reason to leave.
_BUSY = re.compile(
    r"\b(?:work|office|job|shift|meeting|class|college|school|exam|study|studying|homework|assignment|project|deadline|shop|shopping|market|"
    r"cook|cooking|errands?|chores|gym|bus|train|flight|busy|velai|kadai\w*|vaanga\w*|padikka\w*|samaikka\w*|kovil|bank|"
    r"kaam|dukaan|bazaa?r|padhna|padhai|khana banana)\b|"
    r"வேலை|கடை|ஆபீஸ்|ஆபிஸ்|மீட்டிங்|படிக்க|சமைக்க|பள்ளி|காலேஜ்|काम|दुकान|ऑफिस|मीटिंग|पढ़|बाज़ार|बाजार|खाना बना", re.I)
# "I lost my job", "velai illa": work is the worry, not the reason to leave.
_NOT_BUSY = re.compile(
    r"\b(?:lost|lose|losing|fired|quit|hate|no (?:job|work)|not|don'?t|can'?t|nothing|illa\w*|pochu|poi?duchu|nahi+n?|nhi|chali gay[ai]|chhoot\w*)\b|"
    r"இல்ல|போச்சு|नहीं|चली गई|छूट", re.I)


# The whole message is a plain "bye", "sari bye da", "good night, see you tomorrow". Anything more ("bye forever") is not.
_BYE = (r"(?:bye+|good ?bye|good ?night|gn|tata|take care|see (?:you|u|ya)(?: (?:soon|later|tomorrow|again))?|gtg|got to go|gotta go|"
        r"(?P<ta>(?:poitu|poyitu|poyittu) var[ae]+n|பை|குட் ?நைட்|போயிட்டு (?:வரேன்|வர்றேன்))|"
        r"(?P<hi>(?:phir|fir|kal) mil(?:te|enge)(?: hai?n?)?|shubh ratri|बाय|शुभ रात्रि|(?:फिर|कल) (?:मिलेंगे|मिलते हैं)))")
_PLAIN_BYE = re.compile(
    rf"[\s,.!]*(?:(?:ok|okay|alright|thanks|thank you|(?P<ta1>sari|seri|nandri|சரி|நன்றி)|(?P<hi1>theek hai|accha|acha|ठीक है|अच्छा)){_GAP})*{_BYE}"
    rf"(?:{_GAP}(?:{re.sub(r'[?]P<..>', '?:', _BYE)}|(?P<ta2>da|di|pa|ma)|(?P<hi2>yaar|ji)|bro))*[\s,.!।]*", re.I)


def plain_bye(text: str) -> tuple[str | None] | None:
    """(language, or None when the words are English,) for a plain goodbye; None for anything else."""
    match = _PLAIN_BYE.fullmatch(text) if len(text) <= 80 else None
    return match and (next((name[:2] for name, found in match.groupdict().items() if found), None),)


def talk_later(text: str, whole: bool = True) -> re.Match | None:
    """whole=False: also as the end of a longer message. Only 80 characters are read: long repetitive text made this slow."""
    if whole:
        return _TALK_LATER.fullmatch(text) if len(text) <= 80 else None
    return _TALK_LATER.search(text[-80:])


def has_work(text: str) -> bool:
    return bool(_BUSY.search(text)) and not _NOT_BUSY.search(text) and not HEAVY.search(text)


@dataclass(frozen=True)
class Understood:
    language: str
    intent: str
    day: str
    fields: dict
    question: str = ""
    misread: bool = False  # the words contradict the model's answer: it did not understand the message


def _value(name: str, text: str):
    if name.endswith("_time"):
        return text
    if name == "screen_in_bed":
        return {"yes": True, "no": False}.get(text)
    return int(text) if text.isdecimal() else None


def typed_language(text: str) -> str | None:
    """hi or ta when the letters or the words settle it. The model takes Tanglish for Hindi."""
    if re.search("[\u0900-\u097f]", text):
        return "hi"
    return "ta" if re.search("[\u0b80-\u0bff]", text) or TANGLISH.search(text) else None


def understand(text: str) -> Understood:
    known = meanings(text)
    note = f"\n(Tanglish words in it: {known})" if known else ""
    line = json.loads(ollama.ask([{"role": "system", "content": PROMPT}, {"role": "user", "content": "Message: " + text + note}],
                                 schema=SCHEMA, timeout_s=5.0, max_tokens=120))
    match = re.fullmatch(_LINE, line)
    if not match:
        raise ValueError("unexpected answer")
    language, intent, facts, day, question = match[1], match[2], match[3], match["day"], match["question"]
    pairs = dict(fact.split("=", 1) for fact in facts.split(", ") if "=" in fact)
    fields = valid_fields({k: _value(k, v) for k, v in pairs.items()})
    if fields and intent == "records":
        intent = "talk"  # they are telling, not asking
    misread = bool(intent in ("question", "off_topic") and TANGLISH.search(text) and _TELLING.search(text) and not _ASKING.search(text))
    if misread:
        intent = "talk"  # the model invents a question for "going to the shop to get milk"
    elif intent == "off_topic" and language == "ta" and not _ASKING.search(text):
        intent = "talk"  # news about their team or their cooking is not a request
    if fields and day == "none":
        day = "today"  # facts always belong to some day
    return Understood(typed_language(text) or language, intent, day, fields, question.strip() or text, misread)
