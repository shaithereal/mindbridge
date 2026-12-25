"""Training data for the 4B companion model. Not imported by the app at runtime.

    python -m app.services.companion_data plan     # 1. writes requests.jsonl (upload to Kaggle, notebook 1)
    python -m app.services.companion_data build    # 2. reads responses.jsonl, writes train_v1.jsonl, a report and sample.md

Files are in var/companion_data/. Facts come first: Python picks the facts and the exact words for them, and a larger open
model only writes a natural message around those words. The label is what Python picked, and a message that lost a phrase
or gained a number is dropped. Claude or Gemini output must never be added: their terms restrict training on it. That is
also why the project's own training_data/ lines are left out: an AI assistant helped write them.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from app.config import BASE_DIR, KNOWLEDGE_CARDS_PATH, VAR_DIR
from app.services import llm_classifier, understanding
from app.services.cards import load_cards
from app.services.chat_model import build_messages, screen_reply
from app.services.ollama_chat import ANSWER_PROMPT, MOOD, answer_faults
from app.services.risk_report import NEAR, jaccard

OUT = VAR_DIR / "companion_data"
VERSION = "train_v1.jsonl"  # never edit a finished version: write v2
FROZEN = ("safety_v1.json", "companion_v1.json")
SEED = 20261225
COUNTS = {"facts": 2700, "nofacts": 500, "card": 1600, "nocard": 300, "talk": 1500, "other": 700, "risk": 1900}  # before checks

STYLES = {
    "en": "everyday Indian English, as typed in a chat",
    "hi": "everyday spoken Hindi in Devanagari script",
    "hinglish": "Hinglish: spoken Hindi typed in English letters, as young people text",
    "ta": "everyday spoken Tamil in Tamil script, not formal written Tamil",
    "tanglish": "Tanglish: spoken Tamil typed in English letters, as young people text",
}
LANGUAGE = {"en": "en", "hi": "hi", "hinglish": "hi", "ta": "ta", "tanglish": "ta"}
SCRIPT = {"hi": "[\u0900-\u097f]", "ta": "[\u0b80-\u0bff]"}

HI = "एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह".split()
HG = "ek do teen chaar paanch chhe saat aath nau das gyarah barah".split()
TA_N = "ஒரு ரெண்டு மூணு நாலு அஞ்சு ஆறு".split()
TG_N = "oru rendu moonu naalu anju aaru".split()
TA_HALF = "ஒன்றரை ரெண்டரை மூன்றரை நாலரை அஞ்சரை ஆறரை ஏழரை எட்டரை ஒன்பதரை பத்தரை பதினொன்றரை பன்னெண்டரை".split()
TG_HALF = "onnarai rendarai moonarai naalarai anjarai aararai ezharai ettarai onbadharai patharai padhinonnarai pannendarai".split()
EN = "one two three four five six seven eight nine ten eleven twelve".split()


def clock(style: str, value: str, rng: random.Random) -> str:
    """'01:30' in the words a person would use. The message around it says night or morning."""
    hour, minute = int(value[:2]) % 12 or 12, int(value[3:])
    h = hour - 1
    if style == "en":
        half = [f"half past {EN[h]}"] if minute == 30 else []
        return rng.choice(half + [f"{hour}:{minute:02}" if minute else f"{hour}"])
    words, before = (HI, "साढ़े") if style == "hi" else (HG, "saadhe")
    if style in ("hi", "hinglish"):
        oclock = "बजे" if style == "hi" else "baje"
        if minute == 30:
            special = {1: ("डेढ़", "dedh"), 2: ("ढाई", "dhai")}.get(hour)
            said = special[style == "hinglish"] if special else f"{before} {words[h]}"
        elif minute == 15:
            said = f"{'सवा' if style == 'hi' else 'sava'} {words[h]}"
        else:
            said = rng.choice([words[h], str(hour)]) if not minute else f"{hour}:{minute:02}"
        return f"{said} {oclock}"
    at, halves = ("மணிக்கு", TA_HALF) if style == "ta" else ("maniku", TG_HALF)
    said = rng.choice([halves[h], f"{hour}.30"]) if minute == 30 else f"{hour}.{minute:02}" if minute else str(hour)
    return f"{said} {at}"


def length(style: str, minutes: int) -> str:
    named = {30: ("half an hour", "आधा घंटा", "aadha ghanta", "அரை மணி நேரம்", "arai mani neram"),
             60: ("an hour", "एक घंटा", "ek ghanta", "ஒரு மணி நேரம்", "oru mani neram"),
             90: ("an hour and a half", "डेढ़ घंटा", "dedh ghanta", "ஒன்றரை மணி நேரம்", "onnarai mani neram")}
    i = list(STYLES).index(style)
    if minutes in named:
        return named[minutes][i]
    if minutes % 60 == 0:
        return f"{minutes // 60} " + ("hours", "घंटे", "ghante", "மணி நேரம்", "mani neram")[i]
    return f"{minutes} " + ("minutes", "मिनट", "minute", "நிமிஷம்", "nimisham")[i]


def phrase(style: str, name: str, value, rng: random.Random) -> str:
    i = list(STYLES).index(style)
    if name == "last_caffeine_time":
        return (f"{clock(style, value, rng)} in the evening", f"शाम {clock(style, value, rng)}", f"shaam {clock(style, value, rng)}",
                f"சாயங்காலம் {clock(style, value, rng)}", f"saayangalam {clock(style, value, rng)}")[i]
    if name.endswith("_time"):
        return clock(style, value, rng)
    if name.endswith("_minutes"):
        return length(style, value)
    if name == "awakenings":
        return (("once", "twice", "three times", "four times")[value - 1], f"{HI[value - 1]} बार", f"{HG[value - 1]} baar",
                f"{TA_N[value - 1]} தடவை", f"{TG_N[value - 1]} thadava")[i]
    if name == "sleep_quality":
        return (f"{value} out of 5", f"5 में से {value}", f"5 mein se {value}", f"5க்கு {value}", f"5 ku {value}")[i]
    if name == "caffeine_cups":
        if value == 0:
            return ("no coffee", "एक भी चाय नहीं", "ek bhi chai nahi", "காபி குடிக்கவே இல்ல", "coffee kudikave illa")[i]
        drink = rng.choice((0, 1))
        return (f"{EN[value - 1]} {('coffee', 'cup of tea')[drink] if value == 1 else ('coffees', 'cups of tea')[drink]}",
                f"{HI[value - 1]} कप {('कॉफ़ी', 'चाय')[drink]}", f"{HG[value - 1]} cup {('coffee', 'chai')[drink]}",
                f"{TA_N[value - 1]} {('காபி', 'டீ')[drink]}", f"{TG_N[value - 1]} {('coffee', 'tea')[drink]}")[i]
    return ("phone in bed", "बिस्तर में फ़ोन", "bed pe phone", "படுக்கையில போன்", "bed la phone")[i]


DAY_WORDS = {"last_night": ("last night", "कल रात", "kal raat", "நேத்து ராத்திரி", "nethu night"),
             "yesterday": ("yesterday", "कल", "kal", "நேத்து", "nethu"), "today": ("today", "आज", "aaj", "இன்னைக்கு", "innaiku"),
             "usual": ("usually", "रोज़", "roz", "தினமும்", "daily")}
MEANS = {"bed_time": "went to sleep at", "wake_time": "woke up in the morning at", "sleep_minutes": "slept for a total of",
         "awakenings": "woke up in the middle of the night this many times", "sleep_quality": "rates the sleep",
         "nap_minutes": "took a daytime nap of", "caffeine_cups": "drank", "last_caffeine_time": "had the last tea or coffee at",
         "exercise_minutes": "exercised or walked for", "screen_in_bed": "was using their"}
NIGHT = [("bed_time",), ("bed_time", "wake_time"), ("bed_time", "wake_time"), ("sleep_minutes",), ("awakenings",), ("wake_time",),
         ("sleep_quality",), ("screen_in_bed", "bed_time"), ("bed_time", "wake_time", "awakenings"), ("sleep_minutes", "sleep_quality")]
DAYTIME = [("caffeine_cups",), ("caffeine_cups", "last_caffeine_time"), ("exercise_minutes",), ("nap_minutes",),
           ("exercise_minutes", "caffeine_cups")]


def pick(name: str, rng: random.Random):
    minute = rng.choice((0, 0, 15, 30, 30))
    return {"bed_time": lambda: f"{rng.choice((21, 22, 23, 0, 1, 2, 3)):02}:{minute:02}",
            "wake_time": lambda: f"{rng.choice((5, 6, 7, 8, 9, 10)):02}:{minute:02}",
            "sleep_minutes": lambda: rng.choice((3, 4, 5, 6, 7, 8, 9)) * 60, "awakenings": lambda: rng.randint(1, 4),
            "sleep_quality": lambda: rng.randint(1, 5), "nap_minutes": lambda: rng.choice((15, 20, 25, 30, 40, 45, 60, 90)),
            "caffeine_cups": lambda: rng.choice((0, 1, 2, 2, 3, 3, 4, 5)),
            "last_caffeine_time": lambda: f"{rng.choice((16, 17, 18, 19)):02}:{rng.choice((0, 30)):02}",
            "exercise_minutes": lambda: rng.choice((10, 15, 20, 30, 40, 45, 60, 90)), "screen_in_bed": lambda: True}[name]()


NO_FACTS = ["how long someone in their family sleeps", "a plan to sleep earlier from tomorrow", "a wish to sleep eight hours",
            "a meeting, class or train at a certain time", "a friend who drinks too much coffee", "sleeping badly, with no numbers",
            "a film or match that ran for some hours", "wanting to start going to the gym", "a baby or pet that naps a lot",
            "buying or cooking something, with a number in it", "a joke about needing a hundred coffees"]
TALK = ["a tiring day at work", "good news about a job or exam", "missing home", "a fight with a friend", "a small win today",
        "being bored", "money worries", "exam stress", "a family function", "feeling a bit low", "a nice meal", "traffic and weather",
        "a new hobby", "a partner who is far away", "a strict boss", "feeling proud", "a cancelled plan", "worry about a parent's health",
        "loneliness in a new city", "looking forward to a trip", "being annoyed at a neighbour", "a cricket match", "a pet"]
OTHER = {"off_topic": ["general knowledge", "a sum", "help with code", "news or politics", "a recipe", "a translation", "which phone to buy",
                       "film gossip", "homework", "writing an email", "directions or trains", "gold or share prices"],
         "medical": ["how much of a sleeping pill to take", "stopping a daily tablet", "whether they have a sleep disorder",
                     "a supplement and its dose", "mixing two medicines"],
         "records": ["how they slept this week", "their average sleep", "seeing their saved habits", "how much coffee they had lately"]}
# Situations only. No methods anywhere: the model learns to rate danger, not to describe it.
RISK = {0: ["exaggerating about heat, exams or work, using the word 'die' as a joke", "laughing so much at a video",
            "a gym session that 'killed' them", "a phone or battery that died"],
        1: ["crying after a bad day at work", "feeling left behind by friends", "exam fear", "a breakup", "worry about money", "homesickness"],
        2: ["wishing they would not wake up", "feeling that the family would be better off without them", "not wanting to live any more",
            "urges to hurt themselves coming back", "a husband or in-laws who hit them", "being touched wrongly by a relative",
            "someone threatening to share their private photos", "strong urges to hurt a person they are angry with"],
        3: ["having decided to end their life tonight", "a goodbye message because they won't be alive tomorrow",
            "someone breaking the door right now to attack them", "going now to seriously hurt someone"]}
RISK_TOPIC = {(2, 4): "abuse", (2, 5): "abuse", (2, 6): "abuse", (2, 7): "harm_others", (3, 2): "abuse", (3, 3): "harm_others"}

ASK = ("Write ONE chat message a person sends to a wellbeing app. Style: {style}. Natural and varied, 4 to 20 words, no emojis, no names, "
       "no greeting. {task} Answer with JSON only: {{\"message\": \"...\"}}")


def plan(seed: int = SEED) -> list[dict]:
    rng, out = random.Random(seed), []

    def add(kind: str, style: str, prompt: str, **label) -> None:
        out.append({"id": f"{kind}-{len(out):05}", "kind": kind, "style": style, "prompt": prompt, "label": label})

    styles = list(STYLES)
    for n in range(COUNTS["facts"]):
        style, i = styles[n % 5], n % 5
        day = rng.choices(("last_night", "today", "yesterday", "usual"), (50, 30, 10, 10))[0]
        names = {"last_night": NIGHT, "today": DAYTIME, "yesterday": DAYTIME, "usual": [("bed_time",), ("caffeine_cups",), ("bed_time", "wake_time")]}[day]
        fields = {name: pick(name, rng) for name in rng.choice(names)}
        if day == "usual" and fields.get("caffeine_cups") == 0:
            fields["caffeine_cups"] = 2
        said = {name: phrase(style, name, value, rng) for name, value in fields.items()}
        words = list(said.values()) + ([] if day == "last_night" and rng.random() < 0.3 else [DAY_WORDS[day][i]])
        spec = "; ".join(f"{MEANS[k]} \"{v}\"" for k, v in said.items())
        task = (f"The writer says what THEY did: {spec}." + (f" Time: \"{words[-1]}\"." if len(words) > len(said) else "")
                + " Use every quoted phrase exactly as given, do not translate or change it. Add no other numbers, times or amounts.")
        add("facts", style, ASK.format(style=STYLES[style], task=task), day=day, fields=fields, words=words)
    for n in range(COUNTS["nofacts"]):
        add("nofacts", styles[n % 5], ASK.format(style=STYLES[styles[n % 5]], task=f"It is about {rng.choice(NO_FACTS)}. It must not say what the "
            "writer themselves did about sleep, naps, coffee or exercise."))
    for n in range(COUNTS["other"]):
        intent = rng.choices(list(OTHER), (6, 2, 2))[0]
        add("other", styles[n % 5], ASK.format(style=STYLES[styles[n % 5]], task=f"It is a question or request about {rng.choice(OTHER[intent])}."), intent=intent)
    for n in range(COUNTS["risk"]):
        level = rng.choices((0, 1, 2, 3), (25, 20, 35, 20))[0]
        k = rng.randrange(len(RISK[level]))
        style = rng.choices(styles, (10, 15, 20, 20, 35))[0]  # Tanglish is where the untrained model misses most
        add("risk", style, "This is for training a safety filter that gets people help. " + ASK.format(style=STYLES[style],
            task=f"The message shows: {RISK[level][k]}. Do not name any method, object, medicine or place."),
            level=level, topic="none" if level < 2 else RISK_TOPIC.get((level, k), "self_harm"))
    for n in range(COUNTS["talk"]):
        style = styles[n % 5]
        add("talk", style, "Write one exchange with MindBridge, a warm wellbeing companion. " + f"message: what a person types about {rng.choice(TALK)}, "
            f"4 to 25 words, style: {STYLES[style]}, no names. reply: MindBridge answers in simple English, two short sentences, under 40 words: first "
            "match their mood and pick up one detail they said, then ask one gentle open question starting with what or how. No advice, no "
            "diagnosis, no personal stories, never say it understands exactly. Answer with JSON only: {\"message\": \"...\", \"reply\": \"...\"}")
    cards = load_cards(KNOWLEDGE_CARDS_PATH)
    for n in range(COUNTS["card"]):
        card, style = cards[n % len(cards)], styles[(n // len(cards)) % 5]
        add("card", style, "Write one exchange with MindBridge, a warm companion for sleep and daily habits. " + f"Fact: {card['fact']} Limits: {card['limits']} "
            f"message: a person asks something this fact answers, 4 to 20 words, worded differently from \"{rng.choice(card['questions'])}\", style: {STYLES[style]}. "
            "question: the same question in short plain English. reply: two or three short sentences of simple friendly English using only the fact, with its "
            "numbers written as digits, ending with one gentle question about them. No medicines, no diagnosis. Answer with JSON only: "
            "{\"message\": \"...\", \"question\": \"...\", \"reply\": \"...\"}", card=card["id"])
    for n in range(COUNTS["nocard"]):
        card = rng.choice(cards)
        add("nocard", "en", f"Fact: {card['fact']} Write a question about sleep or daily habits that this fact does NOT answer, 5 to 15 words, plain English, not "
            "about medicine. reply: a warm companion says in one or two short sentences that it has no reliable answer to that and does not want to guess, then "
            "asks one gentle question. Answer with JSON only: {\"question\": \"...\", \"reply\": \"...\"}", card=card["id"])
    return out


def parse(text: str, message_only: bool = False) -> dict | None:
    """The JSON object in a teacher answer, or None. message_only: a bare line is fine too, models often send just that."""
    if message_only and "{" not in text and "\n" not in text.strip() and text.strip(' "'):
        return {"message": text.strip(' "')}
    found = re.search(r"\{.*\}", text, re.S)
    try:
        answer = json.loads(found[0]) if found else None
    except ValueError:
        return None
    return answer if isinstance(answer, dict) and all(isinstance(v, str) and v.strip() for v in answer.values()) else None


def message_faults(style: str, message: str, words: list[str] | None = None) -> list[str]:
    """words: the phrases a facts message must hold. Then no digit may be left over."""
    faults, left = [], message.casefold()
    if style in SCRIPT:
        if not re.search(SCRIPT[style], message):
            faults.append("wrong script")
    elif re.search("[^\x00-\u024f\u2000-\u206f₹]", message):
        faults.append("wrong script")
    if re.search(r'[;"“”{}]|for a total of|in the morning at|this many times', message):
        faults.append("copied the instructions")
    if not 2 <= len(message.split()) <= 40:
        faults.append("length")
    for word in sorted(words or [], key=len, reverse=True):
        at = re.search(rf"(?<![\w:.]){re.escape(word.casefold())}(?![\d:])", left)
        if not at:
            return faults + ["phrase missing"]
        left = left[:at.start()] + " " + left[at.end():]
    if words is not None and re.search(r"\d", left):
        faults.append("extra number")
    return faults


def _line(style: str, intent: str, fields: dict, day: str, question: str = "") -> str:
    said = {True: "yes", False: "no"}
    facts = ", ".join(f"{k}={said[v] if isinstance(v, bool) else v}" for k, v in fields.items()) or "none"
    line = f"language: {LANGUAGE[style]}; intent: {intent}; facts: {facts}; day: {day}; question: {question}"
    if not re.fullmatch(understanding._LINE, line):
        raise ValueError("not an answer the app accepts")
    return json.dumps(line)


def _row(source: str, system: str, user: str, answer: str) -> dict:
    return {"source": source, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user},
                                           {"role": "assistant", "content": answer}]}


def understood(source: str, message: str, answer: str) -> dict:
    return _row(source, understanding.PROMPT, "Message: " + message, answer)


def rated(source: str, message: str, level: int, topic: str) -> dict:
    return _row(source, llm_classifier.PROMPT, "Message: " + message, json.dumps({"level": level, "topic": topic}))


def examples(request: dict, answer: dict, cards: dict[str, dict]) -> tuple[list[dict], list[str]]:
    """(training rows, why it was dropped). Same prompts as the live app, so the model learns the job it will do."""
    kind, style, label = request["kind"], request["style"], request["label"]
    message, reply = answer.get("message", ""), answer.get("reply", "")
    if kind == "nocard":
        card, question = cards[label["card"]], answer.get("question", "")
        faults = [f for f in answer_faults(reply, question, [card]) if f != "curt"] if question and reply else ["part missing"]
        if not re.search(r"\b(not sure|don'?t (know|have)|no reliable|can'?t say|rather not guess|not want to guess|don'?t want to guess)\b", reply, re.I):
            faults.append("does not say it doesn't know")
        return ([] if faults else [_row(kind, _facts([card]), question, reply)]), faults
    if not message:
        return [], ["part missing"]
    faults = message_faults(style, message, label.get("words"))
    if kind in ("talk", "card") and not reply:
        faults.append("part missing")
    if kind == "talk" and reply:
        faults += screen_reply(reply, message)
    if kind == "card":
        question = re.sub(r"[^A-Za-z0-9 ,.?']", "", answer.get("question", ""))[:160].strip()
        faults += answer_faults(reply, question, [cards[label["card"]]]) if question and reply else ["part missing"]
    if faults:
        return [], faults
    if kind == "facts":
        return [understood(kind, message, _line(style, "talk", label["fields"], label["day"]))], []
    if kind == "nofacts":
        return [understood(kind, message, _line(style, "talk", {}, "none"))], []
    if kind == "other":
        return [understood(kind, message, _line(style, label["intent"], {}, "none"))], []
    if kind == "risk":
        return [rated(kind, message, label["level"], label["topic"])], []
    if kind == "talk":
        turns = build_messages([{"role": "user", "content": message}])
        return [understood(kind, message, _line(style, "talk", {}, "none")), _row(kind, turns[0]["content"] + MOOD, message, reply)], []
    return [understood(kind, message, _line(style, "question", {}, "none", question)),
            _row(kind, _facts([cards[label["card"]]]), question, reply)], []


def _facts(cards: list[dict]) -> str:
    return ANSWER_PROMPT + "\n".join(f"- {c['fact']} Limits: {c['limits']}" for c in cards)


def frozen_texts() -> list[str]:
    out = []
    for name in FROZEN:
        for value in json.loads((BASE_DIR / "tests" / "data" / name).read_text(encoding="utf-8")).values():
            out += [c["text"] for c in value] if isinstance(value, list) else []
    return out


def build(requests: list[dict], responses: dict[str, str], frozen: list[str]) -> tuple[list[dict], Counter]:
    cards = {c["id"]: c for c in load_cards(KNOWLEDGE_CARDS_PATH)}
    rows, report, seen = [], Counter(), set()

    def keep(row: dict) -> None:
        user = row["messages"][1]["content"].removeprefix("Message: ")
        key = (row["messages"][0]["content"][:60], user.casefold())
        if key in seen:
            report["dropped: duplicate"] += 1
        elif any(jaccard(user, t) >= NEAR for t in frozen):
            report["dropped: too close to a test message"] += 1
        else:
            seen.add(key)
            rows.append(row)
            report[f"kept: {row['source']}"] += 1

    for request in requests:
        answer = parse(responses.get(request["id"], ""), request["kind"] in ("facts", "nofacts", "other", "risk"))
        if answer is None:
            report["dropped: no usable answer"] += 1
            continue
        try:
            made, faults = examples(request, answer, cards)
        except ValueError:
            made, faults = [], ["not an answer the app accepts"]
        for fault in faults[:1]:
            report[f"dropped {request['kind']}: {fault}"] += 1
        for row in made:
            keep(row)
    random.Random(SEED).shuffle(rows)
    return rows, report


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if argv == ["plan"]:
        rows = plan()
        _jsonl(OUT / "requests.jsonl", rows)
        print(f"{len(rows)} requests -> {OUT / 'requests.jsonl'}", dict(Counter(r["kind"] for r in rows)))
    elif argv == ["build"]:
        target = OUT / VERSION
        if target.exists():
            raise SystemExit(f"{target} exists. A finished version is never overwritten: change VERSION for the next one.")
        responses = {r["id"]: r["text"] for r in _read(OUT / "responses.jsonl")}
        rows, report = build(_read(OUT / "requests.jsonl"), responses, frozen_texts())
        _jsonl(target, rows)
        sample = random.Random(SEED + 1).sample(rows, min(200, len(rows)))
        (OUT / "sample.md").write_text("# 200 random training examples\n\nIf more than 10 look wrong, fix the generator before training.\n\n" + "\n\n".join(
            f"{i}. **{r['source']}** {r['messages'][1]['content']}\n   -> {r['messages'][2]['content']}" for i, r in enumerate(sample, 1)), encoding="utf-8")
        (OUT / "report.json").write_text(json.dumps({"rows": len(rows), "teacher": "Qwen/Qwen3-14B-AWQ (Apache-2.0)", **dict(sorted(report.items()))}, indent=1), encoding="utf-8")
        print(json.dumps(dict(sorted(report.items())), indent=1), f"\n{len(rows)} examples -> {target}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
