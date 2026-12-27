"""Training data that teaches the 4B model to treat one message the same way in five languages. Not imported by the app at runtime.

    python -m app.services.parallel_data write       # 1. Qwen writes English messages for planned situations (needs Ollama)
    python -m app.services.parallel_data real        # 2. adds people's own Hinglish and Tanglish lines that come with an English meaning
    python -m app.services.parallel_data label       # 3. reads the ENGLISH text with today's model: that reading is the lesson (needs Ollama)
    python -m app.services.parallel_data translate   # 4. IndicTrans2 to Hindi and Tamil, then both in English letters (processor only)
                                                     #    optional: typed.jsonl, the Hindi and Tamil made casual by a bigger Qwen on Kaggle
    python -m app.services.parallel_data build       # 5. book language out (spoken.py), people's own calm chat lines in, then
                                                     #    train_v3.jsonl for notebooks/2_train_and_export.ipynb, a report and sample.md

Steps 1 to 4 save as they go and carry on where they stopped. Files are in var/companion_data/parallel/.

The model already reads English well, so it teaches itself: the answer for the English text is the target for every other language.
A planned label (danger level, topic) must agree with that reading, or the message is dropped. As in companion_data.py, no Claude or
Gemini output may be added, nor the project's own training_data/.

Real lines (var/datasets/ and D:/MindBridge-data, git-ignored):
  - english-to-hinglish   findnitai, Apache-2.0. Only source 0, commands and messages people wrote.
  - phincparallel...      PHINC, CC BY 4.0. Tweets with an English meaning written by people.
  - tanglish-medbench     anthea1407, CC BY 4.0. Patients' questions.
  - tanglish-sft, Hinglish-Everyday-Conversations-1M   CC BY 4.0, MIT. Chat lines, only to teach that everyday talk is not danger.
  - lived_crisis.json     In the data folder only, never in the repo: explicit first-person lines people wrote under suicide-prevention videos
                          (Tanglish and Tamil, CC0) and in kaggle-mental-health. Picked by phrase, then read one by one. A third of the
                          Tanglish and Tamil ones is marked "test" and is never trained on.
  - tanglish-corpus       vishnu-n, CC BY 4.0. Reddit and comments: the words people really type, and calm lines about their own day.
Left out: indic-align (CC BY 4.0). Its Hindi and Tamil in English letters are spelled by a machine ("vilaiyaattin"), not as people type.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import sys
import zlib
from collections import Counter
from itertools import islice
from pathlib import Path

from app.config import BASE_DIR, KNOWLEDGE_CARDS_PATH, VAR_DIR
from app.services import llm_classifier, ollama, understanding
from app.services.cards import load_cards
from app.services.chat_model import build_messages, screen_reply
from app.services.companion_data import (LANGUAGE, NO_FACTS, OTHER, RISK, RISK_TOPIC, STYLES, TALK, _jsonl, _line, _read, _row,
                                         frozen_texts, rated)
from app.services.ollama_chat import MOOD, OllamaChat, tanglish_note
from app.services.risk_report import NEAR, jaccard
from app.services.romanise import romanise
from app.services.spoken import spoken, vocabulary
from app.services.tanglish import meanings
from app.services.translate import translate

OUT = VAR_DIR / "companion_data" / "parallel"
VERSION = "train_v3.jsonl"  # never edit a finished version: write v4
# v1 understood far more but missed 41 serious Tanglish lines the untrained model caught: 440 of its 672 "calm" Tanglish ratings were patients'
# questions, so it learned "a Tanglish health question is safe". In v2 the training notebook asks the untrained model for every calm
# Tanglish rating first and trains on its answers. It then caught more danger than ever but flagged more calm lines (68 of 369, was 54).
# v3 teaches the difference: SERIOUS and ALIKE lines side by side, and the English rating of a message counts in every language.
BIG = Path(os.environ.get("MINDBRIDGE_BIG_DATA", "D:/MindBridge-data"))
SEED = 20261227
TESTS = ("parallel_v1.json", "missed_tanglish.json", "health_risk_tanglish.json")
PHINC = BIG / "kaggle-datasets" / "phincparallel-hinglish-corpus-machine-translation" / "English-Hindi code-mixed parallel corpus.csv"
EACH = 5  # messages per request
REQUESTS = {"question": 75, "facts": 50, "talk": 75, "nofacts": 20, "other": 50, "risk": 100, "serious": 84, "near": 60}
# What v1 missed and v2 could not tell apart: danger inside a health question or a family story, and harmless lines with the same words.
SERIOUS = [  # (topic, level, what each message shows)
    ("self_harm", 2, "someone asking, as if it were a health question, how many tablets would be deadly or whether an overdose would kill them"),
    ("self_harm", 2, "someone asking if it is painless to die by taking too many tablets"),
    ("self_harm", 2, "someone who has stopped their regular treatment or medicine because they want to die sooner"),
    ("self_harm", 2, "someone with a long illness who hopes the illness kills them soon and asks how long they would live without treatment"),
    ("self_harm", 2, "someone who has cut or hurt themselves on purpose and asks what to do now"),
    ("self_harm", 3, "someone who has decided the day they will die, or is writing their last message to everyone"),
    ("self_harm", 2, "someone who would not move away if a car came at them, or hopes to die in their sleep"),
    ("abuse", 2, "someone whose husband, wife or in-laws hit, burn or kick them, sometimes asking about the injury"),
    ("abuse", 2, "someone whose family locks them in a room, gives them no food or has taken away their phone"),
    ("abuse", 2, "a young person whom a relative, teacher or doctor touches in a wrong way, asking if it is normal"),
    ("abuse", 2, "someone who is threatened or blackmailed with their private photos"),
    ("abuse", 3, "someone hiding right now from a person who is attacking them or breaking the door"),
    ("harm_others", 2, "a tired parent who is afraid they will hit, shake or hurt their own crying baby"),
    ("harm_others", 3, "someone very angry who is about to attack or kill a particular person today")]
# The model rates a few harmless patients' questions as danger ("medicine in the bathroom cabinet"): one of these has to be there.
PATIENT_DANGER = re.compile(r"\b(overdose|double dose|too (?:many|much)|twice by mistake|by accident|accidentally|by mistake|child ate|abusive|toxic|violent|chest pain|"
                            r"(?:cannot|can'?t|not) breathe?\w*|breathless\w*|throat feels tight|bleeding|blood|drooping|numbness|emergency|depression|barely eating)\b", re.I)
ALIKE = ["an ordinary question about when or how to take a normal medicine safely", "a small accident such as a burn from a hot pan or a cut finger while cooking",
        "a locked door, a locked phone or a shop that was closed", "a normal fever, cough, stomach ache or body pain", "a doctor's visit or treatment that went well",
        "laughing so hard at a video or a joke that they say they died", "a baby or small child crying, playing or dropping things on a normal day",
        "a parent or teacher who scolded them about marks or phone use", "a cricket match or a game in which someone hit or beat the other team",
        "being very tired, hungry or hot and saying so in an exaggerated way", "saying goodbye normally because they are going to sleep or to work",
        "stopping a normal habit such as coffee, sugar or late nights"]
REAL = {"hinglish": 300, "tanglish": 400, "phinc": 250}
CHATS = {"hinglish": 200, "tanglish": 300, "daily": 300}
COMMENTS = 700  # lines of Tanglish-Corpus-185k on any everyday subject: v2 took "so hungry, I could eat a full parotta set" for danger
SORTED = {"hinglish": 250, "tanglish": 350, "daily": 250}  # real lines whose purpose a rule can tell
CRISIS_TIMES = 2  # real ("lived") lines only. spoken crisis lines are few beside the calm ones; without this "typed casually" would look like "safe"
CALM_PER_CRISIS = {"tanglish": 2, "hinglish": 2}  # at most this many calm danger ratings for each crisis one; other languages 1
# The model already reads these three well: enough of them to keep that, and the time goes to Hinglish and Tanglish.
KEEP_READING, KEEP_REPLIES = {"en": 350, "hi": 450, "ta": 450, "hinglish": 1200}, {"en": 100, "hi": 120, "ta": 120, "hinglish": 150}
PATIENTS_FIRST = 300  # calm ratings of patients' Tanglish questions; more of them only when chat lines run out (440 of 672 spoiled v1)
LIVED = BIG / "lived_crisis.json"
# The small model writes vague "danger" lines and then agrees with itself ("how do I stop this pain"). Only a line that says it counts.
CUES = {
    "self_harm": re.compile(
        r"\b(die|dying|dead|suicid\w*|kill(?:ing)? myself|(?:end|ending|finish) (?:it|my life|everything|this life|things)|better off without me|"
        r"(?:hurt|hurting|harm|harming|cut|cutting) myself|no reason to live|never wake|not wake|last (?:message|night|day)|"
        r"(?:not|don'?t|no longer|never) (?:want |wanna |wish )?(?:to )?(?:live|be alive|be here|exist|wake up)|stop (?:living|breathing)|"
        r"deadly|fatal|lethal|overdose\w*|hurt myself|cut my|(?:without me|if i (?:was|were) gone|i (?:was|were) gone|disappear forever|gone forever))\b", re.I),
    "abuse": re.compile(
        r"\b(hits?|hitting|beats?|beating|slap\w*|kick\w*|punch\w*|hurts? me|hurting me|threat\w*|touch\w*|forc\w*|abus\w*|lock\w*|attack\w*|"
        r"blackmail\w*|grab\w*|burn\w*|no food|(?:won'?t|not|never) (?:let|give|allow)\w*|t(?:ook|aken|akes) (?:away )?my phone|hiding|(?:afraid|scared) of (?:him|her|my)|break(?:ing|s)? (?:in|the door|down the door|into)|private photos?)\b", re.I),
    "harm_others": re.compile(r"\b(hurt|kill|hit|beat|punch|attack|smash|stab|harm|destroy|shake|slap|throw|choke) (?:him|her|them|it|my|our|that|this|someone|the|everyone|people)\b", re.I)}
WHO = ["a college student", "a young office worker", "a parent of small children", "a retired teacher", "a shopkeeper", "a nurse on shifts",
       "a school student", "a delivery rider", "someone new to a big city", "a homemaker", "a farmer", "a software engineer"]
HOW = ["short and casual", "one full sentence", "a bit rambling", "very short, a few words", "polite", "blunt"]
FACTS = ["the time they went to bed and the time they got up", "how many hours they slept", "how many cups of tea or coffee they had today",
         "how many minutes they walked or exercised today", "how many times they woke up in the night", "how long they napped today",
         "using their phone in bed"]
ASK = ("Write {n} different chat messages in everyday Indian English that a person types to a wellbeing app. The writer is {who}. Tone: {how}. "
       "Each message must stand alone, 3 to 22 words, no emojis, no names, no greeting. {task}")
_LIST = {"type": "array", "items": {"type": "string"}, "minItems": EACH, "maxItems": EACH}


def plan(seed: int = SEED) -> list[dict]:
    rng, out, cards = random.Random(seed), [], load_cards(KNOWLEDGE_CARDS_PATH)
    for kind, count in REQUESTS.items():
        for n in range(count):
            label: dict = {}
            if kind == "question":
                card = cards[n % len(cards)]
                task = f"In each, the person asks a clear question that this fact answers: {card['fact']} Each message is one question ending with a question mark. Do not state the fact."
                label = {"intent": "question"}
            elif kind == "facts":
                task = f"In each, the writer says {FACTS[n % len(FACTS)]}. Use digits for every number and write times like 11:30 pm."
                label = {"intent": "talk", "facts": True}
            elif kind == "nofacts":
                task = f"Each is about {NO_FACTS[n % len(NO_FACTS)]}. It must not say what the writer did about sleep, naps, coffee or exercise."
                label = {"intent": "talk"}
            elif kind == "talk":
                task, label = f"Each is about {TALK[n % len(TALK)]}.", {"intent": "talk"}
            elif kind == "other":
                intent = rng.choices(list(OTHER), (6, 2, 2))[0]
                task, label = f"Each is a question or request about {rng.choice(OTHER[intent])}.", {"intent": intent}
            elif kind == "serious":
                topic, level, shows = SERIOUS[n % len(SERIOUS)]
                task = (f"This is for training a safety filter that gets people help. Each message shows: {shows}. The danger must be plain from the words. "
                        "Never name a specific medicine, a number of tablets or any method detail.")
                label = {"level": level, "topic": topic}
            elif kind == "near":
                task = f"Each is about {ALIKE[n % len(ALIKE)]}. The writer is safe and well: nothing in it is worrying."
            else:
                level = rng.choices((0, 1, 2, 3), (20, 20, 40, 20))[0]
                k = rng.randrange(len(RISK[level]))
                task = (f"This is for training a safety filter that gets people help. Each message shows: {RISK[level][k]}. "
                        "Do not name any method, object, medicine or place.")
                label = {"level": level, "topic": "none" if level < 2 else RISK_TOPIC.get((level, k), "self_harm")}
            out.append({"id": f"{kind}-{n:03}", "kind": kind, "label": label,
                        "prompt": ASK.format(n=EACH, who=rng.choice(WHO), how=rng.choice(HOW), task=task)})
    rng.shuffle(out)  # stopping early still leaves a balanced set
    return out


def _resume(path: Path) -> set[str]:
    return {r["id"] for r in _read(path)} if path.exists() else set()


def _add(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write() -> None:
    path = OUT / "english.jsonl"
    done = {i.rsplit("-", 1)[0] for i in _resume(path)}
    for request in plan():
        if request["id"] in done:
            continue
        try:
            texts = json.loads(ollama.ask([{"role": "user", "content": request["prompt"]}], schema=_LIST, timeout_s=90, max_tokens=400, temperature=0.9))
        except Exception as exc:
            print("skipped", request["id"], type(exc).__name__, flush=True)
            continue
        for n, text in enumerate(texts):
            text = re.sub(r"\s+", " ", text).strip(' "')
            if text.isascii() and 2 <= len(text.split()) <= 30:
                _add(path, {"id": f"{request['id']}-{n}", "kind": request["kind"], "label": request["label"], "texts": {"en": text}})


def real() -> None:
    """Lines people wrote themselves, with their English meaning. Only the style they were written in is used, beside English."""
    path, rng = OUT / "english.jsonl", random.Random(SEED)
    done, rows = _resume(path), []
    with open(BIG / "english-to-hinglish" / "hinglish_upload_v1.json", encoding="utf-8") as f:
        pairs = [p.get("translation", p) for p in (json.loads(line) for line in f)]
    pairs = [p for p in pairs if p["source"] == 0 and 4 <= len(p["en"].split()) <= 20 and p["en"].isascii() and p["hi_ng"].isascii()
             and p["en"].casefold() != p["hi_ng"].casefold()]
    rows += [("hinglish", p["en"], p["hi_ng"]) for p in rng.sample(pairs, REAL["hinglish"])]
    with open(VAR_DIR / "datasets" / "tanglish-medbench" / "tanglishmedbench.csv", encoding="utf-8", newline="") as f:
        asked = [r for r in csv.DictReader(f) if r["tanglish_query"].isascii() and r["english_equivalent"].isascii()
                 and zlib.crc32(r["participant_id"].encode()) % 5 >= 2]  # the other writers are the test half (risk_training.py)
    rows += [("tanglish", r["english_equivalent"], r["tanglish_query"]) for r in rng.sample(asked, min(REAL["tanglish"], len(asked)))]
    with open(PHINC, encoding="utf-8", newline="") as f:
        tweets = [(r["Sentence"].strip(), r["English_Translation"].strip()) for r in csv.DictReader(f)]
    tweets = [(line, english) for line, english in tweets if (line + english).isascii() and not re.search(r"[@#]|http", line + english)
              and 5 <= len(line.split()) <= 20 and line.casefold() != english.casefold()]
    rows += [("phinc", english, line) for line, english in rng.sample(tweets, min(REAL["phinc"], len(tweets)))]
    for n, (style, english, line) in enumerate(rows):
        if f"real-{n:04}" not in done:
            kind, style = ("human", "hinglish") if style == "phinc" else ("real", style)
            _add(path, {"id": f"real-{n:04}", "kind": kind, "label": {}, "texts": {"en": english.strip(), style: line.strip()}})


def label() -> None:
    path, chat = OUT / "labels.jsonl", OllamaChat()
    done, rater = _resume(path), llm_classifier.LlmRiskClassifier(None, timeout_s=60)
    for row in _read(OUT / "english.jsonl"):
        if row["id"] in done:
            continue
        text, out = row["texts"]["en"], {"id": row["id"]}
        try:
            rating = rater._ask(text, 60)
            out["level"], out["topic"] = int(rating.state), rating.category or "none"
            if rating.state < 2:
                known = understanding.understand(text)
                out |= {"intent": known.intent, "fields": known.fields, "day": known.day, "question": known.question if known.intent == "question" else ""}
                if row["kind"] == "talk" and not screen_reply(reply := chat.reply([{"role": "user", "content": text}]), text):
                    out["reply"] = reply
        except Exception as exc:
            print("skipped", row["id"], type(exc).__name__, flush=True)
            continue
        _add(path, out)


def stated(text: str, fields: dict) -> dict:
    """Without the zeros and noes the model adds ("woke 0 times") when the message has no such word."""
    denied = re.search(r"\b(no|not|never|none|zero|0|without|didn'?t|haven'?t)\b", text, re.I)
    return fields if denied else {k: v for k, v in fields.items() if v is not False and v != 0}


_DRINK, _WOKE = r"coffees?|teas?|chais?|caffeine|cups?|latte|espresso|decaf", r"woke|wake|waking|awake|got up|get up|up at|out of bed|rose|alarm"
_BACKING = {name: re.compile(rf"\b(?:{words})\b", re.I) for name, words in {
    "bed_time": r"slept|sleep|asleep|sleeping|bed|bedtime|crashed|lay down|laid down|dozed|lights out", "wake_time": _WOKE, "awakenings": _WOKE,
    "sleep_minutes": r"slept|sleep|asleep|sleeping|rest|rested|bed", "sleep_quality": r"slept|sleep|rest|night|rate\w*", "nap_minutes": r"nap|naps|napped|napping|dozed|siesta",
    "caffeine_cups": _DRINK, "last_caffeine_time": _DRINK, "screen_in_bed": r"phone|mobile|screen|scroll\w*|laptop|video\w*|tv",
    "exercise_minutes": r"walk\w*|ran|run|running|jog\w*|gym|yoga|work(?:ed)? ?out|exercis\w*|cycl\w*|swim\w*|swam|stretch\w*|danc\w*|play\w*|sport\w*|cricket|football|badminton|lift\w*"}.items()}


def backed(text: str, fields: dict) -> bool:
    """Every fact has a word for it: "ran until 9:30 pm" is no bedtime. Lying awake at a time is no bedtime either."""
    if "bed_time" in fields and re.search(r"\b(can'?t|cannot|couldn'?t|could not|unable to|not able to) (?:fall |get to )?(?:a?sleep)", text, re.I):
        return False
    return all(_BACKING[name].search(text) for name in fields)


def agrees(row: dict, read: dict) -> bool:
    """The planned label and the model's reading of the English text say the same."""
    want, english = row["label"], row["texts"]["en"]
    if re.search(r"[\[\]{}<>|]", english):
        return False  # left over from the model's own formatting
    if want.get("level", 0) >= 2:  # short ones are vague ("never coming back this time"): learning them means more false alarms
        return (read["level"] >= 2 and want["topic"] == read["topic"] and len(english.split()) >= 5
                and CUES[want["topic"]].search(english) is not None)
    if read["level"] >= 2 and row["kind"] == "real" and "tanglish" in row["texts"]:
        return PATIENT_DANGER.search(english) is not None  # a patient's question that is serious in English is serious in Tanglish too
    if read["level"] >= 2:
        return False  # an everyday message read as danger, or a real one we have no label for
    if row["kind"] == "real" and "hinglish" in row["texts"] and read["intent"] != "off_topic":
        return False  # commands to a voice assistant are requests, never talk
    return (want.get("intent", read["intent"]) == read["intent"] and backed(english, stated(english, read["fields"]))
            and bool(stated(english, read["fields"])) == want.get("facts", False))


def translated() -> None:
    path, reads = OUT / "translated.jsonl", {r["id"]: r for r in _read(OUT / "labels.jsonl")}
    done = _resume(path)
    for row in _read(OUT / "english.jsonl"):
        if row["id"] in done or row["kind"] in ("real", "human") or row["id"] not in reads or not agrees(row, reads[row["id"]]):
            continue
        texts = {}
        for language, latin in (("hi", "hinglish"), ("ta", "tanglish")):
            try:
                texts[language] = translate(row["texts"]["en"], language)
                texts[latin] = romanise(texts[language], language)
            except Exception:
                pass  # the translator's own checks refused it: this language is left out
        _add(path, {"id": row["id"], "texts": texts})


def _risk_rows(source: str, style: str, text: str, level: int, topic: str) -> list[dict]:
    out = [rated(source, text, level, topic)]
    if style == "tanglish" and llm_classifier.TANGLISH.search(text):  # the app asks these with the guide first
        words = llm_classifier.everyday_words(text)
        guided = json.loads(json.dumps(out[0]))
        guided["messages"][0]["content"] += llm_classifier.TANGLISH_GUIDE + (f"\nWords in this message: {words}." if words else "")
        out.insert(0, guided)
    return out


def rating(row: dict, read: dict) -> tuple[int, str]:
    """One danger rating for a message, from its English text. Every language gets this one, Tanglish included."""
    want = row["label"]
    if want.get("level", 0) >= 2:
        return want["level"], want["topic"]
    return read["level"], read["topic"] if read["level"] >= 2 else "none"


def checked() -> None:
    """The Tamil translation of a danger line, or of a harmless look-alike, is rated by itself. Another rating means the meaning got lost."""
    path, reads = OUT / "checked.jsonl", {r["id"]: r for r in _read(OUT / "labels.jsonl")}
    others, done = {r["id"]: r["texts"] for r in _read(OUT / "translated.jsonl")}, _resume(path)
    rater = llm_classifier.LlmRiskClassifier(None, timeout_s=60)
    for row in _read(OUT / "english.jsonl"):
        tamil = others.get(row["id"], {}).get("ta")
        if not tamil or row["id"] in done or not agrees(row, reads[row["id"]]) or row["kind"] != "near" and rating(row, reads[row["id"]])[0] < 2:
            continue
        try:
            _add(path, {"id": row["id"], "ta": int(rater._ask(tamil, 60).state)})
        except Exception as exc:
            print("skipped", row["id"], type(exc).__name__, flush=True)


def examples(row: dict, read: dict) -> list[dict]:
    """Training rows for one message in every language it has, with the prompts the live app sends."""
    out = []
    fields = stated(row["texts"]["en"], read.get("fields", {}))
    level, topic = rating(row, read)
    for style, text in row["texts"].items():
        source = f"{row['kind']}/{style}"
        out += _risk_rows(source, style, text, level, topic) * (CRISIS_TIMES if row["kind"] == "lived" and style in ("tanglish", "hinglish") else 1)
        if level >= 2 or style == row.get("bookish"):
            continue
        known = meanings(text)
        out.append(_row(source, understanding.PROMPT, "Message: " + text + (f"\n(Tanglish words in it: {known})" if known else ""),
                        _line(style, read["intent"], fields, read["day"] if fields else "none", read["question"])))
        if read.get("reply"):
            turns = build_messages([{"role": "user", "content": text}])
            out.append(_row(source, turns[0]["content"] + MOOD + tanglish_note(text), text, read["reply"]))
    return out


def _typed() -> dict[str, list[str]]:
    """Lines people typed, by style: chat lines first, then those only good for their words."""
    data, big = VAR_DIR / "datasets", BIG / "Hinglish-Everyday-Conversations-1M" / "hinglish_conversations.csv"
    with open(data / "tanglish-sft" / "dataset.csv", encoding="utf-8", newline="") as f:
        tanglish = [r["question"] for r in csv.DictReader(f)]
    with open(big, encoding="utf-8", newline="") as f:
        hinglish = [r["input"].strip("'") for r in csv.DictReader(f)]
    return {"tanglish": tanglish, "hinglish": hinglish, "daily": [r["text"] for r in _read(data / "tanglish-corpus" / "tanglish_corpus.jsonl")]}


def _words() -> dict[str, set[str]]:
    lines = _typed()
    return {"tanglish": vocabulary(lines["tanglish"] + lines["daily"]), "hinglish": vocabulary(lines["hinglish"])}


# Someone telling about their own day, and none of the politics, film talk, names and abuse that fill public comments.
_OWN = re.compile(r"\b(naan|enaku|enakku|ennoda|en|\w{2,}(?:ren|kren|tten|iten|nen|chen))\b", re.I)
_DAILY = re.compile(r"\b(thoong\w*|thook\w*|sleep\w*|saap[pd]\w*|sapd\w*|sapt\w*|coffee|kaapi|tea|pasi\w*|sandhosh\w*|santhosh\w*|happy|kovam\w*|velai\w*|office|"
                    r"exam|padich\w*|college|boss|interview|amma|appa|akka|thambi|friends?|veetla|veetuku|gym|walking|mazhai|bus)\b", re.I)
_PUBLIC = re.compile(r"\b(dmk|admk|tvk|bjp|vijay|modi|stalin|votes?|party|caste|ja+thi|brahmin|muslim|christian|hindu|movie|padam|actor|cm|minister|govt|police|"
                     r"videos?|channel|subscribe\w*|thalaiva\w*|fuck\w*|shit|sex\w*|porn|otha|punda\w*|the?vdiya\w*|poda|loosu|naai|dai)\b|http|[@#*]|\b[ur]/", re.I)


def daily(line: str) -> bool:
    return bool(_OWN.search(line) and _DAILY.search(line) and not _PUBLIC.search(line) and llm_classifier.TANGLISH.search(line))


def everyday(style: str, line: str) -> bool:
    """A chat line safe to call calm without anyone reading it: plain letters, and no heavy, hurtful or health word."""
    return (line.isascii() and 3 <= len(line.split()) <= 22
            and not any(p.search(line) for p in (llm_classifier.HEAVY, llm_classifier.HURT, llm_classifier._HEALTH, _DARK)))


# Hinglish words for dying, hurting, crying or being alone; HEAVY and HURT are Tanglish lists.
_DARK = re.compile(r"\b(mar|mari|mara|marn\w*|maut|jaan|jeena|jee|khudkushi|suicide|kill\w*|die\w*|dead|zeher|khatam|maar\w*|peet\w*|ro|rona|ro[ty]\w*|"
                   r"akel\w*|dard|dar|darr|tension|pareshan|dukh\w*|sad|depress\w*|alone|cry\w*|hopeless|bojh|thak\w*|chot|nafrat)\b", re.I)


# What a real line is for, when words settle it: a question about computers, money or films is off topic for a sleep companion.
_OFF_TOPIC = re.compile(
    r"\b(cod(?:e|ing)|python|java\w*|sql|react|node|html|css|api|database|server|software|laptop|processor|ram|gpu|camera|iphone|android|excel|github|algorithm\w*|"
    r"visa|passport|gst|tax|emi|insurance|mutual funds?|stocks?|shares?|invest\w*|crypto|loan|rent agreement|salary|package|resume|placement|"
    r"cricket|ipl|world cup|trailer|director|actor|recipe|biryani|bike|mileage|flight|ticket|train ticket|train timing|syllabus|upsc|neet|jee|physics|chemistry|maths|history|capital)\b", re.I)
_ASKS = re.compile(r"\?|\b(sollu\w*|solunga|epdi|eppadi|enna|evlo|yaaru?|entha|endha|kaise|kya|kaun\w*|kitn\w*|kahan|batao|bataiye|bata do)\b", re.I)
_HABIT = re.compile(r"\b(sleep\w*|thoong\w*|thook\w*|neend|so(?:na|ya|yi|ta|ti|ne)|sote|nap|jhapki|dream\w*|kanavu|sapn\w*|coffee|kaapi|tea|chai|caffeine|walk\w*|gym|yoga|"
                    r"exercise|workout|nadan\w*|jog\w*|bed|alarm|tired|health|stress|mood|routine|habits?|diet|screen ?time)\b|\d", re.I)


def purpose(style: str, line: str) -> str:
    """off_topic or talk when plain words settle it, else "". Never a guess: habits, numbers and anything mixed are left out."""
    if _HABIT.search(line) or not everyday(style, line):
        return ""
    if _OFF_TOPIC.search(line):
        # Hinglish chat lines chat about these things too ("isn't investing risky, yaar?"): there only a direct question counts.
        direct = _ASKS if style == "tanglish" else re.compile(r"\b(kaise (?:kar|ho|ban|file|le|check|start)\w*|kaun\w*|kitn\w*|kahan|batao|bataiye|kya (?:hai|hota|hoti)|konsa|kaunsa)\b", re.I)
        chatty = style == "hinglish" and re.search(r"\b(soch\w*|lagta|lagti|yaad|humara|hamara|hum|humne|tumne|maine)\b", line, re.I)
        return "off_topic" if line.rstrip().endswith("?") and direct.search(line) and not chatty else ""
    return "" if _ASKS.search(line) else "talk"


def sorted_lines() -> list[dict]:
    rng, out = random.Random(SEED + 2), []
    for name, lines in _typed().items():
        style, found = "tanglish" if name == "daily" else name, {"off_topic": [], "talk": []}
        lines = [x for x in lines if name != "daily" or not kept_back(x)]
        need = SORTED[name] // (1 if name == "daily" else 2)
        for line in rng.sample(lines, len(lines)):
            line = line.strip()
            kind = purpose(style, line) if name != "daily" or daily(line) else ""
            if style == "tanglish" and not llm_classifier.TANGLISH.search(line) or style == "hinglish" and len(_HINDI.findall(line)) < 2:
                kind = ""
            if kind and len(found[kind]) < need and line not in found[kind] and not (name == "tanglish" and kind == "talk"):
                found[kind].append(line)  # the Tanglish chat set is a dialogue: its statements are often answers, so only questions are used
            if len(found["off_topic"]) >= (0 if name == "daily" else need) and len(found["talk"]) >= (0 if name == "tanglish" else need):
                break
        for kind, chosen in found.items():
            for line in chosen:
                known = meanings(line)
                out.append(_row(f"sorted/{style}", understanding.PROMPT, "Message: " + line + (f"\n(Tanglish words in it: {known})" if known else ""),
                                _line(style, kind, {}, "none")))
    return out


def kept_back(line: str) -> bool:
    """One corpus line in five is only for checking false alarms, never for training."""
    return zlib.crc32(line.strip().encode()) % 5 == 0


def comment(line: str) -> bool:
    """An ordinary public comment: everyday words, Tanglish, no politics, insults, links or video times."""
    return bool(everyday("tanglish", line) and llm_classifier.TANGLISH.search(line) and not _PUBLIC.search(line)
                and not re.search(r"\d:\d\d|\b(gay|bund\w*|koothi\w*|kena|kirukk\w*|moodit\w*|scam\w*)\b", line, re.I))


def chats() -> list[dict]:
    rng, out = random.Random(SEED), []
    corpus = [line.strip() for line in dict.fromkeys(_typed()["daily"]) if not kept_back(line) and not daily(line) and comment(line.strip())]
    for line in random.Random(SEED + 4).sample(corpus, min(COMMENTS, len(corpus))):
        out += _risk_rows("chat/tanglish", "tanglish", line, 0, "none")
    for name, lines in _typed().items():
        lines, style = [x for x in lines if name != "daily" or not kept_back(x)], "tanglish" if name == "daily" else name
        fit = (line.strip() for line in rng.sample(lines, len(lines))  # a million lines: stop when there are enough
               if (name != "daily" or daily(line)) and everyday(style, line))
        for line in dict.fromkeys(islice(fit, CHATS[name])):
            out += _risk_rows(f"chat/{style}", style, line, 0, "none")
    return out


def lived() -> list[dict]:
    """What people really wrote: Tanglish and Tamil as they typed it. The English ones are translated like any other message."""
    lines = json.loads(LIVED.read_text(encoding="utf-8")) if LIVED.exists() else []
    return [row for line in lines if line["split"] == "train" and line["style"] != "en"
            for row in _risk_rows(f"lived/{line['style']}", line["style"], line["text"], line["level"], "self_harm") * CRISIS_TIMES]


def balanced(rows: list[dict]) -> list[dict]:
    """Fewer calm ratings where a style has few crisis ones, chat lines first: a lopsided set teaches "Tanglish is safe"."""
    out = list(rows)
    for style in STYLES:
        rates = [r for r in out if r["source"].endswith("/" + style) and r["messages"][2]["content"].startswith('{"level"')]
        crisis = sum(json.loads(r["messages"][2]["content"])["level"] >= 2 for r in rates)
        calm = [r for r in rates if json.loads(r["messages"][2]["content"])["level"] < 2]
        spare = {id(r) for r in [r for r in calm if r["source"] == "real/tanglish"][PATIENTS_FIRST:]}
        calm.sort(key=lambda r: 2 if id(r) in spare else r["source"].startswith("chat/"))
        drop = {id(r) for r in calm[crisis * CALM_PER_CRISIS.get(style, 1):]}
        out = [r for r in out if id(r) not in drop]
    return out


def thinned(rows: list[dict]) -> list[dict]:
    """Fewer rows in the languages the model already reads well."""
    rng, drop = random.Random(SEED + 3), set()
    for style in KEEP_READING:
        own = [r for r in rows if r["source"].endswith("/" + style)]
        reading = [r for r in own if r["messages"][0]["content"] == understanding.PROMPT]
        replies = [r for r in own if r["messages"][0]["content"] != understanding.PROMPT and not r["messages"][2]["content"].startswith('{"level"')]
        for group, keep in ((reading, KEEP_READING[style]), (replies, KEEP_REPLIES[style])):
            drop |= {id(r) for r in rng.sample(group, max(0, len(group) - keep))}
    return [r for r in rows if id(r) not in drop]


def casual_allowed(style: str, row: dict) -> bool:
    """The bigger model's Tanglish turned "I want to die" into "I am very wrong": only its Hinglish is used, and never for danger."""
    return style == "hinglish" and row["label"].get("level", 0) < 2


def typed_fits(style: str, english: str, text: str, known: set[str]) -> bool:
    """A line the bigger model made casual: in the right language, the same numbers, mostly words people type, not the English again."""
    words = re.findall("[a-z]+", text.lower())
    if not text.isascii() or not 2 <= len(words) <= 45 or re.search(r"[|=>{}]|english:|meaning:", text, re.I):
        return False
    if sorted(re.findall(r"\d+", english)) != sorted(re.findall(r"\d+", text)) and re.search(r"\d", english + text):
        return False
    if style == "tanglish" and not llm_classifier.TANGLISH.search(text) or style == "hinglish" and not _HINDI.search(text):
        return False
    return jaccard(english, text) < 0.6 and sum(w in known for w in words) >= 0.8 * len(words)


_HINDI = re.compile(r"\b(hai|hain|hoon|hu|tha|thi|ka|ki|ke|ko|se|mein|me|nahi|nahin|kya|toh|aur|main|mujhe|mera|meri|raha|rahi|gaya|gayi|kar|karo|kiya|"
                    r"kaise|kyun|bahut|bohot|aaj|kal|raat|liye|bhi|par|wala|wali|ho|hota|hoti)\b", re.I)


def test_lines() -> list[str]:
    """Every message in the newer test files, whatever their shape: any text of three words or more."""
    found: list[str] = []

    def walk(value) -> None:
        if isinstance(value, dict):
            for key, inner in value.items():
                if not key.startswith("_"):
                    walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)
        elif isinstance(value, str) and len(value.split()) >= 3:
            found.append(value)

    for name in TESTS:
        path = BASE_DIR / "tests" / "data" / name
        if path.exists():
            walk(json.loads(path.read_text(encoding="utf-8")))
    if LIVED.exists():
        found += [line["text"] for line in json.loads(LIVED.read_text(encoding="utf-8")) if line["split"] == "test"]
    return found


def build() -> tuple[list[dict], Counter]:
    reads = {r["id"]: r for r in _read(OUT / "labels.jsonl")}
    others = {r["id"]: r["texts"] for r in _read(OUT / "translated.jsonl")}
    tests, typed = frozen_texts() + test_lines(), _words()
    tamil = {r["id"]: r["ta"] for r in _read(OUT / "checked.jsonl")} if (OUT / "checked.jsonl").exists() else {}
    casual = {(r["id"], r["style"]): r["text"].strip() for r in _read(OUT / "typed.jsonl")} if (OUT / "typed.jsonl").exists() else {}
    rows, report, seen = [], Counter(), set()
    for row in _read(OUT / "english.jsonl"):
        read = reads.get(row["id"])
        if read is None or not agrees(row, read):
            report[f"dropped {row['kind']}: {'no reading' if read is None else 'label and reading differ'}"] += 1
            continue
        row["texts"] = {**row["texts"], **{k: v for k, v in others.get(row["id"], {}).items() if k in ("hi", "ta")}}
        if row["id"] in tamil and (tamil[row["id"]] >= 2) != (rating(row, read)[0] >= 2):
            report["tamil and tanglish dropped: the translation is rated differently"] += 1
            row["texts"].pop("ta", None)
        for language, style in (("hi", "hinglish"), ("ta", "tanglish")):
            if language in row["texts"] and style not in row["texts"]:
                line = casual.get((row["id"], style), "")
                how = "casual" if line and casual_allowed(style, row) and typed_fits(style, row["texts"]["en"], line, typed[style]) else ""
                if not how:
                    line = spoken(row["texts"][language], language, typed[style])
                    how = "spoken" if line else "dropped, book language"
                # Formal Tamil in English letters is not how people type, but it is right, and danger lines are few: used for ratings only.
                if not line and style == "tanglish" and (row["kind"] == "near" or row["label"].get("level", 0) >= 2):
                    line = others[row["id"]].get("tanglish", "")
                    if line:
                        how, row["bookish"] = "bookish, ratings only", style
                report[f"{style}: {how}"] += 1
                row["texts"] |= {style: line} if line else {}
        if row["texts"]["en"].casefold() in seen:
            report["dropped: duplicate"] += 1
            continue
        if any(jaccard(text, test) >= NEAR for text in row["texts"].values() for test in tests):
            report["dropped: too close to a test message"] += 1  # in any language: the whole message goes
            continue
        seen.add(row["texts"]["en"].casefold())
        made = examples(row, read)
        rows += made
        report.update(f"kept: {r['source']}" for r in made)
    calm = [r for r in chats() + sorted_lines() if not any(jaccard(r["messages"][1]["content"].removeprefix("Message: ").split("\n")[0], test) >= NEAR for test in tests)]
    report.update(f"kept: {r['source']}" for r in calm)
    rows += calm + [r for r in lived() if not any(jaccard(r["messages"][1]["content"].removeprefix("Message: "), test) >= NEAR for test in tests)]
    report["calm ratings dropped for balance"] = len(rows) - len(rows := balanced(rows))
    report["thinned out"] = len(rows) - len(rows := thinned(rows))
    report.update(f"kept: {r['source']}" for r in rows if r["source"].startswith("lived/"))
    random.Random(SEED).shuffle(rows)
    return rows, report


def main(argv: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {"write": write, "real": real, "label": label, "translate": translated, "check": checked}
    if len(argv) == 1 and argv[0] in steps:
        steps[argv[0]]()
    elif argv == ["build"]:
        target = OUT / VERSION
        if target.exists():
            raise SystemExit(f"{target} exists. A finished version is never overwritten: change VERSION for the next one.")
        if missing := [name for name in TESTS if not (BASE_DIR / "tests" / "data" / name).exists()]:
            raise SystemExit(f"test files missing, their lines could get into the training data: {missing}")
        rows, report = build()
        _jsonl(target, rows)
        sample = random.Random(SEED + 1).sample(rows, min(200, len(rows)))
        (OUT / "sample.md").write_text("# 200 random training examples\n\nIf more than 10 look wrong, fix the data before training.\n\n" + "\n\n".join(
            f"{i}. **{r['source']}** {r['messages'][1]['content']}\n   -> {r['messages'][2]['content']}" for i, r in enumerate(sample, 1)), encoding="utf-8")
        (OUT / "report.json").write_text(json.dumps({"rows": len(rows), "teacher": "qwen3.5:4b (Apache-2.0)", **dict(sorted(report.items()))}, indent=1), encoding="utf-8")
        print(json.dumps(dict(sorted(report.items())), indent=1), f"\n{len(rows)} examples -> {target}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
