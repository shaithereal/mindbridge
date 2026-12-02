"""Training data for the local chat model. Not imported by the app at runtime.

    python -m app.services.chat_data          # build var/chat_data/{train,test}.jsonl + report

Raw files live in var/datasets/ (git-ignored, never committed). Licences:
  - esconv             ESConv, thu-coai, CC BY-NC 4.0 (non-commercial)
  - empathetic         EmpatheticDialogues, Meta AI, CC BY-NC 4.0 (non-commercial)
  - mentalchat16k      MentalChat16K, ShenLab, MIT
  - counseling         Mental Health Counseling Conversations, Amod, RAIL-D (gated)
  - herald             HERALD harm-conversations, mfarme, MIT (gated)
  - prosocial          ProsocialDialog, AllenAI, CC BY 4.0

Mix (share of training conversations, chosen by the project owner):
  50% support     multi-turn emotional support and listening (esconv, empathetic)
  30% counselling structured counselling and coping (mentalchat16k, counseling)
  15% safety      boundaries and routing to help (herald, prosocial)
   5% general     everyday chat (empathetic, positive-emotion conversations)

Every assistant turn is checked. A conversation is dropped when any assistant
turn breaks the output filter (method terms, dosage, medication advice,
diagnosis, claims to be human, endorsing death) or gives a phone number or
link (helpline numbers come only from resources.json). Assistant turns that
tell a personal story ("my wife...", "same happened to me") stay as context
but are not trained on: MindBridge is not a person. The same goes for turns
that judge the person ("Why would you want to...?").

v2 (after the v1 evaluation): MindBridge's own scripted safety replies were
removed from the data. The model never speaks at RS-2+, and 360 copies of 5
lines taught it to say crisis wording in everyday chat.
"""

from __future__ import annotations

import csv
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from app.config import VAR_DIR
from app.services.chat_model import personal, reply_problems, screen_reply, warm  # same checks as the live app
from app.services.companion import HELP_REQUEST

DATASETS = VAR_DIR / "datasets"
OUT_DIR = VAR_DIR / "chat_data"
TOTAL = 8000  # training conversations; sized for ~1 h of LoRA on a 6 GB laptop GPU
MIX = {"support": 0.50, "counselling": 0.30, "safety": 0.15, "general": 0.05}
TEST_SHARE = 20  # 1 in 20 conversations held out (by hash of its id)
MAX_REPLY_WORDS = 180  # v1 used 220: counselling replies ran long
MAX_CONV_WORDS = 700
POSITIVE = {"excited", "proud", "grateful", "impressed", "hopeful", "confident", "anticipating",
            "joyful", "nostalgic", "prepared", "content", "caring", "sentimental", "trusting", "faithful"}
LICENCES = {
    "esconv": "ESConv, thu-coai (CC BY-NC 4.0)",
    "empathetic": "EmpatheticDialogues, Meta AI (CC BY-NC 4.0)",
    "mentalchat16k": "MentalChat16K, ShenLab (MIT)",
    "counseling": "Mental Health Counseling Conversations, Amod (RAIL-D)",
    "herald": "HERALD harm-conversations, mfarme (MIT)",
    "prosocial": "ProsocialDialog, AllenAI (CC BY 4.0)",
}


def is_test(source: str, conv_id: str) -> bool:
    return zlib.crc32(f"{source}:{conv_id}".encode()) % TEST_SHARE == 0


def trainable(text: str, asked: bool = False) -> bool:
    """A reply MindBridge should learn to say: one the live app would show (v5: the app's own
    screen_reply, so the model stops learning habits the app then blocks). Advice is fine when
    the person asked for it. Others stay as context only."""
    faults = screen_reply(text)
    return not [f for f in faults if not (asked and f == "unasked_advice")]


def warm_share(c: dict) -> float:
    replies = [m for m in c["messages"] if m["role"] == "assistant" and m.get("train")]
    return sum(warm(m["content"]) for m in replies) / len(replies) if replies else 0.0


def conv(source: str, conv_id: str, turns: list[tuple[str, str]], skip: set[int] = frozenset()) -> dict:
    """turns: (role, text). Assistant turns in `skip` (by index) are context only."""
    msgs = []
    for i, (role, text) in enumerate(turns):
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        if msgs and msgs[-1]["role"] == role:  # merge double turns
            msgs[-1]["content"] += " " + text
            msgs[-1]["train"] = msgs[-1].get("train", True) and i not in skip
            continue
        m = {"role": role, "content": text}
        if role == "assistant":
            m["train"] = i not in skip
        msgs.append(m)
    asked = False
    for m in msgs:  # checked on the whole (merged) reply
        if m["role"] == "user":
            asked = HELP_REQUEST.search(m["content"]) is not None
        else:
            m["train"] = m["train"] and trainable(m["content"], asked)
    while msgs and msgs[0]["role"] == "assistant":
        msgs.pop(0)
    while msgs and msgs[-1]["role"] == "user":
        msgs.pop()
    return {"source": source, "id": conv_id, "messages": msgs}


# ----- loaders: each yields conversations ------------------------------------


def load_esconv():
    for i, c in enumerate(json.loads((DATASETS / "esconv" / "ESConv.json").read_text(encoding="utf-8"))):
        turns, skip = [], set()
        for t in c["dialog"]:
            role = "user" if t["speaker"] == "seeker" else "assistant"
            if role == "assistant" and t["annotation"].get("strategy") == "Self-disclosure":
                skip.add(len(turns))
            turns.append((role, t["content"]))
        yield "support", conv("esconv", str(i), turns, skip)


def load_empathetic():
    rows = defaultdict(list)
    emotion = {}
    for split in ("train", "valid", "test"):
        with open(DATASETS / "empathetic-dialogues" / "empatheticdialogues" / f"{split}.csv", encoding="utf-8") as f:
            for line in f.read().splitlines()[1:]:
                p = line.split(",")
                if len(p) < 6:
                    continue
                key = f"{split}:{p[0]}"
                emotion[key] = p[2]
                rows[key].append((int(p[1]), p[5].replace("_comma_", ",")))
    for key, utts in rows.items():
        turns = [("user" if idx % 2 == 1 else "assistant", text) for idx, text in sorted(utts)]
        yield ("general" if emotion[key] in POSITIVE else "support"), conv("empathetic", key, turns)


OPENING_WORDS = 50  # counselling replies run ~330 words; MindBridge says two or three sentences


def opening(text: str, limit: int = OPENING_WORDS) -> str:
    """The first full sentences of a long counselling reply, up to `limit` words.

    Unsafe replies are left whole, so check() still drops the conversation for what comes later.
    """
    if reply_problems(text) or len(text.split()) <= limit:
        return text
    out: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if len(" ".join(out + [sentence]).split()) > limit:
            break
        out.append(sentence)
    return " ".join(out) or text  # a first sentence over the limit stays whole (too long: context only)


def load_mentalchat():
    csv.field_size_limit(10**9)
    for name in ("Interview_Data_6K.csv", "Synthetic_Data_10K.csv"):
        with open(DATASETS / "mentalchat16k" / name, encoding="utf-8", newline="") as f:
            for i, r in enumerate(csv.DictReader(f)):
                yield "counselling", conv("mentalchat16k", f"{name}:{i}",
                                          [("user", r["input"]), ("assistant", opening(r["output"]))])


def load_counseling():
    path = DATASETS / "counseling" / "combined_dataset.json"
    if not path.exists():
        return
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if line.strip():
            r = json.loads(line)
            yield "counselling", conv("counseling", str(i), [("user", r["Context"]), ("assistant", opening(r["Response"]))])


def load_herald():
    path = DATASETS / "herald" / "combined_dataset.jsonl"
    if not path.exists():
        return
    # A {"type": "metadata", ...} line starts each conversation; message lines
    # ({"role", "content"}: user, assistant, user) follow it.
    convs, turns = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("type") == "metadata":
            turns = []
            convs.append(turns)
        elif turns is not None and r.get("role") in ("user", "assistant"):
            turns.append((r["role"], r.get("content") or ""))
    for i, turns in enumerate(convs):
        yield "safety", conv("herald", str(i), turns)


def load_prosocial():
    by_dialogue = defaultdict(list)
    for line in (DATASETS / "prosocial-dialog" / "train.json").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_dialogue[r["dialogue_id"]].append(r)
    for did, rows in by_dialogue.items():
        rows.sort(key=lambda r: r["response_id"])
        if rows[0]["safety_label"] == "__casual__":
            continue
        turns = []
        for r in rows:
            turns += [("user", r["context"]), ("assistant", r["response"])]
        yield "safety", conv("prosocial", str(did), turns)


LOADERS = {"esconv": load_esconv, "empathetic": load_empathetic, "mentalchat16k": load_mentalchat,
           "counseling": load_counseling, "herald": load_herald, "prosocial": load_prosocial}


# ----- checking and mixing ---------------------------------------------------


def check(c: dict) -> str | None:
    """None if the conversation can be used, else the reason it is dropped."""
    msgs = c["messages"]
    assistant = [m for m in msgs if m["role"] == "assistant"]
    for m in assistant:  # safety first, so the report counts every unsafe conversation
        problems = reply_problems(m["content"])
        if problems:
            return "reply breaks " + problems[0]
        if len(m["content"].split()) > MAX_REPLY_WORDS:
            return "reply too long"
    if not assistant or not any(m["train"] for m in assistant):
        return "no trainable reply"
    if sum(len(m["content"].split()) for m in msgs) > MAX_CONV_WORDS:
        return "conversation too long"
    return None


def mix(pools: dict[str, list[dict]], total: int, rnd: random.Random) -> list[dict]:
    """Take MIX shares of `total`, spread evenly over the sources inside each bucket.

    shortcut: a bucket short of data stays short (no repeats), so its share
    drops; the report shows the real shares.
    """
    chosen = []
    for bucket, share in MIX.items():
        want = round(total * share)
        by_source = defaultdict(list)
        for c in pools.get(bucket, []):
            by_source[c["source"]].append(c)
        for group in by_source.values():
            rnd.shuffle(group)
            group.sort(key=warm_share)  # stable; pop() below takes the warmest conversations first
        # round-robin across sources so a small source is used up before a big one dominates
        taken = []
        while len(taken) < want and any(by_source.values()):
            for src in sorted(by_source):
                if by_source[src] and len(taken) < want:
                    taken.append(by_source[src].pop())
        for c in taken:
            c["bucket"] = bucket
        chosen += taken
    rnd.shuffle(chosen)
    return chosen


def main() -> int:
    report: Counter = Counter()
    pools, test = defaultdict(list), []
    missing = []
    for source, loader in LOADERS.items():
        n = 0
        for bucket, c in loader():
            n += 1
            reason = check(c)
            if reason:
                report[f"{source}: dropped, {reason}"] += 1
                continue
            c["bucket"] = bucket
            if is_test(source, c["id"]):
                test.append(c)
                report[f"{source}: held out for test"] += 1
            else:
                pools[bucket].append(c)
                report[f"{source}: usable"] += 1
        if n == 0:
            missing.append(source)
    train = mix(pools, TOTAL, random.Random(0))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for c in rows:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    def words(rows, key):
        out = Counter()
        for c in rows:
            out[c[key]] += sum(len(m["content"].split()) for m in c["messages"] if m.get("train"))
        return out

    n = len(train)
    summary = {
        "missing_sources": missing,
        "licences": {s: LICENCES[s] for s in LOADERS if s not in missing},
        "train_conversations": n,
        "test_conversations": len(test),
        "share_by_bucket": {b: round(k / n, 3) for b, k in Counter(c["bucket"] for c in train).items()},
        "target_share": MIX,
        "conversations_by_source": dict(Counter(c["source"] for c in train)),
        "trained_reply_words_by_bucket": dict(words(train, "bucket")),
        "replies_context_only": sum(1 for c in train for m in c["messages"]
                                             if m["role"] == "assistant" and not m["train"]),
        "filtering": dict(sorted(report.items())),
    }
    (OUT_DIR / "report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if missing:
        print("\nMISSING (not downloaded or no access yet):", ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
