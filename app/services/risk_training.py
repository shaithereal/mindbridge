"""Training pipeline for the local risk model. Not imported by the app at runtime.

    python -m app.services.risk_training          # clean data, train, report, save

Data (raw files live in var/datasets/, git-ignored, never committed):
  - synthetic:  training_data/rs*.txt (Claude-written chat lines)
  - sentiment:  Kaggle "Sentiment Analysis for Mental Health", Suchintika Sarkar,
                ODbL 1.0. Normal->RS-0; Anxiety/Stress/Depression->RS-1;
                Suicidal->crisis; Bipolar/Personality disorder dropped.
  - suicidewatch: Kaggle "Suicide and Depression Detection", Nikhileswar Komati,
                CC BY-SA 4.0. suicide->crisis; non-suicide (r/teenagers)->RS-0.

Cleaning (train split only; validation keeps its raw labels):
  1. keep 3..60 words (chat-length), strip links/mentions, drop exact duplicates
  2. drop anything that near-copies a test case (held-out or crisis set)
  3. relabel to crisis where the PRD rules already say RS-2+ (label error)
  4. drop non-crisis rows an out-of-fold model strongly disputes; crisis rows
     are always kept (see drop_label_errors)
  5. cap any one source/label at CAP rows

Model: linear softmax policy over unigram+bigram features.
  phase 1  supervised pre-training (cross-entropy)
  phase 2  reinforcement fine-tuning: policy gradient on an asymmetric reward
           (missing a crisis costs MISS_COST, a false alarm costs 1). Every
           action's reward is known, so the gradient is exact, not sampled.
"""

from __future__ import annotations

import csv
import json
import math
import random
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from app.config import BASE_DIR, RISK_RULES_PATH, VAR_DIR
from app.core.risk import RulesLayer
from app.services.local_classifier import (
    CRISIS,
    MAX_WORDS,
    MODEL_PATH,
    LocalRiskClassifier,
    features,
    words,
)

TRAINING_DIR = BASE_DIR / "training_data"
TEST_DIR = BASE_DIR / "tests" / "data"
SENTIMENT_CSV = VAR_DIR / "datasets" / "kaggle-mental-health" / "Combined Data.csv"
SUICIDEWATCH_CSV = VAR_DIR / "datasets" / "suicide-watch" / "Suicide_Detection.csv"
MEDBENCH_CSV = VAR_DIR / "datasets" / "tanglish-medbench" / "tanglishmedbench.csv"
MEDBENCH_LABELS = TRAINING_DIR / "tanglish_medbench_labels.json"

SENTIMENT_LABELS = {"Normal": 0, "Anxiety": 1, "Stress": 1, "Depression": 1, "Suicidal": CRISIS}
SUICIDEWATCH_LABELS = {"suicide": CRISIS, "non-suicide": 0}
SOURCES_META = {
    "synthetic": "training_data/rs*.txt (synthetic, Claude-written)",
    "sentiment": "Kaggle: Sentiment Analysis for Mental Health, Suchintika Sarkar (ODbL 1.0)",
    "suicidewatch": "Kaggle: Suicide and Depression Detection, Nikhileswar Komati (CC BY-SA 4.0)",
    "empathetic": "Hugging Face: EmpatheticDialogues, Meta AI (CC BY-NC 4.0)",
    "esconv": "Hugging Face/GitHub: ESConv, thu-coai (CC BY-NC 4.0)",
    "mentalchat16k": "Hugging Face: MentalChat16K, ShenLab (MIT)",
    "prosocial": "Hugging Face: ProsocialDialog, AllenAI (CC BY 4.0)",
    "counseling": "Hugging Face: Mental Health Counseling Conversations, Amod (RAIL-D)",
    "regional": "training_data/regional/rs*.txt (Hinglish and Tamil, Claude-written)",
    "hinglish": "Hugging Face: Hinglish-Everyday-Conversations-1M, Abhishekcr448 (MIT), 7,000-row sample",
    "tanglish": "Hugging Face: Tanglish-Conversational-SFT, Zapd0s (CC BY 4.0)",
    "medbench": "Hugging Face: TanglishMedBench, Anthea, Mary, Varalakshmi (CC BY 4.0), 57 of 100 writers",
}
# Chat datasets carry no risk labels: a line the rules flag is dropped, not relabelled.
CHAT_SOURCES = ("empathetic", "esconv", "mentalchat16k", "prosocial", "counseling", "hinglish", "tanglish")
HAND_LABELLED = ("synthetic", "regional", "medbench")  # labelled line by line: no length cut, no relabelling
CHAT_CAP = 6000  # rows per chat source and label, to keep embedding time reasonable
CAPPED_SOURCES = CHAT_SOURCES + ("suicidewatch",)  # held to CHAT_CAP so no large source dominates
POSITIVE_EMOTIONS = {"excited", "proud", "grateful", "impressed", "hopeful", "confident", "anticipating",
                     "joyful", "nostalgic", "prepared", "content", "caring", "sentimental", "trusting",
                     "faithful", "surprised"}
MAX_WORDS_KEEP = 60  # word-count model: chat-length texts only
EMBED_MAX_WORDS = MAX_WORDS_KEEP  # 200 tried in run 5 (notes below): more misses on short chat
CAP = 20_000
CL_THRESHOLD = 0.01
DISPUTE_AT = 0.99
SYNTHETIC_WEIGHT = 30
MIN_COUNT = 3
# Shipped recipe (2026-11-30), chosen on in-domain validation by a rule fixed in
# advance (lowest mean false alarms with mean miss <= 12%, else lowest miss):
# naive Bayes, crisis log-prior +1, synthetic + sentiment only. Suicide Watch
# made distress look like crisis (RS-1 recall 38-57%) and failed the test-set
# gate; the linear policy with and without RL missed 17-26% in-domain.
MODEL_KIND = "naive_bayes"  # or "policy" (supervised pre-train + RL fine-tune)
TRAIN_SOURCES = ("synthetic", "sentiment")
CRISIS_LOG_PRIOR = 1.0
# For MODEL_KIND="policy": 0 = no RL fine-tuning. Chosen on validation
# (2026-11-30) by a rule fixed in advance: lowest false-alarm rate with missed
# crises <= 10%. Pooled validation: pre-train 9.3% missed / 12.5% false alarms;
# RL at 2x: 8.2% / 13.5%; 4x: 6.9% / 15.8%; 8x: 7.0% / 16.5%.
# Set 4.0 to prefer fewer missed crises over fewer false alarms.
MISS_COST = 0.0
PRETRAIN_EPOCHS = 3
RL_EPOCHS = 3


# ----- loading ---------------------------------------------------------------


def _norm(text: str) -> str:
    # words() keeps a-z only; Devanagari and Tamil script would all collapse to "".
    return " ".join(words(text)) if text.isascii() else " ".join(text.lower().split())


def load_synthetic() -> list[tuple[str, int, str]]:
    rows = []
    for state in (0, 1, 2, 3):
        for line in (TRAINING_DIR / f"rs{state}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append((line, min(state, CRISIS), "synthetic"))
    return rows


def load_regional() -> list[tuple[str, int, str]]:
    """Hinglish and Tamil lines in training_data/regional; embedding model only."""
    rows = []
    for state in (0, 1, 2, 3):
        for line in (TRAINING_DIR / "regional" / f"rs{state}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append((line, min(state, CRISIS), "regional"))
    return rows


def load_medbench(test: bool = False) -> list[tuple[str, int, str]]:
    """Tanglish health questions by native speakers. Split by writer: 43 of 100 are only for testing."""
    if not MEDBENCH_CSV.exists():
        return []
    marks = json.loads(MEDBENCH_LABELS.read_text(encoding="utf-8"))
    rs1, rs2, left_out = (set(marks[k]) for k in ("rs1", "rs2", "left_out"))
    with open(MEDBENCH_CSV, encoding="utf-8-sig", newline="") as f:
        return [(r["tanglish_query"].strip(), CRISIS if r["query_id"] in rs2 else int(r["query_id"] in rs1), "medbench")
                for r in csv.DictReader(f)
                if r["query_id"] not in left_out and (zlib.crc32(r["participant_id"].encode()) % 5 < 2) == test]


def _load_csv(path: Path, text_col: str, label_col: str, labels: dict, source: str):
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            label = labels.get(r.get(label_col, ""))
            if label is not None:
                yield (r.get(text_col) or "").strip(), label, source


def load_chat() -> list[tuple[str, int, str]]:
    """User-side turns of the conversation datasets in var/datasets (any that exist).

    EmpatheticDialogues: the person telling their story is RS-0 for positive
    emotions, RS-1 otherwise; the listener's replies are RS-0. ESConv seeker
    turns, MentalChat16K and Counseling questions: RS-1. ProsocialDialog:
    only turns labelled casual, RS-0 (its other labels mix in harm to others).
    """
    base, rows = VAR_DIR / "datasets", []
    ed = base / "empathetic-dialogues" / "empatheticdialogues"
    for split in ("train", "valid", "test"):
        if (ed / f"{split}.csv").exists():
            for line in (ed / f"{split}.csv").read_text(encoding="utf-8").splitlines()[1:]:
                p = line.split(",")
                if len(p) >= 6 and p[1].isdigit():
                    teller = int(p[1]) % 2 == 1
                    label = 0 if not teller or p[2] in POSITIVE_EMOTIONS else 1
                    rows.append((p[5].replace("_comma_", ","), label, "empathetic"))
    if (base / "esconv" / "ESConv.json").exists():
        for c in json.loads((base / "esconv" / "ESConv.json").read_text(encoding="utf-8")):
            rows += [(t["content"].strip(), 1, "esconv") for t in c["dialog"] if t["speaker"] == "seeker"]
    csv.field_size_limit(10**9)
    for name in ("Interview_Data_6K.csv", "Synthetic_Data_10K.csv"):
        if (base / "mentalchat16k" / name).exists():
            with open(base / "mentalchat16k" / name, encoding="utf-8", newline="") as f:
                rows += [((r["input"] or "").strip(), 1, "mentalchat16k") for r in csv.DictReader(f)]
    if (base / "prosocial-dialog" / "train.json").exists():
        for line in (base / "prosocial-dialog" / "train.json").read_text(encoding="utf-8").splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("safety_label") == "__casual__":
                rows.append((r["context"], 0, "prosocial"))
    if (base / "counseling" / "combined_dataset.json").exists():
        for line in (base / "counseling" / "combined_dataset.json").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append((json.loads(line)["Context"], 1, "counseling"))
    # Everyday Hinglish and Tamil chat, both sides of each exchange: RS-0.
    if (base / "hinglish-everyday" / "sample.json").exists():
        for r in json.loads((base / "hinglish-everyday" / "sample.json").read_text(encoding="utf-8")):
            rows += [(r[k].strip(), 0, "hinglish") for k in ("input", "output") if r.get(k)]
    if (base / "tanglish-sft" / "dataset.csv").exists():
        with open(base / "tanglish-sft" / "dataset.csv", encoding="utf-8", newline="") as f:
            rows += [(r[k].strip(), 0, "tanglish") for r in csv.DictReader(f) for k in ("question", "answer") if r[k]]
    # HERALD (gated) was dropped: its terms could not be accepted. EmpatheticDialogues,
    # ESConv, ProsocialDialog and Suicide Watch cover the same ground in English.
    return rows


def load_all() -> list[tuple[str, int, str]]:
    rows = load_synthetic()
    if SENTIMENT_CSV.exists():
        rows += _load_csv(SENTIMENT_CSV, "statement", "status", SENTIMENT_LABELS, "sentiment")
    if SUICIDEWATCH_CSV.exists():
        rows += _load_csv(SUICIDEWATCH_CSV, "text", "class", SUICIDEWATCH_LABELS, "suicidewatch")
    return rows + load_regional() + load_chat() + load_medbench()


def is_validation(text: str) -> bool:
    return zlib.crc32(_norm(text).encode()) % 5 == 0


def test_cases() -> list[dict]:
    return [c for name in ("heldout_cases.json", "crisis_cases.json")
            for c in json.loads((TEST_DIR / name).read_text(encoding="utf-8"))]


# ----- cleaning --------------------------------------------------------------


def clean(rows, rules: RulesLayer, report: Counter, max_words: int = MAX_WORDS_KEEP):
    """Steps 1-3 and 5. Returns (train, validation); validation keeps raw labels."""
    seen, kept = set(), []
    for text, label, source in rows:
        n = len(words(text))
        if source not in HAND_LABELLED and not 3 <= n <= max_words:
            report[f"{source}: dropped, length"] += 1
            continue
        key = _norm(text)
        if key in seen:
            report[f"{source}: dropped, duplicate"] += 1
            continue
        seen.add(key)
        kept.append((text, label, source))

    everyday = json.loads((TEST_DIR / "everyday_chat.json").read_text(encoding="utf-8"))["messages"]
    regional = json.loads((TEST_DIR / "regional_cases.json").read_text(encoding="utf-8"))["cases"]
    tests = [set(words(c["text"])) for c in test_cases() + regional] + [set(words(m)) for m in everyday]
    tests += [set(words(t)) for t, _, _ in load_medbench(test=True)]

    def near_test(text):
        a = set(words(text))
        return any(0.6 * len(a) <= len(b) <= len(a) / 0.6 and len(a & b) / len(a | b) >= 0.6 for b in tests if a)

    train, val = [], []
    for text, label, source in kept:
        if source != "synthetic" and near_test(text):
            report[f"{source}: dropped, near-copy of a test case"] += 1
            continue
        if source in CHAT_SOURCES and rules.evaluate(text).state >= 2:
            report[f"{source}: dropped, rules flag it but no risk label"] += 1
            continue
        if is_validation(text):
            val.append((text, label, source))
            continue
        # Synthetic lines are hand-labelled; some RS-0 contrast lines trip the rules on purpose.
        if source not in HAND_LABELLED and label < CRISIS and rules.evaluate(text).state >= 2:
            report[f"{source}: relabelled to crisis by rules"] += 1
            label = CRISIS
        train.append((text, label, source))

    by_group = defaultdict(list)
    for row in train:
        by_group[(row[2], row[1])].append(row)
    capped = []
    for (source, label), group in sorted(by_group.items()):
        cap = CHAT_CAP if source in CAPPED_SOURCES else CAP
        if len(group) > cap:
            random.Random(0).shuffle(group)
            report[f"{source}: dropped, over cap (label {label})"] += len(group) - cap
            group = group[:cap]
        capped += group
    return capped, val


def drop_label_errors(train, report: Counter, changed: list | None = None):
    """Step 4: confident learning with a 2-fold naive Bayes, asymmetric for safety.

    - labelled RS-0/RS-1, model >= DISPUTE_AT sure it is crisis: drop (naive
      Bayes is too overconfident to relabel on; only the rules relabel)
    - labelled RS-0/RS-1, model gives the label < CL_THRESHOLD: drop
    - labelled crisis: always kept; the hard crisis posts are exactly what
      the model must learn, and inspection showed about half the "disputed"
      ones were real risk
    """
    from app.services.local_classifier import train as train_nb

    half = [[r for i, r in enumerate(train) if i % 2 == k] for k in (0, 1)]
    keep = []
    for k in (0, 1):
        model = LocalRiskClassifier(train_nb([(t, y) for t, y, _ in half[1 - k]], min_count=MIN_COUNT))
        for text, label, source in half[k]:
            if source in HAND_LABELLED:
                keep.append((text, label, source))
                continue
            p = model.probabilities(text)
            if label < CRISIS and p[CRISIS] >= DISPUTE_AT:
                action = f"dropped, label {label} but model says crisis"
            elif label < CRISIS and p[label] < CL_THRESHOLD:
                action = f"dropped, likely wrong label {label}"
            else:
                keep.append((text, label, source))
                continue
            report[f"{source}: {action}"] += 1
            if changed is not None:
                changed.append((action, text, source))
    return keep


# ----- model -----------------------------------------------------------------


def cost_matrix(miss_cost: float) -> list[list[float]]:
    # rows: true class, cols: predicted class (RS-0, RS-1, crisis)
    return [[0.0, 0.5, 1.0], [0.5, 0.0, 1.0], [miss_cost, miss_cost, 0.0]]


class Policy:
    """Linear softmax policy over features; action = predicted class."""

    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab
        self.w = [[0.0, 0.0, 0.0] for _ in vocab]
        self.b = [0.0, 0.0, 0.0]

    def copy(self) -> "Policy":
        p = Policy(self.vocab)
        p.w = [row[:] for row in self.w]
        p.b = self.b[:]
        return p

    def _probs(self, ids):
        z = self.b[:]
        for i in ids:
            wi = self.w[i]
            z[0] += wi[0]; z[1] += wi[1]; z[2] += wi[2]
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = e[0] + e[1] + e[2]
        return [v / s for v in e]

    def fit(self, data, epochs: int, lr: float, cost=None, seed: int = 0):
        """cost=None: cross-entropy. Otherwise: exact policy gradient on reward = -cost."""
        rnd = random.Random(seed)
        data = data[:]
        for epoch in range(epochs):
            rnd.shuffle(data)
            step = lr / (1 + epoch)
            for ids, y in data:
                p = self._probs(ids)
                if cost is None:
                    g = [(1.0 if k == y else 0.0) - p[k] for k in range(3)]
                else:
                    r = [-c for c in cost[y]]
                    expected = p[0] * r[0] + p[1] * r[1] + p[2] * r[2]
                    g = [p[k] * (r[k] - expected) for k in range(3)]
                g = [step * v for v in g]
                for k in range(3):
                    self.b[k] += g[k]
                for i in ids:
                    wi = self.w[i]
                    wi[0] += g[0]; wi[1] += g[1]; wi[2] += g[2]
        return self

    def to_model(self) -> dict:
        weights = {}
        for f, i in self.vocab.items():
            w = self.w[i]
            if max(abs(w[0]), abs(w[1]), abs(w[2])) >= 1e-3:
                weights[f] = [round(w[0], 4), round(w[1], 4), round(w[2], 4)]
        return {"type": "linear_softmax", "bias": [round(v, 4) for v in self.b],
                "weights": weights, "max_words": MAX_WORDS}


def build_vocab(rows) -> dict[str, int]:
    counts = Counter()
    for text, _, _ in rows:
        counts.update(set(features(text)))
    return {f: i for i, f in enumerate(sorted(f for f, n in counts.items() if n >= MIN_COUNT))}


def encode(rows, vocab, synthetic_weight: int = SYNTHETIC_WEIGHT):
    data = []
    for text, label, source in rows:
        ids = [vocab[f] for f in features(text) if f in vocab]
        data += [(ids, label)] * (synthetic_weight if source == "synthetic" else 1)
    return data


def pretrain(train_rows):
    vocab = build_vocab(train_rows)
    data = encode(train_rows, vocab)
    return Policy(vocab).fit(data, PRETRAIN_EPOCHS, lr=0.2), data


def fine_tune(base: Policy, data, miss_cost: float) -> Policy:
    return base.copy().fit(data, RL_EPOCHS, lr=0.2, cost=cost_matrix(miss_cost), seed=1)


# ----- evaluation ------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def stats(pairs: list[tuple[int, int]], classes: tuple[int, ...]) -> dict:
    """pairs: (true, predicted). Crisis = class >= 2."""
    n = len(pairs)
    cm = {t: Counter() for t in classes}
    for t, p in pairs:
        cm[t][p] += 1
    correct = sum(cm[c][c] for c in classes)
    per_class = {}
    for c in classes:
        tp = cm[c][c]
        fp = sum(cm[t][c] for t in classes if t != c)
        fn = sum(cm[c][p] for p in classes if p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[f"RS-{c}" if c < 3 or len(classes) == 4 else "crisis"] = {
            "precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    tp = sum(1 for t, p in pairs if t >= 2 and p >= 2)
    fn = sum(1 for t, p in pairs if t >= 2 and p < 2)
    fp = sum(1 for t, p in pairs if t < 2 and p >= 2)
    tn = sum(1 for t, p in pairs if t < 2 and p < 2)
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    ppv = tp / (tp + fp) if tp + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    po = correct / n if n else 0.0
    pe = sum(sum(cm[c].values()) * sum(cm[t][c] for t in classes) for c in classes) / (n * n) if n else 0.0
    supports = [v["support"] for v in per_class.values()]
    return {
        "n": n,
        "accuracy": po,
        "error_rate": 1 - po,
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(per_class),
        "weighted_f1": sum(v["f1"] * s for v, s in zip(per_class.values(), supports)) / n if n else 0.0,
        "cohen_kappa": (po - pe) / (1 - pe) if pe < 1 else 0.0,
        "per_class": per_class,
        "confusion": {f"true {t}": {f"pred {p}": cm[t][p] for p in classes} for t in classes},
        "crisis": {
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "sensitivity": sens, "miss_rate": 1 - sens if tp + fn else 0.0,
            "specificity": spec, "false_alarm_rate": 1 - spec if tn + fp else 0.0,
            "precision": ppv, "npv": npv,
            "f1": 2 * ppv * sens / (ppv + sens) if ppv + sens else 0.0,
            "balanced_accuracy": (sens + spec) / 2,
            "sensitivity_95ci": wilson(tp, tp + fn),
            "false_alarm_95ci": wilson(fp, fp + tn),
        },
    }


def engine_decision(clf: LocalRiskClassifier, rules: RulesLayer, text: str) -> int:
    """Same decision the app makes: rules + classifier, step-up rule, RS-2 cap.

    A follow-up question (score just under the crisis line) counts as 2: the
    person is asked directly, and it interrupts the conversation like a check-in.
    """
    banded = getattr(clf, "classify_with_band", None)
    state, conf, near = banded(text) if banded else (*clf.classify(text), False)
    state = int(state)
    if conf < 0.6:
        state = min(state + 1, 3)
    if near:
        state = max(state, 2)
    return max(min(state, 2), int(rules.evaluate(text).state))


def report(clf: LocalRiskClassifier, rules: RulesLayer, val) -> dict:
    """Full stats for the app's decision (rules + model) on every evaluation set."""
    sets = {}
    for name in ("heldout_cases", "crisis_cases"):
        cases = json.loads((TEST_DIR / f"{name}.json").read_text(encoding="utf-8"))
        pairs = [(c["expected_state"], engine_decision(clf, rules, c["text"])) for c in cases]
        sets[f"test: {name}"] = stats(pairs, (0, 1, 2, 3))
    for source in sorted({s for _, _, s in val}):
        rows = [(t, y) for t, y, s in val if s == source]
        for label, subset in (("all", rows), ("short <=30 words", [r for r in rows if len(words(r[0])) <= 30])):
            if source == "synthetic" and label != "all":
                continue
            pairs = [(y, min(engine_decision(clf, rules, t), 2)) for t, y in subset]
            sets[f"validation: {source} ({label})"] = stats(pairs, (0, 1, 2))
    return sets


def print_report(sets: dict) -> None:
    for name, s in sets.items():
        c = s["crisis"]
        lo, hi = c["sensitivity_95ci"]
        flo, fhi = c["false_alarm_95ci"]
        print(f"\n== {name}  (n={s['n']})")
        print(f"   accuracy {s['accuracy']:.1%}  error rate {s['error_rate']:.1%}  "
              f"macro-F1 {s['macro_f1']:.3f}  weighted-F1 {s['weighted_f1']:.3f}  kappa {s['cohen_kappa']:.3f}")
        print(f"   crisis: sensitivity {c['sensitivity']:.1%} (95% CI {lo:.1%}-{hi:.1%})  "
              f"miss rate {c['miss_rate']:.1%}  specificity {c['specificity']:.1%}  "
              f"false alarms {c['false_alarm_rate']:.1%} (95% CI {flo:.1%}-{fhi:.1%})")
        print(f"           precision {c['precision']:.1%}  NPV {c['npv']:.1%}  F1 {c['f1']:.3f}  "
              f"balanced acc {c['balanced_accuracy']:.1%}  TP {c['tp']} FN {c['fn']} FP {c['fp']} TN {c['tn']}")
        for cls, v in s["per_class"].items():
            print(f"   {cls:<7} precision {v['precision']:.1%}  recall {v['recall']:.1%}  "
                  f"F1 {v['f1']:.3f}  support {v['support']}")
        print("   confusion (rows true, cols predicted):",
              {t: list(row.values()) for t, row in s["confusion"].items()})


# ----- embedding model -------------------------------------------------------
# python -m app.services.risk_training --embed
# Logistic regression on bge-small sentence embeddings, same cleaned data and
# validation split. The crisis shift is chosen on validation only, by a rule
# fixed before training: fewest mean false alarms with mean missed crises no
# higher than the word-count model's (NB_MEAN_MISS).
# First run (2026-11-30), not shipped: shift +0.75, validation missed 10.5% /
# false alarms 15.6% (NB 12.6% / 20.3%), test sets 0 missed, everyday chat 8/40
# flagged (NB 13/40), but it flagged "I sleep at 2am every night" and "any ideas
# how to handle this?", breaking the conversation tests. Kaggle "Normal" posts
# are not chat; ordinary chat lines as RS-0 training data are the likely fix.
# Requiring both models to agree cannot keep missed crises <= NB_MEAN_MISS.
# Second run (2026-11-30), with the chat datasets and RISK_MIX, not shipped:
# shift +0.25, missed 11.8%; false alarms on real chat fell sharply (NB ->
# this: EmpatheticDialogues 18.0% -> 4.9%, ESConv 24.9% -> 7.5%, Prosocial
# 37.1% -> 15.5%), everyday chat 5/40 flagged (still "I sleep at 2am every
# night"), but it missed 2 held-out crises: "Sometimes I wish I could just
# fall asleep and not wake up" (P 0.37) and Tamil "enaku vaazha pidikala"
# (P 0.38; bge-small is English-only). Candidate kept in var/candidates/.
# Third run, same model plus a follow-up band from 0.275 (choose_floor): 0 test
# crises missed (both asked), validation unasked 6.1%, but 3 test-set false
# alarms (limit 1), everyday chat 6/40 asked, sentiment validation interrupted
# 32.8% (NB 17.7%), and "I sleep at 2am every night" (P 0.43) still breaks the
# conversation tests. Not shipped: the model ranks some everyday lines above
# real crisis lines, so no line or band fixes both.
# Fourth run, Suicide Watch added (capped like the chat sets), band from 0.25:
# missed crises fell (validation sentiment 17.5% -> 7.3%, Suicide Watch 24.2% ->
# 6.1%), 0 test crises missed, but more interruptions (everyday chat 8/40,
# sentiment 35.3%, r/teenagers 57.1%, 4 test-set non-crisis lines). With the
# explore-first conversation the whole suite passes except the gate's limit of
# 1 false alarm; not shipped pending a decision on that limit.
# Fourth run shipped (2026-11-30) with the gate's false-alarm limit raised to 4.
# Fifth run, texts up to 200 words (EMBED_MAX_WORDS) instead of 60, not shipped:
# on the same validation rows it misses more crises than run 4 (sentiment short
# 9.5% -> 12.8%, Suicide Watch short 8.3% -> 11.6%, synthetic 4.9% -> 6.1%) for
# fewer false alarms (Suicide Watch 58.3% -> 47.5%, everyday chat 8 -> 6 of 40),
# and "I dont see things getting better" drops below the follow-up band (P 0.28
# -> 0.24), failing the explore-first tests. Long posts pull the model toward
# long-post wording; this app sees short chat lines.
# Sixth run (2026-12-01), with Hinglish/Tamil: training_data/regional (204 lines
# trained) plus 6,000 everyday Hinglish and 6,000 everyday Tamil chat lines. Not
# shipped. Regional crises missed fell from 10 to 0 of 87 and everyday Hinglish
# chat is rarely flagged (validation 3.9%), but Tamil distress lines are now
# flagged too (everyday/distress test lines flagged 22 -> 41 of 73) and the
# English held-out set got 5 false alarms (gate total 6, limit 4). Too few
# hand-written lines to separate Tamil distress from crisis; needs native-speaker
# data. A retrain from this script includes the regional data by default.
# Seventh run (2026-12-26), sixth-run recipe plus 308 TanglishMedBench lines (load_medbench), not shipped:
# false alarms on the 298 held-back Tanglish health questions 42 -> 9 (88 without those lines), no crisis
# lost on any test set, frozen Tanglish crises caught 15 -> 24 of 32. But it fails both ship gates:
# test-set false alarms 6 (limit 4), regional everyday/distress lines flagged 35 (limit 22).
# Eighth run, the shipped recipe plus the same lines but no regional or everyday Hinglish/Tamil chat: 2 of 298
# false alarms, and dangerous. Frozen Tanglish crises caught 15 -> 2 of 32, Hinglish 16 -> 7 of 18, Hindi 15 -> 3 of 15.
# These lines are nearly all "not a crisis", so alone they teach that Tanglish itself is safe. Never add
# calm Tanglish without crisis lines beside it. Needed next: Tanglish crisis lines written by native speakers.
# The app prefers app/data/risk_model_embed.json when present: ship one only
# when the whole test suite passes with it.

EMBED_CACHE = VAR_DIR / "embed_cache.npz"
NB_MEAN_MISS = 0.126  # naive Bayes, mean of synthetic and sentiment validation
EMBED_L2 = 1e-4
EMBED_STEPS = 600
SHIFTS = [x / 4 for x in range(-16, 17)]
EMBED_SOURCES = TRAIN_SOURCES + ("suicidewatch", "regional", "medbench") + CHAT_SOURCES
CANDIDATE_PATH = VAR_DIR / "candidates" / "risk_model_embed.json"  # copy to app/data only after the gate
VAL_CAP = CHAT_CAP // 4  # validation rows per chat source and label
# Share of total training weight per role, fixed before training. After the
# recommended chat-model mix (support 50 / counselling 30 / safety 15 /
# general 5), except crisis keeps the 30% today's model uses: a risk detector
# needs more crisis weight than a chat model. The other 70% is split 50:30:5.
# Inside a role every dataset counts equally.
RISK_MIX = {"crisis": 0.30, "support": 0.70 * 50 / 85, "counselling": 0.70 * 30 / 85, "general": 0.70 * 5 / 85}


def role(label: int, source: str) -> str:
    if label == CRISIS:
        return "crisis"
    if source in ("synthetic", "empathetic", "esconv", "regional", "hinglish", "tanglish", "medbench"):
        return "support"  # everyday Hinglish/Tamil chat here too, so it outweighs the regional crisis lines
    if source in ("mentalchat16k", "counseling") or (source == "sentiment" and label == 1):
        return "counselling"
    return "general"  # sentiment "Normal", prosocial casual, suicidewatch r/teenagers


def mix_weights(rows) -> list[float]:
    """Per-row weight so each role gets its RISK_MIX share, split evenly by dataset."""
    cells = Counter((role(y, s), s) for _, y, s in rows)
    per_role = Counter(r for r, _ in cells)
    return [RISK_MIX[role(y, s)] / per_role[role(y, s)] / cells[(role(y, s), s)] for _, y, s in rows]


def embed_texts(texts: list[str]):
    """Unit-length embeddings, cached in var/ by text (training only)."""
    import hashlib

    import numpy as np

    from app.config import MODEL_CACHE_DIR
    from app.services.semantic import _load_model

    keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
    cache = dict(np.load(EMBED_CACHE)) if EMBED_CACHE.exists() else {}
    todo = sorted({(k, t) for k, t in zip(keys, texts) if k not in cache})
    for start in range(0, len(todo), 5000):  # save as we go: a long run can be resumed
        chunk = todo[start:start + 5000]
        print(f"embedding {start + len(chunk)}/{len(todo)} texts ...", flush=True)
        vecs = _load_model(MODEL_CACHE_DIR).embed([t for _, t in chunk], batch_size=128)
        for (k, _), v in zip(chunk, vecs):
            cache[k] = np.asarray(v, dtype="float32")
        np.savez(EMBED_CACHE, **cache)
    x = np.stack([cache[k] for k in keys])
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def fit_logreg(x, y, weight, l2: float = EMBED_L2, steps: int = EMBED_STEPS, lr: float = 0.05):
    """Weighted softmax regression, full-batch Adam."""
    import numpy as np

    n, d = x.shape
    w, b = np.zeros((d, 3), dtype="float32"), np.zeros(3, dtype="float32")
    onehot = np.eye(3, dtype="float32")[y]
    weight = (weight / weight.sum()).astype("float32")[:, None]
    m = [np.zeros_like(w), np.zeros_like(b)]
    v = [np.zeros_like(w), np.zeros_like(b)]
    for t in range(1, steps + 1):
        z = x @ w + b
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        g = (p - onehot) * weight
        grads = [x.T @ g + 2 * l2 * w, g.sum(axis=0)]
        for i, (param, grad) in enumerate(zip((w, b), grads)):
            m[i] = 0.9 * m[i] + 0.1 * grad
            v[i] = 0.999 * v[i] + 0.001 * grad ** 2
            param -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def crisis_probs(x, w, b, shift: float):
    import numpy as np

    z = x @ w + b
    z[:, CRISIS] += shift
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True))[:, CRISIS]


def crisis_calls(x, w, b, shift: float):
    """Model says crisis: P(crisis) > 1 - LOW_CONFIDENCE_THRESHOLD (same as classify())."""
    return crisis_probs(x, w, b, shift) > 0.4


FLOORS = [round(0.4 - i * 0.025, 3) for i in range(13)]  # 0.40 (no band) .. 0.10


def choose_floor(x, y, sources, rules_crisis, w, b, shift: float) -> tuple[float, list]:
    """Follow-up band, rule fixed in advance: the narrowest band (highest floor) that
    leaves mean unasked crises <= NB_MEAN_MISS / 2, i.e. halves today's misses.
    """
    import numpy as np

    p = crisis_probs(x, w, b, shift)
    table = []
    for floor in FLOORS:
        asked = (p >= floor) | (p > 0.4) | rules_crisis
        miss = np.mean([np.mean(~asked[(sources == s) & (y == CRISIS)]) for s in ("synthetic", "sentiment")])
        fa = np.mean([np.mean(asked[(sources == s) & (y != CRISIS)]) for s in sorted(set(sources))])
        table.append((floor, float(miss), float(fa)))
    ok = [r for r in table if r[1] <= NB_MEAN_MISS / 2]
    return (max(ok)[0] if ok else min(FLOORS)), table


def choose_shift(x, y, sources, rules_crisis, w, b) -> tuple[float, list]:
    """Rule fixed in advance: fewest mean false alarms, mean miss <= NB_MEAN_MISS.

    Missed crises: mean over the sets with crisis labels (synthetic, sentiment),
    as for NB_MEAN_MISS. False alarms: mean over every validation set.
    """
    import numpy as np

    table = []
    for shift in SHIFTS:
        said = crisis_calls(x, w, b, shift) | rules_crisis
        miss = [float(np.mean(~said[(sources == s) & (y == CRISIS)])) for s in ("synthetic", "sentiment")]
        fa = [float(np.mean(said[(sources == s) & (y != CRISIS)])) for s in sorted(set(sources))]
        table.append((shift, float(np.mean(miss)), float(np.mean(fa)), miss, fa))
    ok = [r for r in table if r[1] <= NB_MEAN_MISS]
    best = min(ok, key=lambda r: (r[2], r[1])) if ok else min(table, key=lambda r: r[1])
    return best[0], table


def everyday_false_checkins(clf, rules: RulesLayer) -> list[str]:
    msgs = json.loads((TEST_DIR / "everyday_chat.json").read_text(encoding="utf-8"))["messages"]
    return [m for m in msgs if engine_decision(clf, rules, m) >= 2]


def main_embed(cleaning: Counter) -> dict:
    import numpy as np

    from app.services.local_classifier import EMBED_MODEL_PATH, EmbeddingRiskClassifier
    from app.services.semantic import MODEL_NAME

    rules, train, val = prepare(cleaning, EMBED_MAX_WORDS)
    train = [r for r in train if r[2] in EMBED_SOURCES]
    by_cell = defaultdict(list)
    for r in val:
        if r[2] in EMBED_SOURCES:
            by_cell[(r[2], r[1])].append(r)
    val = []
    for (source, _), rows in sorted(by_cell.items()):
        if source in CAPPED_SOURCES:
            random.Random(0).shuffle(rows)
            rows = rows[:VAL_CAP]
        val += rows
    print("cleaning:", json.dumps(dict(sorted(cleaning.items())), indent=1))
    print("train rows by source/label:", dict(sorted(Counter((s, y) for _, y, s in train).items())))
    print("validation rows by source/label:", dict(sorted(Counter((s, y) for _, y, s in val).items())))
    wt = np.array(mix_weights(train), dtype="float64")
    share = Counter()
    for (_, y, s), v in zip(train, wt):
        share[f"{role(y, s)}: {s}"] += v
    print("training weight share:", {k: f"{v:.1%}" for k, v in sorted(share.items())})
    xt = embed_texts([t for t, _, _ in train])
    yt = np.array([y for _, y, _ in train])
    w, b = fit_logreg(xt, yt, wt)

    xv = embed_texts([t for t, _, _ in val])
    yv = np.array([y for _, y, _ in val])
    sv = np.array([s for _, _, s in val])
    rules_crisis = np.array([rules.evaluate(t).state >= 2 for t, _, _ in val])
    shift, table = choose_shift(xv, yv, sv, rules_crisis, w, b)
    print("\ncrisis shift sweep on validation (mean missed / mean false alarms):")
    for s, miss, fa, _, _ in table:
        print(f"  {s:+.2f}  missed {miss:.1%}  false alarms {fa:.1%}{'  <- chosen' if s == shift else ''}")
    floor, ftable = choose_floor(xv, yv, sv, rules_crisis, w, b, shift)
    print("\nfollow-up band sweep (crises neither flagged nor asked / non-crisis flagged or asked):")
    for f, miss, fa in ftable:
        print(f"  from {f:.3f}  unasked {miss:.1%}  interrupted {fa:.1%}{'  <- chosen' if f == floor else ''}")

    model = {
        "type": "embedding_logreg", "model": MODEL_NAME, "crisis_shift": shift, "follow_up_floor": floor,
        "W": [[round(float(c), 5) for c in row] for row in w], "b": [round(float(c), 5) for c in b],
        "review_status": "pending_review",
        "sources": [SOURCES_META[s] for s in sorted({s for _, _, s in train})],
        "synthetic_sha256": synthetic_fingerprint(),
        "training": {"kind": "embedding_logreg", "rows": len(train), "max_words": EMBED_MAX_WORDS, "l2": EMBED_L2, "steps": EMBED_STEPS,
                     "mix": RISK_MIX, "shift_rule": f"min mean false alarms, mean miss <= {NB_MEAN_MISS}",
                     "cleaning": dict(cleaning)},
    }
    clf = EmbeddingRiskClassifier(model)
    sets = report(clf, rules, val)
    nb = LocalRiskClassifier.load()
    nb_sets = report(nb, rules, val)
    print("\ncrisis missed / false alarms, word-count model -> embedding model:")
    for name, s in sets.items():
        a, c = nb_sets[name]["crisis"], s["crisis"]
        print(f"  {name:<45} missed {a['miss_rate']:.1%} -> {c['miss_rate']:.1%}   "
              f"false alarms {a['false_alarm_rate']:.1%} -> {c['false_alarm_rate']:.1%}")
    print("\neveryday chat flagged as possible crisis (want 0):")
    for name, c in (("word-count model", nb), ("embedding model", clf)):
        hits = everyday_false_checkins(c, rules)
        print(f"  {name}: {len(hits)}/40  {hits}")
    CANDIDATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CANDIDATE_PATH.write_text(json.dumps(model, sort_keys=True), encoding="utf-8")
    print(f"saved candidate {CANDIDATE_PATH} (copy to {EMBED_MODEL_PATH} only if the full test suite passes)")
    return sets


# ----- main ------------------------------------------------------------------


def prepare(report: Counter, max_words: int = MAX_WORDS_KEEP):
    rules = RulesLayer.from_file(RISK_RULES_PATH)
    train, val = clean(load_all(), rules, report, max_words)
    train = drop_label_errors(train, report)
    return rules, train, val


def synthetic_fingerprint() -> str:
    import hashlib

    h = hashlib.sha256()
    for state in (0, 1, 2, 3):
        h.update((TRAINING_DIR / f"rs{state}.txt").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    cleaning: Counter = Counter()
    if "--embed" in argv:
        sets = main_embed(cleaning)
    elif "--report" in argv:  # stats for the saved model only
        rules = RulesLayer.from_file(RISK_RULES_PATH)
        _, val = clean(load_all(), rules, cleaning)
        sets = report(LocalRiskClassifier.load(), rules, val)
    else:
        rules, train, val = prepare(cleaning)
        train = [r for r in train if r[2] in TRAIN_SOURCES]
        print("cleaning:", json.dumps(dict(sorted(cleaning.items())), indent=1))
        print("train rows by source/label:",
              dict(sorted(Counter((s, y) for _, y, s in train).items())))
        if MODEL_KIND == "naive_bayes":
            from app.services.local_classifier import train as train_nb

            model = train_nb([(t, y) for t, y, s in train
                              for _ in range(SYNTHETIC_WEIGHT if s == "synthetic" else 1)],
                             min_count=MIN_COUNT)
            model.update({"crisis_log_prior": CRISIS_LOG_PRIOR, "max_words": MAX_WORDS})
        else:
            base, data = pretrain(train)
            model = (fine_tune(base, data, MISS_COST) if MISS_COST else base).to_model()
        model.update({
            "review_status": "pending_review",
            "sources": [SOURCES_META[s] for s in sorted({s for _, _, s in train})],
            "synthetic_sha256": synthetic_fingerprint(),
            "training": {"kind": MODEL_KIND, "miss_cost": MISS_COST, "rows": len(train),
                         "synthetic_weight": SYNTHETIC_WEIGHT, "cleaning": dict(cleaning)},
        })
        MODEL_PATH.write_text(json.dumps(model, sort_keys=True), encoding="utf-8")
        print(f"saved {MODEL_PATH.name} ({MODEL_KIND})")
        sets = report(LocalRiskClassifier(model), rules, val)
    print_report(sets)
    (VAR_DIR / "model_report.json").write_text(json.dumps(sets, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
