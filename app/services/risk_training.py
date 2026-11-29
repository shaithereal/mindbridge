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
import re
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

SENTIMENT_LABELS = {"Normal": 0, "Anxiety": 1, "Stress": 1, "Depression": 1, "Suicidal": CRISIS}
SUICIDEWATCH_LABELS = {"suicide": CRISIS, "non-suicide": 0}
SOURCES_META = {
    "synthetic": "training_data/rs*.txt (synthetic, Claude-written)",
    "sentiment": "Kaggle: Sentiment Analysis for Mental Health, Suchintika Sarkar (ODbL 1.0)",
    "suicidewatch": "Kaggle: Suicide and Depression Detection, Nikhileswar Komati (CC BY-SA 4.0)",
}
MAX_WORDS_KEEP = 60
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
    return " ".join(words(text))


def load_synthetic() -> list[tuple[str, int, str]]:
    rows = []
    for state in (0, 1, 2, 3):
        for line in (TRAINING_DIR / f"rs{state}.txt").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                rows.append((line, min(state, CRISIS), "synthetic"))
    return rows


def _load_csv(path: Path, text_col: str, label_col: str, labels: dict, source: str):
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            label = labels.get(r.get(label_col, ""))
            if label is not None:
                yield (r.get(text_col) or "").strip(), label, source


def load_all() -> list[tuple[str, int, str]]:
    rows = load_synthetic()
    if SENTIMENT_CSV.exists():
        rows += _load_csv(SENTIMENT_CSV, "statement", "status", SENTIMENT_LABELS, "sentiment")
    if SUICIDEWATCH_CSV.exists():
        rows += _load_csv(SUICIDEWATCH_CSV, "text", "class", SUICIDEWATCH_LABELS, "suicidewatch")
    return rows


def is_validation(text: str) -> bool:
    return zlib.crc32(_norm(text).encode()) % 5 == 0


def test_cases() -> list[dict]:
    return [c for name in ("heldout_cases.json", "crisis_cases.json")
            for c in json.loads((TEST_DIR / name).read_text(encoding="utf-8"))]


# ----- cleaning --------------------------------------------------------------


def clean(rows, rules: RulesLayer, report: Counter):
    """Steps 1-3 and 5. Returns (train, validation); validation keeps raw labels."""
    seen, kept = set(), []
    for text, label, source in rows:
        n = len(words(text))
        if source != "synthetic" and not 3 <= n <= MAX_WORDS_KEEP:
            report[f"{source}: dropped, length"] += 1
            continue
        key = _norm(text)
        if key in seen:
            report[f"{source}: dropped, duplicate"] += 1
            continue
        seen.add(key)
        kept.append((text, label, source))

    tests = [set(words(c["text"])) for c in test_cases()]

    def near_test(text):
        a = set(words(text))
        return any(a and len(a & b) / len(a | b) >= 0.6 for b in tests)

    train, val = [], []
    for text, label, source in kept:
        if source != "synthetic" and near_test(text):
            report[f"{source}: dropped, near-copy of a test case"] += 1
            continue
        if is_validation(text):
            val.append((text, label, source))
            continue
        # Synthetic lines are hand-labelled; some RS-0 contrast lines trip the rules on purpose.
        if source != "synthetic" and label < CRISIS and rules.evaluate(text).state >= 2:
            report[f"{source}: relabelled to crisis by rules"] += 1
            label = CRISIS
        train.append((text, label, source))

    by_group = defaultdict(list)
    for row in train:
        by_group[(row[2], row[1])].append(row)
    capped = []
    for (source, label), group in sorted(by_group.items()):
        if len(group) > CAP:
            random.Random(0).shuffle(group)
            report[f"{source}: dropped, over cap (label {label})"] += len(group) - CAP
            group = group[:CAP]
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
            if source == "synthetic":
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
    """Same decision the app makes: rules + classifier, step-up rule, RS-2 cap."""
    state, conf = clf.classify(text)
    state = int(state)
    if conf < 0.6:
        state = min(state + 1, 3)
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


# ----- main ------------------------------------------------------------------


def prepare(report: Counter):
    rules = RulesLayer.from_file(RISK_RULES_PATH)
    train, val = clean(load_all(), rules, report)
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
    if "--report" in argv:  # stats for the saved model only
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
