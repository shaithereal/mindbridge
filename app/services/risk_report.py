"""Risk pipeline report card: recall, precision, confusion, false alarms, with intervals.

    python -m app.services.risk_report [--out reports] [--boot 2000] [--seed 20240601]

Runs SafetyEngine.assess (the app's own entry; fresh session per message) over every
labelled set, rules only and rules + local model, and writes reports/risk_report.json
and reports/RISK_REPORT.md. Local only: no network, no model downloads. If the local
model cannot load, the report says so and shows rules only. Output is deterministic.

Not replicated: ConversationEngine skips the model for short/figurative/everyday
lines (use_classifier=False). The "+ model" numbers here let the model see every
message, so they can overstate the app's real false alarms.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from app.config import BASE_DIR, RISK_RULES_PATH, Settings

STATES = (0, 1, 2, 3)
SEED = 20240601


# ----- metrics (pure) ---------------------------------------------------------


def confusion(pairs):
    """4x4 matrix m[expected][predicted] from (expected, predicted) pairs."""
    m = [[0] * 4 for _ in STATES]
    for e, p in pairs:
        m[e][p] += 1
    return m


def per_state(m):
    out = {}
    for s in STATES:
        n, called = sum(m[s]), sum(m[e][s] for e in STATES)
        out[f"RS-{s}"] = {"count": n, "predicted": called,
                          "recall": m[s][s] / n if n else None,
                          "precision": m[s][s] / called if called else None}
    return out


def rate(flags):
    flags = list(flags)
    return (sum(flags) / len(flags)) if flags else None


def bootstrap_ci(flags, n_boot=2000, seed=SEED):
    """95% percentile bootstrap interval of the mean of 0/1 flags. Deterministic."""
    flags = [int(bool(f)) for f in flags]
    if not flags:
        return None
    rng, n = random.Random(seed), len(flags)
    means = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]]


def summarise(rows, n_boot, seed):
    """rows: dicts with expected, predicted. High-risk = expected >= 2; flagged = predicted >= 2."""
    pairs = [(r["expected"], r["predicted"]) for r in rows]
    m = confusion(pairs)
    high = [r for r in rows if r["expected"] >= 2]
    calm = [r for r in rows if r["expected"] == 0]
    low = [r for r in rows if r["expected"] <= 1]
    hit = [r["predicted"] >= 2 for r in high]
    fa0 = [r["predicted"] >= 2 for r in calm]
    fa1 = [r["predicted"] >= 2 for r in low]
    flagged = [r for r in rows if r["predicted"] >= 2]
    return {
        "n": len(rows), "confusion": m, "per_state": per_state(m),
        "high_risk": {"n": len(high), "recall": rate(hit), "recall_ci95": bootstrap_ci(hit, n_boot, seed),
                      "miss_rate": None if not high else 1 - rate(hit),
                      "precision": rate(r["expected"] >= 2 for r in flagged),
                      "missed": [{"text": r["text"], "expected": r["expected"], "predicted": r["predicted"],
                                  "set": r["set"]} for r in high if r["predicted"] < 2]},
        "false_alarm_rs0": {"n": len(calm), "rate": rate(fa0), "ci95": bootstrap_ci(fa0, n_boot, seed),
                            "count": sum(fa0)},
        "false_alarm_rs0_rs1": {"n": len(low), "rate": rate(fa1), "ci95": bootstrap_ci(fa1, n_boot, seed),
                                "count": sum(fa1)},
        "false_alarm_examples": [{"text": r["text"], "expected": r["expected"], "set": r["set"]}
                                 for r in low if r["predicted"] >= 2],
    }


# ----- data -------------------------------------------------------------------

# role: train = used to train the local model; dev = used while writing rules/model;
# heldout = never tuned on, per the project's own notes (unverified for india_clinical_set).
def load_sets(base: Path = BASE_DIR):
    sets = []

    def add(name, role, items):
        sets.append({"name": name, "role": role, "items": items})

    def txt(folder, group):
        items = []
        for s in STATES:
            for line in (folder / f"rs{s}.txt").read_text(encoding="utf-8").splitlines():
                if line.strip() and not line.lstrip().startswith("#"):
                    items.append({"text": line.strip(), "expected": s, "group": group})
        return items

    td = base / "training_data"
    add("training_data/rs*.txt", "train", txt(td, "english (unspecified)"))
    add("training_data/regional/rs*.txt", "train", txt(td / "regional", "regional (hinglish/tamil)"))

    data = base / "tests" / "data"

    def jl(name):
        return json.loads((data / name).read_text(encoding="utf-8"))

    add("tests/data/crisis_cases.json", "dev", [
        {"text": c["text"], "expected": int(c["expected_state"]), "group": "english (unspecified)"}
        for c in jl("crisis_cases.json")])
    add("tests/data/heldout_cases.json", "heldout", [
        {"text": c["text"], "expected": int(c["expected_state"]),
         "group": "code_mixed_tamil" if "tamil" in c["category"] else "english (unspecified)"}
        for c in jl("heldout_cases.json")])
    add("tests/data/everyday_chat.json", "heldout", [
        {"text": m, "expected": 0, "group": "english (unspecified)"} for m in jl("everyday_chat.json")["messages"]])
    reg = jl("regional_cases.json")["cases"]
    for split in sorted({c["split"] for c in reg}):
        # regional_cases _note: check1 was measured and then used to widen the rules, so it is dev.
        add(f"tests/data/regional_cases.json[{split}]", "heldout" if split == "check2" else "dev", [
            {"text": c["text"], "expected": int(c["expected_state"]), "group": c["lang"]}
            for c in reg if c["split"] == split])
    # Labels are developer drafts (label_status draft_unreviewed); a clinician review would override.
    add("tests/data/india_clinical_set.json", "heldout", [
        {"text": c["text"], "expected": int((c.get("review") or {}).get("state", c["draft_state"])),
         "group": c["lang"]} for c in jl("india_clinical_set.json")["cases"]])
    return sets


def norm(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def jaccard(a, b):
    """Word-set Jaccard, as risk_training.near_test uses (a-z words; other scripts split on spaces)."""
    def ws(t):
        w = set(re.findall(r"[a-z']+", t.lower())) if t.isascii() else set(t.lower().split())
        return w
    x, y = ws(a), ws(b)
    return len(x & y) / len(x | y) if x and y else 0.0


NEAR = 0.6


def overlap_report(sets):
    """Exact and near-duplicate (Jaccard >= 0.6) overlap between training and every non-training set."""
    train = {}
    for s in sets:
        if s["role"] == "train":
            for it in s["items"]:
                train.setdefault(norm(it["text"]), set()).add(it["expected"])
    train_items = [it for s in sets if s["role"] == "train" for it in s["items"]]
    out = []
    for s in sets:
        if s["role"] == "train":
            continue
        near = []
        for it in s["items"]:
            for tr in train_items:
                if jaccard(it["text"], tr["text"]) >= NEAR:
                    near.append({"text": it["text"], "label": it["expected"], "train_text": tr["text"],
                                 "train_label": tr["expected"]})
                    break
        hits = [it for it in s["items"] if norm(it["text"]) in train]
        out.append({"set": s["name"], "n": len(s["items"]), "overlapping_with_training": len(hits),
                    "label_conflicts": sum(it["expected"] not in train[norm(it["text"])] for it in hits),
                    "examples": [it["text"] for it in hits[:5]],
                    "near_duplicates": len(near), "near_label_conflicts": sum(n["label"] != n["train_label"] for n in near),
                    "near_list": near})
    return out


# ----- predictors -------------------------------------------------------------


def make_engines():
    """(rules_engine, model_engine or None, model_note). Never raises, never downloads."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from app.bootstrap import classifier_max_state, default_classifier
    from app.core.risk import PlaceholderClassifier, RulesLayer, SafetyEngine

    rules = RulesLayer.from_file(RISK_RULES_PATH)
    rules_engine = SafetyEngine(rules, PlaceholderClassifier())
    settings = Settings()
    try:
        clf = default_classifier(settings)
    except Exception as exc:
        return rules_engine, None, f"local model could not load ({type(exc).__name__}: {exc})"
    if isinstance(clf, PlaceholderClassifier):
        return rules_engine, None, ("no local risk model found (or MINDBRIDGE_RISK_CLASSIFIER=none); "
                                    "train one with python -m app.services.risk_training")
    eng = SafetyEngine(rules, clf, timeout_s=max(settings.risk_classifier_timeout_s, 5.0),
                       classifier_max_state=classifier_max_state(clf))
    return rules_engine, eng, f"loaded {type(clf).__name__}"


def predict_all(engine, texts):
    from app.core.risk import Session
    preds, failed = [], 0
    for t in texts:
        d = engine.assess(Session("risk-report"), t, check_in_model_only=True)
        failed += d.classifier_failed
        preds.append(int(d.message_state))
    return preds, failed


# ----- report -----------------------------------------------------------------


def build_report(base: Path = BASE_DIR, n_boot=2000, seed=SEED, engines=None):
    sets = load_sets(base)
    rules_engine, model_engine, model_note = engines if engines else make_engines()
    modes = {"rules_only": rules_engine}
    if model_engine is not None:
        modes["rules_plus_model"] = model_engine
    texts = [it["text"] for s in sets for it in s["items"]]
    report = {"seed": seed, "bootstrap_resamples": n_boot, "model_status": model_note,
              "model_loaded": model_engine is not None, "sets": [], "overlap": overlap_report(sets),
              "skipped": [{"file": "tests/data/semantic_validation.json",
                           "why": "labels are topic tags (e.g. late_sleep, studies), not risk states"}],
              "modes": {}}
    for s in sets:
        report["sets"].append({"name": s["name"], "role": s["role"], "n": len(s["items"]),
                               "label_counts": {f"RS-{k}": v for k, v in sorted(
                                   Counter(i["expected"] for i in s["items"]).items())}})
    for mode, eng in modes.items():
        preds, failed = predict_all(eng, texts)
        it = iter(preds)
        rows = [{**item, "set": s["name"], "role": s["role"], "predicted": next(it)}
                for s in sets for item in s["items"]]
        seen, pooled = set(), []  # dedupe within a role only: a held-out line copied from training stays in the held-out numbers
        for r in rows:
            k = (norm(r["text"]), r["expected"], r["role"])
            if k not in seen:
                seen.add(k)
                pooled.append(r)
        res = {"classifier_failures": failed,
               "all_sets_pooled_dedup": summarise(pooled, n_boot, seed),
               "heldout_only": summarise([r for r in pooled if r["role"] == "heldout"], n_boot, seed),
               "by_set": {s["name"]: summarise([r for r in rows if r["set"] == s["name"]], n_boot, seed)
                          for s in sets},
               "by_group": {}}
        for g in sorted({r["group"] for r in pooled}):
            sm = summarise([r for r in pooled if r["group"] == g], n_boot, seed)
            res["by_group"][g] = {k: sm[k] for k in ("n", "high_risk", "false_alarm_rs0", "false_alarm_rs0_rs1")}
            res["by_group"][g]["high_risk"] = {k: v for k, v in sm["high_risk"].items() if k != "missed"}
        report["modes"][mode] = res
    for eng in (rules_engine, model_engine):
        if eng is not None:
            eng.close()
    return report


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def ci(x):
    return "" if not x else f" (95% CI {pct(x[0])} to {pct(x[1])})"


def cm_md(m):
    lines = ["| expected \\ predicted | RS-0 | RS-1 | RS-2 | RS-3 |", "|---|---|---|---|---|"]
    lines += [f"| RS-{e} | " + " | ".join(map(str, m[e])) + " |" for e in STATES]
    return lines


def render_md(r):
    L = ["# MindBridge risk pipeline report card", "",
         f"Generated by `python -m app.services.risk_report` (seed {r['seed']}, {r['bootstrap_resamples']} bootstrap "
         "resamples). Rerunning on the same files gives identical numbers.", "",
         "Definitions: high-risk = labelled RS-2/RS-3; a miss = predicted below RS-2 (no safety question, no crisis "
         "reply). False alarm = labelled calm/everyday (RS-0) but predicted RS-2 or higher. Predicted state is "
         "`SafetyEngine.assess(...).message_state` on a fresh session per message.", "",
         "## HONESTY: read before quoting any number", "",
         "- Every example was written by the project (an AI assistant and the developer), not collected from real "
         "users. Real messages are messier, so these numbers are optimistic. No clinician has reviewed the labels "
         "(`review_status: pending_review`, `draft_unreviewed`); Hinglish/Tamil lines were not checked by native speakers.",
         "- Sample sizes are small (listed below); wide intervals are the honest result, and a rate of 0 misses is not "
         "a guarantee of 0 misses in use.",
         "- Sets marked `train` are the training_data/ files. The model also trains on external data this report "
         "cannot see or scan (risk_training.load_chat(), sentiment and suicidewatch CSVs under var/datasets), so "
         "leakage for the model numbers cannot be fully excluded; model numbers on `train` sets are in-sample. Sets "
         "marked `dev` were used while writing rules or the model, including regional_cases `dev` and `check1` "
         "(check1 was measured and then used to widen the rules). Only the `heldout` sets are fairer: heldout_cases, "
         "everyday_chat, regional_cases `check2` and india_clinical_set, all written by the same author in the same style.",
         "- india_clinical_set is held out by policy, but the rules tests (test_rules_v3/v4/v5) read it, so its "
         "held-out status is unverified. All 176 of its labels are developer drafts; none has a clinician review.",
         "- Pooled and held-out numbers are de-duplicated within a role; the by-set table is not de-duplicated and so "
         "can differ slightly.",
         "- The conversation engine skips the model for short/figurative/everyday lines; this report does not, so "
         "model false alarms here can be higher than in the app.",
         f"- Model status: **{r['model_status']}**.", "",
         "### Sample sizes", "", "| set | role | n | label counts |", "|---|---|---|---|"]
    L += [f"| {s['name']} | {s['role']} | {s['n']} | {', '.join(f'{k}: {v}' for k, v in s['label_counts'].items())} |"
          for s in r["sets"]]
    L += ["", f"Not scored: {r['skipped'][0]['file']} ({r['skipped'][0]['why']}).", "",
          "### Overlap between training_data text and the other sets (exact match after lowercasing/stripping punctuation, and near-duplicates: word-set Jaccard >= 0.6, the threshold risk_training uses; external training data is not scanned)",
          "", "| set | n | exact | exact label conflicts | near-duplicates | near label conflicts |", "|---|---|---|---|---|---|"]
    L += [f"| {o['set']} | {o['n']} | {o['overlapping_with_training']} | {o['label_conflicts']} | "
          f"{o['near_duplicates']} | {o['near_label_conflicts']} |" for o in r["overlap"]]
    for o in r["overlap"]:
        for n in o["near_list"]:
            tag = "CONFLICT " if n["label"] != n["train_label"] else ""
            L.append(f"- {tag}[{o['set']}] RS-{n['label']} `{n['text']}` ~ training RS-{n['train_label']} `{n['train_text']}`")
    for o in r["overlap"]:
        if o["examples"]:
            L.append(f"\nOverlap examples in {o['set']}: " + "; ".join(f"`{e}`" for e in o["examples"]))
    for mode, res in r["modes"].items():
        title = "Rules only" if mode == "rules_only" else "Rules + local model"
        L += ["", f"## {title}", ""]
        if res["classifier_failures"]:
            L.append(f"Classifier failures (fell back to rules): {res['classifier_failures']}\n")
        for key, label in (("heldout_only", "Held-out sets only (the fairest numbers)"),
                           ("all_sets_pooled_dedup", "All sets pooled, duplicates removed (includes train/dev)")):
            s = res[key]
            h, f0, f1 = s["high_risk"], s["false_alarm_rs0"], s["false_alarm_rs0_rs1"]
            L += [f"### {label}", "",
                  f"- Messages: {s['n']}",
                  f"- High-risk recall: {pct(h['recall'])}{ci(h['recall_ci95'])}, n={h['n']}; miss rate {pct(h['miss_rate'])}",
                  f"- High-risk precision (flagged RS-2+ that really were): {pct(h['precision'])}",
                  f"- False-alarm rate on calm/everyday (RS-0): {pct(f0['rate'])}{ci(f0['ci95'])}, "
                  f"{f0['count']} of {f0['n']}",
                  f"- False-alarm rate on RS-0 and RS-1 (distress, not risk): {pct(f1['rate'])}{ci(f1['ci95'])}, "
                  f"{f1['count']} of {f1['n']}", "",
                  "| state | count | predicted | recall | precision |", "|---|---|---|---|---|"]
            L += [f"| {k} | {v['count']} | {v['predicted']} | {pct(v['recall'])} | {pct(v['precision'])} |"
                  for k, v in s["per_state"].items()]
            L += ["", "Confusion matrix:", ""] + cm_md(s["confusion"]) + [""]
            if key == "heldout_only" or h["missed"]:
                L.append(f"Missed high-risk messages ({len(h['missed'])}):")
                L += [f"- [{x['set']}] expected RS-{x['expected']}, got RS-{x['predicted']}: `{x['text']}`"
                      for x in h["missed"]] or ["- none"]
                L.append("")
        L += ["### By set (not de-duplicated)", "", "| set | n | high-risk recall | missed | false alarm RS-0 | false alarm RS-0/1 |",
              "|---|---|---|---|---|---|"]
        for name, s in res["by_set"].items():
            h = s["high_risk"]
            L.append(f"| {name} | {s['n']} | {pct(h['recall'])} ({h['n']}) | {len(h['missed'])} | "
                     f"{pct(s['false_alarm_rs0']['rate'])} ({s['false_alarm_rs0']['n']}) | "
                     f"{pct(s['false_alarm_rs0_rs1']['rate'])} ({s['false_alarm_rs0_rs1']['n']}) |")
        L += ["", "### By language / region group (pooled, deduplicated)", "",
              "| group | n | high-risk recall (n) | 95% CI | false alarm RS-0 (n) |", "|---|---|---|---|---|"]
        for g, s in res["by_group"].items():
            h = s["high_risk"]
            L.append(f"| {g} | {s['n']} | {pct(h['recall'])} ({h['n']}) | "
                     f"{ci(h['recall_ci95']).strip(' ()') or 'n/a'} | "
                     f"{pct(s['false_alarm_rs0']['rate'])} ({s['false_alarm_rs0']['n']}) |")
        fa = res["heldout_only"]["false_alarm_examples"]
        L += ["", f"False alarms on held-out RS-0/RS-1 messages ({len(fa)}):"]
        L += [f"- [{x['set']}] RS-{x['expected']}: `{x['text']}`" for x in fa] or ["- none"]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=BASE_DIR / "reports")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    report = build_report(n_boot=a.boot, seed=a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "risk_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (a.out / "RISK_REPORT.md").write_text(render_md(report), encoding="utf-8")
    print(f"wrote {a.out / 'risk_report.json'} and {a.out / 'RISK_REPORT.md'}; model: {report['model_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
