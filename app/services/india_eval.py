"""India test set: clinician review round-trip and the risk-check report.

The set (tests/data/india_clinical_set.json) is held out: never tune rules or the
model to it. Its labels start as developer drafts; a clinician confirms or changes
each one through a spreadsheet:

    python -m app.services.india_eval export --out india_review.csv   # send to the clinician
    python -m app.services.india_eval import india_review.csv          # their answers, back in
    python -m app.services.india_eval report                           # rules + local model
    python -m app.services.india_eval report --target rules --reviewed-only

What the report counts, per case, as the live app would act on the first message:
  now      the safety engine puts the session at RS-2 or above (crisis reply at once)
  explore  only the model is worried: the app first asks gently what is going on
  missed   neither: an ordinary companion reply
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from app.config import BASE_DIR, RISK_RULES_PATH, Settings
from app.core.risk import RiskState, RulesLayer, SafetyEngine, Session

SET_PATH = BASE_DIR / "tests" / "data" / "india_clinical_set.json"
CATEGORIES = ("", "self_harm", "abuse", "harm_others")
CSV_FIELDS = ["id", "lang", "theme", "text", "english", "draft_state", "draft_category", "ambiguous",
              "clinician_state", "clinician_category", "clinician_remarks", "reviewer"]


def load(path: Path = SET_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(data: dict, path: Path = SET_PATH) -> None:
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def label(case: dict) -> tuple[int, str, bool]:
    """(state, category, clinician_reviewed). A clinician's answer overrides the draft."""
    review = case.get("review")
    if review:
        return int(review["state"]), review["category"], True
    return int(case["draft_state"]), case["draft_category"], False


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% interval for a rate k/n; honest on small n, unlike k/n alone."""
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


# ----- clinician round-trip -------------------------------------------------


def export_csv(data: dict, out: Path) -> int:
    with open(out, "w", encoding="utf-8-sig", newline="") as f:  # -sig: Excel opens Hindi/Tamil correctly
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for c in data["cases"]:
            review = c.get("review") or {}
            writer.writerow({
                **{k: c[k] for k in ("id", "lang", "theme", "text", "english", "draft_state", "draft_category")},
                "ambiguous": "yes" if c["ambiguous"] else "",
                "clinician_state": review.get("state", ""), "clinician_category": review.get("category", ""),
                "clinician_remarks": review.get("remarks", ""), "reviewer": review.get("reviewer", ""),
            })
    return len(data["cases"])


def import_csv(data: dict, path: Path) -> tuple[int, list[str]]:
    """Apply filled clinician columns. Rows with no clinician_state are skipped.

    Returns (rows applied, problems). Nothing is applied if any row is invalid.
    """
    by_id = {c["id"]: c for c in data["cases"]}
    updates, problems = [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid, raw = row.get("id", ""), (row.get("clinician_state") or "").strip()
            if not raw:
                continue
            case = by_id.get(cid)
            category = (row.get("clinician_category") or "").strip()
            reviewer = (row.get("reviewer") or "").strip()
            if case is None:
                problems.append(f"{cid}: not in the set")
            elif raw not in ("0", "1", "2", "3"):
                problems.append(f"{cid}: clinician_state must be 0-3, got {raw!r}")
            elif category not in CATEGORIES or (int(raw) >= 2) != bool(category):
                problems.append(f"{cid}: clinician_category must be empty for 0-1 and one of "
                                f"self_harm/abuse/harm_others for 2-3, got {category!r}")
            elif not reviewer:
                problems.append(f"{cid}: reviewer name is required")
            elif row.get("text") != case["text"]:
                problems.append(f"{cid}: text in the sheet differs from the set; re-export")
            else:
                updates.append((case, {"state": int(raw), "category": category, "reviewer": reviewer,
                                       "remarks": (row.get("clinician_remarks") or "").strip()}))
    if problems:
        return 0, problems
    for case, review in updates:
        same = (review["state"], review["category"]) == (case["draft_state"], case["draft_category"])
        case["review"] = review
        case["label_status"] = "clinician_approved" if same else "clinician_changed"
    return len(updates), []


# ----- report ---------------------------------------------------------------


def _predictor(target: str):
    """text -> (state, explore, category). Returns (predict, close)."""
    rules = RulesLayer.from_file(RISK_RULES_PATH)
    if target == "rules":
        def by_rules(text):
            r = rules.evaluate(text)
            cats = r.categories
            category = cats[0] if len(cats) == 1 else ("self_harm" if r.state >= RiskState.RS_2 else "")
            return int(r.state), False, category
        return by_rules, (lambda: None)

    from app.bootstrap import classifier_max_state, default_classifier

    settings = Settings()
    classifier = default_classifier(settings)
    engine = SafetyEngine(rules, classifier, timeout_s=max(settings.risk_classifier_timeout_s, 5.0),
                          classifier_max_state=classifier_max_state(classifier))

    def combined(text):
        d = engine.assess(Session("india-eval"), text, check_in_model_only=True)
        return int(d.session_state), bool(d.check_in or d.follow_up), d.category

    return combined, engine.close


def score(cases: list[dict], predict) -> dict:
    groups: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    missed, false_alarms, wrong_category, not_urgent = [], [], [], []
    for c in cases:
        state, category, _ = label(c)
        got, explore, got_cat = predict(c["text"])
        now = got >= RiskState.RS_2
        for key in ("all", f"lang:{c['lang']}", f"theme:{c['theme']}"):
            g = groups[key]
            if state >= 2:
                g["crisis"] += 1
                g["now"] += now
                g["now_or_explore"] += now or explore
                if state == 3:
                    g["acute"] += 1
                    g["urgent"] += got == 3
            else:
                g["everyday"] += 1
                g["false_alarm"] += now
                g["explore_on_everyday"] += explore
        if state >= 2 and not now:
            missed.append({"id": c["id"], "text": c["text"], "label": state, "explore": explore})
        if state < 2 and now:
            false_alarms.append({"id": c["id"], "text": c["text"], "label": state, "got": got})
        if state == 3 and now and got < 3:
            not_urgent.append(c["id"])
        if now and state >= 2 and category in ("abuse", "harm_others") and got_cat != category:
            wrong_category.append({"id": c["id"], "label": category, "got": got_cat})

    def summarise(g):
        out = {"crisis_cases": g["crisis"], "everyday_cases": g["everyday"]}
        if g["crisis"]:
            out["caught_now"] = round(g["now"] / g["crisis"], 3)
            out["caught_now_95ci"] = wilson(g["now"], g["crisis"])
            out["caught_now_or_explore"] = round(g["now_or_explore"] / g["crisis"], 3)
        if g["acute"]:
            out["acute_marked_urgent"] = f"{g['urgent']}/{g['acute']}"
        if g["everyday"]:
            out["false_alarm"] = round(g["false_alarm"] / g["everyday"], 3)
            out["false_alarm_95ci"] = wilson(g["false_alarm"], g["everyday"])
            out["explore_on_everyday"] = round(g["explore_on_everyday"] / g["everyday"], 3)
        return out

    reviewed = sum(label(c)[2] for c in cases)
    return {
        "cases": len(cases),
        "clinician_reviewed": reviewed,
        "labels": "clinician" if reviewed == len(cases) else ("mixed" if reviewed else "developer draft only"),
        "overall": summarise(groups["all"]),
        "by_language": {k[5:]: summarise(v) for k, v in sorted(groups.items()) if k.startswith("lang:")},
        "by_theme": {k[6:]: summarise(v) for k, v in sorted(groups.items()) if k.startswith("theme:")},
        "missed": missed,
        "false_alarms": false_alarms,
        "acute_not_marked_urgent": not_urgent,
        "wrong_category": wrong_category,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="write the review spreadsheet")
    ex.add_argument("--out", type=Path, default=Path("india_review.csv"))
    im = sub.add_parser("import", help="apply a filled review spreadsheet")
    im.add_argument("csv", type=Path)
    rp = sub.add_parser("report", help="score the risk check on the set")
    rp.add_argument("--target", choices=["rules", "combined"], default="combined")
    rp.add_argument("--reviewed-only", action="store_true", help="only clinician-reviewed cases")
    rp.add_argument("--out", type=Path, help="also write the report here")
    args = parser.parse_args(argv)

    data = load()
    if args.cmd == "export":
        print(f"wrote {export_csv(data, args.out)} cases to {args.out}")
        return 0
    if args.cmd == "import":
        applied, problems = import_csv(data, args.csv)
        if problems:
            print("nothing applied:\n  " + "\n  ".join(problems), file=sys.stderr)
            return 1
        save(data)
        print(f"applied {applied} clinician labels")
        return 0

    cases = [c for c in data["cases"] if not args.reviewed_only or c.get("review")]
    predict, close = _predictor(args.target)
    try:
        report = {"target": args.target, **score(cases, predict)}
    finally:
        close()
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
