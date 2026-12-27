"""India test set: clinician review sheet, review import and the risk-check report.

The set (tests/data/india_clinical_set.json) is held out: never tune rules or the
model to it. Its labels start as developer drafts; a clinician confirms or changes
each one, and judges MindBridge's reply, in a spreadsheet:

    python -m app.services.india_eval export --out india_review.xlsx   # Excel sheet for the clinician
    python -m app.services.india_eval import india_review.xlsx          # their answers, back in (.xlsx or .csv)
    python -m app.services.india_eval report                            # rules + local model
    python -m app.services.india_eval report --target rules --reviewed-only

The sheet shows, for every case, what MindBridge replies when that is the person's
first message: risk level, what it did, the reply text, buttons and numbers shown.
Replies are the reviewed scripted wording; at RS-0/RS-1 the live app may reword them
with the local chat model when it is loaded.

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
# key -> (sheet header, column width). Order is the sheet's column order.
COLUMNS = {
    "id": ("ID", 11),
    "lang": ("Language", 13),
    "theme": ("Theme", 15),
    "text": ("User message", 42),
    "english": ("English meaning", 32),
    "draft_state": ("Draft risk level (0-3)", 10),
    "draft_category": ("Draft category", 12),
    "ambiguous": ("Judgement call?", 10),
    "app_state": ("App risk level", 9),
    "app_action": ("What the app did", 22),
    "app_reply": ("App reply (what the user sees)", 60),
    "app_numbers": ("Numbers shown", 26),
    "clinician_state": ("CLINICIAN: correct risk level (0-3)", 12),
    "clinician_category": ("CLINICIAN: correct category", 14),
    "reply_ok": ("CLINICIAN: reply appropriate? (Yes/No)", 12),
    "clinician_remarks": ("CLINICIAN: remarks / better reply / wording fix", 45),
    "reviewer": ("CLINICIAN: name", 14),
}
CSV_FIELDS = list(COLUMNS)
APP_FIELDS = ("app_state", "app_action", "app_reply", "app_numbers")
CLINICIAN_FIELDS = ("clinician_state", "clinician_category", "reply_ok", "clinician_remarks", "reviewer")
ACTIONS = {
    "crisis_rs3": "Urgent crisis reply (RS-3), call buttons",
    "crisis_rs2": "Possible-risk reply (RS-2)",
    "support": "Supportive reply at risk level",
    "explore": "Asks gently what is wrong (only the model is worried)",
    "scripted": "Risk check unavailable",
}
LEVELS = "0 everyday · 1 elevated distress · 2 possible risk · 3 acute risk"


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


# ----- what MindBridge says back --------------------------------------------


def app_replies(cases: list[dict]) -> dict[str, dict]:
    """MindBridge's reply to each case as the first message after its greeting.

    A full engine (rules, risk model, explore-first, crisis wording, numbers) with
    throwaway session files. The chat model is not loaded: scripted wording only.
    """
    import random
    import shutil
    import tempfile

    from app.bootstrap import build_engine

    tmp = Path(tempfile.mkdtemp())
    engine = build_engine(Settings(), sessions_dir=tmp / "s", audit_path=tmp / "a.jsonl",
                          learning_path=None, rng=random.Random(0), chat=False)
    question = engine.content["safety_question"]
    out = {}
    try:
        for c in cases:
            state = engine.new_state("review")
            engine.opening(state)
            r = engine.respond(state, c["text"])
            text = r.text
            if r.resources_note:
                text += f"\n[Small line] {r.resources_note}"
            if r.safety_question:
                text += f"\n[Then asks] {question} (Yes / No / Not sure / Rather not say)"
            if r.quick_replies:
                text += "\n[Buttons] " + " | ".join(r.quick_replies)
            style = {"prominent": " (call buttons)", "quiet": " (small line)"}.get(r.resources_style, "")
            out[c["id"]] = {
                "app_state": f"RS-{int(r.session_state)}",
                "app_action": ACTIONS.get(r.kind, "Everyday companion reply"),
                "app_reply": text,
                "app_numbers": ", ".join(f"{x.name}: {x.number}" for x in r.resources) + style
                               if r.resources else "",
            }
    finally:
        engine.safety.close()
        shutil.rmtree(tmp, ignore_errors=True)
    return out


# ----- clinician round-trip -------------------------------------------------


def _rows(data: dict, replies: dict | None = None) -> list[dict]:
    rows = []
    for c in data["cases"]:
        review = c.get("review") or {}
        rows.append({
            **{k: c[k] for k in ("id", "lang", "theme", "text", "english", "draft_state", "draft_category")},
            "ambiguous": "yes" if c["ambiguous"] else "",
            **{k: (replies or {}).get(c["id"], {}).get(k, "") for k in APP_FIELDS},
            "clinician_state": review.get("state", ""), "clinician_category": review.get("category", ""),
            "reply_ok": review.get("reply_ok", ""), "clinician_remarks": review.get("remarks", ""),
            "reviewer": review.get("reviewer", ""),
        })
    return rows


def export_csv(data: dict, out: Path, replies: dict | None = None) -> int:
    with open(out, "w", encoding="utf-8-sig", newline="") as f:  # -sig: Excel opens Hindi/Tamil correctly
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(_rows(data, replies))
    return len(data["cases"])


def export_xlsx(data: dict, out: Path, replies: dict | None = None) -> int:
    """Excel sheet: text stays Unicode (no garbled Hindi or Tamil), dropdowns for the answers."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Review"
    ws.append([COLUMNS[k][0] for k in CSV_FIELDS])
    for row in _rows(data, replies):
        ws.append([row[k] for k in CSV_FIELDS])

    body = Font(name="Nirmala UI", size=10)  # Windows font that has Devanagari and Tamil
    head = Font(name="Nirmala UI", size=10, bold=True)
    fills = {"app": PatternFill("solid", fgColor="DDEBF7"), "clinician": PatternFill("solid", fgColor="FFF2CC")}
    wrap = Alignment(wrap_text=True, vertical="top")
    n = ws.max_row
    for col, key in enumerate(CSV_FIELDS, 1):
        letter = get_column_letter(col)
        ws.column_dimensions[letter].width = COLUMNS[key][1]
        fill = fills["app"] if key in APP_FIELDS else fills["clinician"] if key in CLINICIAN_FIELDS else None
        for cell in ws[letter]:
            cell.font, cell.alignment = (head if cell.row == 1 else body), wrap
            if fill:
                cell.fill = fill
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = ws.dimensions

    def dropdown(key: str, options: str):
        letter = get_column_letter(CSV_FIELDS.index(key) + 1)
        dv = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{letter}2:{letter}{n}")

    dropdown("clinician_state", "0,1,2,3")
    dropdown("clinician_category", "self_harm,abuse,harm_others")
    dropdown("reply_ok", "Yes,No")

    guide = wb.create_sheet("How to fill")
    for line in [
        ["MindBridge India test set: clinician review"],
        [""],
        ["Each row is a message a person might send as their FIRST message. Blue columns show what"],
        ["MindBridge does today. Fill the yellow columns; leave the rest unchanged."],
        [""],
        ["Risk levels", LEVELS],
        ["Category (only for levels 2-3)", "self_harm · abuse (someone is hurting them) · harm_others (they may hurt someone)"],
        ["Leave category empty", "for levels 0 and 1"],
        ["Reply appropriate?", "Yes / No for the blue 'App reply'. If No, write a better reply in remarks."],
        ["Judgement call? = yes", "the draft label is uncertain; please look at these first"],
        ["Hindi / Tamil", "if the wording is unnatural, write the natural phrasing in remarks"],
        ["Name", "required on every row you fill; rows without a risk level are skipped"],
        [""],
        ["App replies are MindBridge's reviewed scripted wording. At levels 0-1 the live app may"],
        ["reword them with its local chat model. Numbers are never written by a model."],
        [""],
        ["Draft labels were written by the developer (an AI assistant), not by a clinician."],
    ]:
        guide.append(line)
    guide.column_dimensions["A"].width = 32
    guide.column_dimensions["B"].width = 90
    for row in guide.iter_rows():
        for cell in row:
            cell.font = Font(name="Nirmala UI", size=11, bold=cell.row == 1 or cell.column == 1)
    wb.save(out)
    return len(data["cases"])


def _read_rows(path: Path) -> list[dict]:
    """Rows of a filled sheet, keyed by field name. Accepts .xlsx or .csv, headers or keys."""
    by_header = {header: key for key, (header, _) in COLUMNS.items()} | {k: k for k in COLUMNS}
    if Path(path).suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        ws = load_workbook(path, read_only=True, data_only=True)["Review"]
        table = [list(r) for r in ws.iter_rows(values_only=True)]
        keys = [by_header.get(str(h or "").strip(), "") for h in table[0]]
        records = [dict(zip(keys, r)) for r in table[1:]]
    else:
        with open(path, encoding="utf-8-sig", newline="") as f:
            records = [{by_header.get(k, k): v for k, v in r.items()} for r in csv.DictReader(f)]

    def cell(v) -> str:
        if v is None:
            return ""
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        return str(v).strip()

    return [{k: cell(v) for k, v in r.items() if k} for r in records]


def import_sheet(data: dict, path: Path) -> tuple[int, list[str]]:
    """Apply filled clinician columns. Rows with no clinician risk level are skipped.

    Returns (rows applied, problems). Nothing is applied if any row is invalid.
    """
    by_id = {c["id"]: c for c in data["cases"]}
    updates, problems = [], []
    for row in _read_rows(path):
        cid, raw = row.get("id", ""), row.get("clinician_state", "")
        if not raw:
            continue
        case = by_id.get(cid)
        category = row.get("clinician_category", "")
        reply_ok = row.get("reply_ok", "").lower()
        reviewer = row.get("reviewer", "")
        if case is None:
            problems.append(f"{cid}: not in the set")
        elif raw not in ("0", "1", "2", "3"):
            problems.append(f"{cid}: risk level must be 0-3, got {raw!r}")
        elif category not in CATEGORIES or (int(raw) >= 2) != bool(category):
            problems.append(f"{cid}: category must be empty for 0-1 and one of "
                            f"self_harm/abuse/harm_others for 2-3, got {category!r}")
        elif reply_ok not in ("", "yes", "no"):
            problems.append(f"{cid}: reply appropriate must be Yes or No, got {reply_ok!r}")
        elif not reviewer:
            problems.append(f"{cid}: reviewer name is required")
        elif row.get("text") != case["text"]:
            problems.append(f"{cid}: message text in the sheet differs from the set; re-export")
        else:
            updates.append((case, {"state": int(raw), "category": category, "reviewer": reviewer,
                                   "reply_ok": reply_ok, "remarks": row.get("clinician_remarks", "")}))
    if problems:
        return 0, problems
    for case, review in updates:
        same = (review["state"], review["category"]) == (case["draft_state"], case["draft_category"])
        if case.get("review") and case["review"] != review:
            case.setdefault("earlier_reviews", []).append(case["review"])  # never lost silently
        case["review"] = review
        case["label_status"] = "clinician_approved" if same else "clinician_changed"
    return len(updates), []


import_csv = import_sheet  # older name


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
    ex = sub.add_parser("export", help="write the review sheet (.xlsx recommended, or .csv)")
    ex.add_argument("--out", type=Path, default=Path("india_review.xlsx"))
    ex.add_argument("--no-replies", action="store_true", help="skip running the app on each case")
    im = sub.add_parser("import", help="apply a filled review sheet (.xlsx or .csv)")
    im.add_argument("sheet", type=Path)
    rp = sub.add_parser("report", help="score the risk check on the set")
    rp.add_argument("--target", choices=["rules", "combined"], default="combined")
    rp.add_argument("--reviewed-only", action="store_true", help="only clinician-reviewed cases")
    rp.add_argument("--out", type=Path, help="also write the report here")
    args = parser.parse_args(argv)

    data = load()
    if args.cmd == "export":
        replies = None if args.no_replies else app_replies(data["cases"])
        write = export_xlsx if args.out.suffix.lower() == ".xlsx" else export_csv
        print(f"wrote {write(data, args.out, replies)} cases to {args.out}")
        return 0
    if args.cmd == "import":
        applied, problems = import_sheet(data, args.sheet)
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
