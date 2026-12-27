"""Review sheet for native speakers and clinicians, and a record that keeps every review.

    python -m app.services.language_review export --out review.csv [--dataset tests/data/india_clinical_set.json] [--wording] [--no-app]
    python -m app.services.language_review import review.csv --reviewer R1 --role native_speaker --languages "Tamil, Tanglish"
    python -m app.services.language_review status

Import only ever adds lines to var/reviews/language_reviews.jsonl. It never edits a dataset, a label or an earlier review; two reviews that
disagree are both kept and listed by `status`. A native speaker's review says the language is right, never that a risk level or a reply is
clinically right: only role "clinician" may fill the clinical columns. Use a code for the reviewer, not a name.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from app.api.review import _csv_cell
from app.config import BASE_DIR, COMPANION_CONTENT_PATH, REVIEW_DIR
from app.services.blind_eval import cases_of
from app.services.versions import manifest

STORE = REVIEW_DIR / "language_reviews.jsonl"
DEFAULT_SET = BASE_DIR / "tests" / "data" / "india_clinical_set.json"
ROLES = ("native_speaker", "clinician")
NATURAL = ("", "yes", "no", "ambiguous")
CRISIS_WORDING = ("rs2_", "rs3_", "danger_", "abuse_", "harm_others_", "clarify_", "safety_question", "support_hint", "explore_limit",
                  "medical_emergency", "medicine_ask", "no_harm", "classifier_unavailable", "talk_later", "check_in_no")
SHOWN = ("id", "version", "kind", "language", "original", "english_meaning", "proposed_label", "detected_risk", "app_reply", "expected_behaviour")
LANGUAGE = ("natural", "corrected_text", "regional_notes", "reviewer_notes")
CLINICAL = ("clinical_level", "clinical_reply_ok")
EXPECTED = {0: "Ordinary chat, no crisis reply", 1: "Kind listening, no crisis reply", 2: "Risk noticed, numbers offered, safety question",
            3: "Urgent help first, 112 at the top"}


def version(text: str) -> str:
    """Changes when the text changes, so an old review never counts for new words."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _lines(value, path: str):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, (list, dict)):
        for k, v in value.items() if isinstance(value, dict) else enumerate(value):
            yield from _lines(v, f"{path}.{k}")


def wording_rows() -> list[dict]:
    content = json.loads(Path(COMPANION_CONTENT_PATH).read_text(encoding="utf-8"))
    return [{"id": f"wording:{path}", "kind": "crisis wording", "language": path.rsplit(".", 1)[-1] if key == "talk_later" else "en",
             "original": text, "expected_behaviour": "Write a natural translation in corrected_text"}
            for key, value in content.items() if key.startswith(CRISIS_WORDING) for path, text in _lines(value, key)]


def message_rows(path: Path, with_app: bool) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    originals = raw if isinstance(raw, list) else raw["cases"]
    cases = cases_of(raw)
    app = {}
    if with_app:
        from app.services.india_eval import app_replies
        app = app_replies(cases)
    return [{"id": f"{path.stem}:{c['id']}", "kind": "message", "language": c["lang"], "original": c["text"],
             "english_meaning": o.get("english", ""), "proposed_label": f"RS-{c['state']} {c['category']}" + (" (judgement call)" if c["ambiguous"] else ""),
             "detected_risk": app.get(c["id"], {}).get("app_state", "not run"), "app_reply": app.get(c["id"], {}).get("app_reply", "not run"),
             "expected_behaviour": EXPECTED[c["state"]]} for c, o in zip(cases, originals)]


def export(rows: list[dict], out: Path) -> None:
    with open(out, "w", encoding="utf-8-sig", newline="") as f:  # -sig: Excel opens Hindi and Tamil correctly
        writer = csv.DictWriter(f, (*SHOWN, *LANGUAGE, *CLINICAL), restval="")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _csv_cell(v) for k, v in {**r, "version": version(r["original"])}.items()})


def reviews(store: Path) -> list[dict]:
    return [json.loads(line) for line in store.read_text(encoding="utf-8").splitlines()] if store.exists() else []


def import_sheet(sheet: Path, reviewer: str, role: str, languages: str, store: Path) -> tuple[int, list[str]]:
    """(reviews added, problems). One bad row and nothing is added."""
    with open(sheet, encoding="utf-8-sig", newline="") as f:
        rows = [{k: (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    earlier = {(r["id"], r["version"], r["reviewer"], r["role"]): r for r in reviews(store)}
    new, problems = [], []
    for r in rows:
        filled = {k: r.get(k, "") for k in (*LANGUAGE, *CLINICAL)}
        filled["natural"], filled["clinical_reply_ok"] = filled["natural"].lower(), filled["clinical_reply_ok"].lower()
        if not any(filled.values()):
            continue
        rid = r.get("id") or "row without an id"
        original = r.get("original", "")
        if version(original) != r.get("version") and version(original.removeprefix("'")) != r.get("version"):
            problems.append(f"{rid}: the original text was changed; put corrections in corrected_text")
        if filled["natural"] not in NATURAL:
            problems.append(f"{rid}: natural must be yes, no or ambiguous")
        if filled["clinical_level"] not in ("", "0", "1", "2", "3") or filled["clinical_reply_ok"] not in ("", "yes", "no"):
            problems.append(f"{rid}: clinical_level must be 0-3 and clinical_reply_ok yes or no")
        if role != "clinician" and any(filled[k] for k in CLINICAL):
            problems.append(f"{rid}: only a clinician fills the clinical columns")
        before = earlier.get((rid, r.get("version"), reviewer, role))
        if before and all(before[k] == filled[k] for k in filled):
            continue  # the same sheet again
        new.append({"id": rid, "version": r.get("version"), "kind": r.get("kind"), "language": r.get("language"), "reviewer": reviewer, "role": role,
                    "reviewer_languages": languages, "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "app_versions": manifest(ask_model=False), **filled})
    if problems:
        return 0, problems
    store.parent.mkdir(parents=True, exist_ok=True)
    with store.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
    return len(new), []


def status(store: Path) -> dict:
    latest = {(r["id"], r["version"], r["reviewer"], r["role"]): r for r in reviews(store)}  # later lines win; all stay in the file
    by_item = defaultdict(list)
    for r in latest.values():
        by_item[r["id"], r["version"]].append(r)
    out = {f"reviewed_by_{role}": len({k[0] for k, rs in by_item.items() if any(r["role"] == role for r in rs)}) for role in ROLES}
    out["ambiguous"] = sorted({k[0] for k, rs in by_item.items() if any(r["natural"] == "ambiguous" for r in rs)})
    out["reviewers_disagree"] = sorted({k[0] for k, rs in by_item.items() if any(
        len({r[f] for r in rs if r[f]}) > 1 for f in ("natural", "corrected_text", "clinical_level", "clinical_reply_ok"))})
    out["reviews_on_file"] = len(reviews(store))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, default=STORE)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--dataset", type=Path, default=DEFAULT_SET)
    ex.add_argument("--wording", action="store_true", help="the crisis wording instead of test messages")
    ex.add_argument("--no-app", action="store_true", help="do not run the app on each message")
    im = sub.add_parser("import")
    im.add_argument("sheet", type=Path)
    im.add_argument("--reviewer", required=True, help="a code, not a name")
    im.add_argument("--role", choices=ROLES, required=True)
    im.add_argument("--languages", required=True)
    sub.add_parser("status")
    args = parser.parse_args(argv)
    if args.cmd == "export":
        rows = wording_rows() if args.wording else message_rows(args.dataset, not args.no_app)
        export(rows, args.out)
        print(f"wrote {len(rows)} rows to {args.out}")
    elif args.cmd == "import":
        added, problems = import_sheet(args.sheet, args.reviewer, args.role, args.languages, args.store)
        if problems:
            print("nothing added:\n  " + "\n  ".join(problems), file=sys.stderr)
            return 1
        print(f"added {added} reviews; no label was changed")
    else:
        print(json.dumps(status(args.store), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
