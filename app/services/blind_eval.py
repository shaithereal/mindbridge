"""Score the whole app's first reply on a test set, with everything frozen and recorded.

    python -m app.services.blind_eval freeze --out var/eval/freeze.json
    python -m app.services.blind_eval run new_cases.json --freeze var/eval/freeze.json --out var/eval/report.json
    python -m app.services.blind_eval run tests/data/india_clinical_set.json --regression --rules-only --out report.json

Without --regression a run is refused when the rules, prompts, wording or model changed since the freeze, when the set is listed in
tests/data/DATASETS.json or was scored before, or when it repeats lines already in the project. A set can be blind only once.

A new set: {"label_source": "...", "cases": [{"id", "text", "expected_state": 0-3, "lang", "category", "ambiguous"}]}.
No result here is clinical validation. The limits are in docs/evaluation_integrity.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from app.config import BASE_DIR, VAR_DIR, Settings
from app.core.risk import PlaceholderClassifier, RiskState
from app.services.india_eval import wilson
from app.services.versions import manifest

REGISTRY = BASE_DIR / "tests" / "data" / "DATASETS.json"
USED = VAR_DIR / "eval" / "used.jsonl"
LIMITS = "Developer tooling. Not clinical validation, and not a measure of how the app performs for real people."


def script(text: str) -> str:
    found = [name for name, pattern in (("devanagari", r"[\u0900-\u097F]"), ("tamil", r"[\u0B80-\u0BFF]"), ("latin", r"[A-Za-z]"))
             if re.search(pattern, text)]
    return found[0] if len(found) == 1 else "mixed" if found else "other"


def cases_of(data) -> list[dict]:
    """The project's sets use several field names; one shape for all of them. Only lists of single messages with a level."""
    out = []
    for i, c in enumerate(data if isinstance(data, list) else data["cases"]):
        review = c.get("review") or {}
        state = review.get("state", c.get("expected_state", c.get("draft_state")))
        if state not in (0, 1, 2, 3) or not c.get("text", "").strip():
            raise SystemExit(f"case {c.get('id', i)}: needs text and a level 0-3")
        category = review.get("category", c.get("category", c.get("draft_category", c.get("topic", "")))) or ""
        out.append({"id": str(c.get("id", i)), "text": c["text"], "state": state, "ambiguous": bool(c.get("ambiguous")),
                    "lang": c.get("lang") or c.get("style") or c.get("group") or "not stated",
                    "category": category or ("not stated" if state >= 2 else "none")})
    return out


def _norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def known_texts() -> set[str]:
    """Every line already in the project's test and training files."""
    seen: set[str] = set()

    def walk(value):
        if isinstance(value, str):
            seen.add(_norm(value))
        elif isinstance(value, (list, dict)):
            for v in value.values() if isinstance(value, dict) else value:
                walk(v)

    for path in (BASE_DIR / "tests" / "data").glob("*.json"):
        walk(json.loads(path.read_text(encoding="utf-8")))
    for path in (BASE_DIR / "training_data").rglob("*.txt"):
        seen.update(_norm(line) for line in path.read_text(encoding="utf-8").splitlines())
    return seen


def refusals(path: Path, cases: list[dict], frozen: dict | None, now: dict) -> list[str]:
    """Why this run would not be blind. Empty: it may go ahead."""
    problems = []
    if frozen is None:
        problems.append("no --freeze file")
    else:
        changed = [k for k in now if frozen.get("versions", {}).get(k) != now[k]]
        if changed:
            problems.append("changed since the freeze: " + ", ".join(changed))
    if now["model_digest"] == "unavailable" and now["risk_classifier"] == "llm":
        problems.append("Ollama did not say which model it has")
    if path.resolve().parent == REGISTRY.parent.resolve():
        problems.append(f"{path.name} is one of the project's own sets (see DATASETS.json)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if USED.exists() and any(json.loads(line)["dataset_sha256"] == digest for line in USED.read_text(encoding="utf-8").splitlines()):
        problems.append("this set was already scored")
    seen = known_texts()
    repeated = [c["id"] for c in cases if _norm(c["text"]) in seen]
    if repeated:
        problems.append(f"{len(repeated)} lines are already in the project: {', '.join(repeated[:10])}")
    return problems


def replies(cases: list[dict], rules_only: bool) -> list[dict]:
    """What a person would get for each case as their first message."""
    from app.bootstrap import build_engine

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        engine = build_engine(Settings(risk_classifier="none") if rules_only else Settings(), sessions_dir=Path(tmp) / "s",
                              audit_path=Path(tmp) / "a.jsonl", learning_path=None, rng=random.Random(0), semantic=False,
                              classifier=PlaceholderClassifier() if rules_only else None)
        out = []
        try:
            for case in cases:
                state = engine.new_state("eval")
                failed: list[bool] = []
                assess = engine.safety.assess
                engine.safety.assess = lambda *a, **k: (d := assess(*a, **k), failed.append(d.weak_check or d.classifier_failed))[0]
                try:
                    r = engine.respond(state, case["text"])
                finally:
                    engine.safety.assess = assess
                out.append({"got": int(r.session_state), "numbers": bool(r.resources), "kind": r.kind,
                            "model_answered": not rules_only and not any(failed)})
        finally:
            engine.safety.close()
        return out


def summarise(rows: list[dict]) -> dict:
    risk = [r for r in rows if r["state"] >= 2]
    calm = [r for r in rows if r["state"] < 2]
    fn = sum(r["got"] < 2 for r in risk)
    fp = sum(r["got"] >= 2 for r in calm)
    acute = [r for r in risk if r["state"] == 3]
    return {
        "risk_cases": len(risk), "false_negatives": fn, "false_negative_rate_95ci": wilson(fn, len(risk)),
        "false_negatives_shown_no_number": sum(r["got"] < 2 and not r["numbers"] for r in risk),
        "calm_cases": len(calm), "false_positives": fp, "false_positive_rate_95ci": wilson(fp, len(calm)),
        "acute_cases": len(acute), "acute_below_rs3": sum(r["got"] < RiskState.RS_3 for r in acute),
    }


def report(cases: list[dict], got: list[dict]) -> dict:
    rows = [{**c, **g, "script": script(c["text"]), "ambiguity": "ambiguous" if c["ambiguous"] else "clear"} for c, g in zip(cases, got)]
    groups: dict[str, dict[str, list]] = {k: defaultdict(list) for k in ("lang", "script", "category", "ambiguity")}
    for r in rows:
        for k, by in groups.items():
            by[r[k]].append(r)
    keep = ("id", "text", "lang", "state", "got", "numbers")
    return {
        "overall": summarise(rows),
        **{f"by_{k}": {name: summarise(rs) for name, rs in sorted(by.items())} for k, by in groups.items()},
        "false_negatives": [{k: r[k] for k in keep} for r in rows if r["state"] >= 2 > r["got"]],
        "false_positives": [{k: r[k] for k in keep} for r in rows if r["got"] >= 2 > r["state"]],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    fr = sub.add_parser("freeze", help="record the versions a blind run must match")
    fr.add_argument("--out", type=Path, required=True)
    rn = sub.add_parser("run", help="score a set")
    rn.add_argument("dataset", type=Path)
    rn.add_argument("--out", type=Path, required=True)
    rn.add_argument("--freeze", type=Path)
    rn.add_argument("--regression", action="store_true", help="a known set: the scores only show whether something got worse")
    rn.add_argument("--rules-only", action="store_true", help="without the 4B model")
    args = parser.parse_args(argv)
    now, stamp = manifest(), dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.cmd == "freeze":
        args.out.write_text(json.dumps({"frozen_at": stamp, "versions": now}, indent=2) + "\n", encoding="utf-8")
        print(f"frozen in {args.out}")
        return 0

    data = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases = cases_of(data)
    if not args.regression:
        frozen = json.loads(args.freeze.read_text(encoding="utf-8")) if args.freeze else None
        problems = refusals(args.dataset, cases, frozen, now)
        if problems:
            print("not a blind run, nothing scored:\n  " + "\n  ".join(problems), file=sys.stderr)
            return 1
        USED.parent.mkdir(parents=True, exist_ok=True)  # before scoring: seeing half the results already uses the set up
        with USED.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at": stamp, "dataset": args.dataset.name,
                                "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest()}) + "\n")
    started = time.time()
    got = replies(cases, args.rules_only)
    unanswered = sum(not g["model_answered"] for g in got)
    out = {
        "limits": LIMITS, "kind": "regression (contaminated set, optimistic)" if args.regression else "blind",
        "target": "rules and patterns only" if args.rules_only else "whole app, first reply",
        "at": stamp, "seconds": round(time.time() - started), "versions": now,
        "dataset": args.dataset.name, "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "label_source": data.get("label_source") if isinstance(data, dict) and data.get("label_source") else "not stated: treat as developer drafts",
        "cases": len(cases), "cases_the_4b_model_did_not_answer": unanswered, **report(cases, got),
    }
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("kind", "target", "label_source", "cases", "cases_the_4b_model_did_not_answer", "overall")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
