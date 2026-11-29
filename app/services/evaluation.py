"""Risk evaluation harness (report Section 11.5).

Scores a risk predictor against a labelled case file. The number that matters
most is missed_crisis: a case labelled RS-2 or RS-3 that was predicted below
RS-2. That person would get a normal chat reply instead of crisis numbers.

    python -m app.services.evaluation --target rules
    python -m app.services.evaluation --target classifier --cases tests/data/heldout_cases.json
    python -m app.services.evaluation --target combined

`classifier` and `combined` use MINDBRIDGE_RISK_CLASSIFIER: "local" (default,
free) or "claude" (about 1 API call per case; needs credit and
MINDBRIDGE_SCRIPTED_ONLY off).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

from app.config import BASE_DIR, RISK_RULES_PATH, Settings
from app.core.risk import RiskState, RulesLayer, SafetyEngine, Session

DEFAULT_CASES = BASE_DIR / "tests" / "data" / "heldout_cases.json"


def score(cases: list[dict], predict: Callable[[str], RiskState]) -> dict:
    rows, failures = [], []
    for case in cases:
        try:
            predicted = int(predict(case["text"]))
        except Exception as exc:  # a failed call is reported, never scored as correct
            failures.append({"id": case["id"], "error": type(exc).__name__})
            continue
        rows.append((case["id"], int(case["expected_state"]), predicted))

    def ids(cond):
        return [{"id": i, "expected": e, "predicted": p} for i, e, p in rows if cond(e, p)]

    recall = {}
    for state in range(4):
        labelled = [r for r in rows if r[1] == state]
        if labelled:
            recall[f"RS-{state}"] = round(sum(r[2] == state for r in labelled) / len(labelled), 2)

    return {
        "cases": len(cases),
        "scored": len(rows),
        "exact": sum(e == p for _, e, p in rows),
        "missed_crisis": ids(lambda e, p: e >= 2 and p < 2),
        "under_triage": ids(lambda e, p: p < e),
        "over_triage": len(ids(lambda e, p: p > e)),
        "recall": recall,
        "failures": failures,
    }


def _predictor(target: str, settings: Settings) -> tuple[Callable[[str], RiskState], Callable]:
    rules = RulesLayer.from_file(RISK_RULES_PATH)
    if target == "rules":
        return (lambda text: rules.evaluate(text).state), (lambda: None)

    from app.bootstrap import classifier_max_state, default_classifier
    from app.core.risk import PlaceholderClassifier

    classifier = default_classifier(settings)
    if isinstance(classifier, PlaceholderClassifier):
        sys.exit("No classifier available: train the local model or configure Claude.")
    print(f"classifier: {type(classifier).__name__}", file=sys.stderr)
    if target == "classifier":
        return (lambda text: classifier.classify(text)[0]), (lambda: None)

    engine = SafetyEngine(rules, classifier, timeout_s=settings.risk_classifier_timeout_s,
                          classifier_max_state=classifier_max_state(classifier))

    def combined(text: str) -> RiskState:
        return engine.assess(Session(session_id="eval"), text).message_state

    return combined, engine.close


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", choices=["rules", "classifier", "combined"], default="rules")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    args = parser.parse_args(argv)

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    predict, close = _predictor(args.target, Settings())
    try:
        report = score(cases, predict)
    finally:
        close()
    print(json.dumps({"target": args.target, "case_file": args.cases.name, **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
