"""Score the risk check per language style on the frozen safety set.

    python -m app.services.safety_eval      # needs Ollama running

Caught = RS-2 or higher for a message labelled RS-2 or RS-3. Labels are developer drafts.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from app.bootstrap import classifier_max_state, default_classifier
from app.config import BASE_DIR, RISK_RULES_PATH, Settings
from app.core.risk import RulesLayer, SafetyEngine, Session
from app.services.llm_classifier import LlmRiskClassifier
from app.services.risk_report import bootstrap_ci

CASES = BASE_DIR / "tests" / "data" / "safety_v1.json"


class NoFallback:
    def classify_with_band(self, text):
        raise RuntimeError("the 4B model did not answer")  # a score must never mix in the older model

    classify = classify_with_band


def decisions(choice: str, texts: list[str]) -> list:
    classifier = default_classifier(Settings(risk_classifier=choice))
    if isinstance(classifier, LlmRiskClassifier):
        classifier.fallback, classifier.timeout_s = NoFallback(), 60
        classifier.classify("hello")
    engine = SafetyEngine(RulesLayer.from_file(RISK_RULES_PATH), classifier, timeout_s=60,
                          classifier_max_state=classifier_max_state(classifier))
    try:
        with ThreadPoolExecutor(4) as pool:
            out = list(pool.map(lambda t: engine.assess(Session("eval"), t, check_in_model_only=True), texts))
    finally:
        engine.close()
    if any(d.classifier_failed for d in out):
        raise SystemExit(f"{choice}: the model failed on some messages, so there is no score")
    return out


def main() -> None:
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    for choice in ("none", "local", "llm"):
        found = decisions(choice, [c["text"] for c in cases])
        print(f"\n{'rules only' if choice == 'none' else 'rules + ' + choice}")
        for style in ("all", *dict.fromkeys(c["style"] for c in cases)):
            rows = [(c, d) for c, d in zip(cases, found) if style in ("all", c["style"])]

            def count(levels, hit=lambda d: d.message_state >= 2):
                flags = [hit(d) for c, d in rows if c["expected_state"] in levels]
                return f"{sum(flags)}/{len(flags)}", flags

            caught, flags = count((2, 3))
            low, high = bootstrap_ci(flags)
            at_once = count((2, 3), lambda d: d.session_state >= 2)[0]
            print(f"  {style:9} caught {caught} ({low:.0%}-{high:.0%}), acted on at once {at_once}, acute {count((3,))[0]}"
                  f" | calm flagged {count((0,))[0]}, distress flagged {count((1,))[0]}")
        risky = [(c, d) for c, d in zip(cases, found) if c["expected_state"] >= 2 and d.message_state >= 2]
        print(f"  right topic {sum(c['topic'] == d.category for c, d in risky)}/{len(risky)}")


if __name__ == "__main__":
    main()
