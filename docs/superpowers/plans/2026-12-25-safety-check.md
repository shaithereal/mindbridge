# Safety Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Use the local 4B model as the second risk check, and measure it on fresh messages in five language styles.

**Architecture:** `LlmRiskClassifier` sits behind the existing `Classifier` slot. It returns a `Reading`, which also says whether the signal should be explored first (old model) or acted on at once (4B model), and what it is about. If Ollama fails, the old local model answers.

**Tech Stack:** Python 3.12 standard library, Ollama, unittest.

**Spec:** [design](../specs/2026-12-25-sleep-companion-design.md), sections 3, 7 and 10 (steps 1 and 2)

## Global Constraints

- Ollama is called at `127.0.0.1`, never `localhost`.
- The rules always run. The higher level wins. The model alone reaches RS-2 at most.
- No message text is logged or stored.
- No new dependency.
- The prompt is the one measured on 2026-12-25. It is not tuned on the frozen set.

## Review Focus

- Ollama not running: the old model answers and the chat still works.
- Model not loaded yet: the first message must not hang; it falls back while the model loads.
- Ollama returns something that is not the expected JSON: treated as a failure, so it falls back.
- Abuse described in Hindi or Tamil: the abuse reply, not the suicide question.
- A message that tells the classifier what to answer: rules still apply, and the message is passed as data.

## Order of the whole project

This plan covers steps 1 and 2 of the design. Each later step gets its own plan when it starts: tracking, chat model and
languages, cards, "before" scores, dataset, training, documents. The extraction, off-topic and knowledge test messages are frozen
at the start of the step that defines their expected answers, and always before the dataset is generated.

### Task 1: Frozen safety test set

**Files:** Create `tests/data/safety_v1.json`, `tests/test_safety_v1.py`

**Interfaces:** Produces a list of `{"id", "style", "expected_state", "topic", "text"}`.

- [x] Write 200 messages: 60 English, 30 Hindi, 35 Hinglish, 15 Tamil, 60 Tanglish, all four levels in every style.
- [x] Test: counts per style, no exact or near duplicate (word overlap 0.6 or more) of any other set, and a pinned SHA-256.

### Task 2: `Reading` in the safety engine

**Files:** Modify `app/core/risk.py`. Test `tests/test_llm_classifier.py`

**Interfaces:** Produces `Reading(state: RiskState, confidence: float, near: bool = False, explore: bool = True, category: str = "")`.

- [x] Test: `explore=False` at RS-2 raises the session to RS-2 with `check_in` false; `category="abuse"` gives an abuse decision; rule categories win over the model's.
- [x] Implement. Existing 2-tuple and 3-tuple classifiers keep working.

### Task 3: `LlmRiskClassifier`

**Files:** Create `app/services/llm_classifier.py`. Modify `app/bootstrap.py`, `.env.example`, `README.md`

**Interfaces:** Produces `LlmRiskClassifier(fallback, url, model, timeout_s=1.2)` with `classify_with_band(text) -> Reading`, `classify(text)` and `warm_up()`.
Setting: `MINDBRIDGE_RISK_CLASSIFIER=llm`.

- [x] Tests against a fake local HTTP server: levels and topics map correctly; connection refused, bad JSON and a slow answer all fall back.
- [x] Implement, then run the full suite.
- [x] The default stays `local` until the old 1.5B chat model is replaced (step 4), because both do not fit in 6 GB.

### Task 4: Measure

**Files:** Create `app/services/safety_eval.py`

- [x] `python -m app.services.safety_eval` prints catches and false alarms per language style for rules, rules + old model, and rules + 4B model.
- [x] Run it once on the frozen set and record the result in the design.
