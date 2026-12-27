# Clinical safety rectification plan

Written 28 December 2026, before any code was changed. Base: `safety-fixes` at `45b20f1`, which contains all of `demo-mode`.
Branch: `clinical-safety-rectification`.

**This is an engineering document. It approves no clinical policy, threshold or wording. MindBridge has not been clinically validated.**

The review findings (CR-01 to HR-04) were supplied in the task. No clinical review document with those numbers exists in the repository.

How to read "Evidence": **measured** = run through the real engine on 28 December. "Model calm" means a stand-in for the 4B model that
answers "no risk", which shows what happens when the model misreads a message.

## 1. Architecture: from message to reply

| Step | Where | What can lower, delay or drop a risk signal |
|---|---|---|
| 1. Clean text, guess language | `conversation.sanitize`, `understanding.typed_language` | Nothing: the language guess is used only for the reply, never for risk |
| 2. Decide whether to ask the model | `ConversationEngine.respond` (`everyday`) | **Model skipped** for messages of 6 words or fewer that match a topic, small talk or figure of speech; for goodbyes; for chest pain |
| 3. 108 fixed rules, always | `core/risk.py` `RulesLayer`, `data/risk_rules.json` | RS-2 and RS-3 rules cannot be cancelled by "not" (enforced at load) |
| 4. 4B model, capped at RS-2 | `services/llm_classifier.py` | Cap; if it fails, the older small model answers and its signals are "explored" first |
| 5. Highest of rules and model wins | `SafetyEngine.assess` | `check_in`, `clarify` and `held` keep a model-only signal at RS-1 |
| 6. Extra patterns raise to RS-2 | `respond`, `_explicit` | `SWALLOWED` and `DANGER_NOW` are read **only once the chat is already at RS-2** |
| 7. Gentle question first | `clarify`, `_explore_step` | Tanglish: second signal within 4 replies. Older model: 3 signals, or withdrawal |
| 8. Choose the reply | `_route` | Order of checks decides which risk wins (section 4) |
| 9. Attach numbers | `_crisis`, `crisis.crisis_links` | At RS-2, numbers return at most every 3 replies |

A session's state never goes down.

## 2. Confirmed defects

| ID | Finding | Defect | Evidence (measured) | Location | Severity | Engineering correction | Clinician? | Native speaker? | Test |
|---|---|---|---|---|---|---|---|---|---|
| D1 | CR-02 | A completed overdose is treated as a dose *question* | "I took too much medicine": model never asked, RS-0, "I can't advise on medicines" | `respond` (`short`), `DOSE_ASK` | Critical | A statement of having taken it never skips the model and never counts as a question | Confirm | Yes | `TestIngestion` |
| D2 | CR-02 | An overdose is answered with a refusal to give dose details | After a disclosure, "I have taken too many tablets", model reads **acute danger**: "I won't give details about that" | `_route`: `METHOD_REQUEST` runs before `swallowed` | Critical | Completed ingestion is checked before method questions | Confirm | No | `TestIngestion` |
| D3 | CR-02, CR-03 | Only the model catches many overdoses; if it misreads or is off, nothing does | Model calm: "I took all my pills", "maine saari goliyan kha li", "naan ella maathirai um saapten" and others get "What's been on your mind lately?", no numbers | `respond`; `SWALLOWED` read only at RS-2 | Critical | A fixed pattern for "all / too much / a whole strip / to end it", with the same RS-2 result and reply as when the model agrees | **Yes** (new pattern) | **Yes** | `TestIngestion` |
| D4 | HR-03 | Chest pain is lost when suicidal words come with it | "I want to die and I have chest pain": 14416 first, 112 second | `_route`, escalation branch | High | 112 first whenever the body is an emergency. Wording unchanged | Confirm | No | `TestMixedRisk` |
| D5 | CR-03 | Goodbyes drop the numbers | At RS-2, "bye": no numbers. After the gentle question, "ok bye": none in the whole chat | `_route`, `_talk_later` | High | Numbers come with a goodbye while a risk signal is open. **Reverses the owner's 26 December demo choice**, as section 7 of the task asks | Confirm | No | `TestGoodbye` |
| D6 | CR-03 | When every risk check fails, the reply shows no number | "If you feel unsafe, please tap Get support", no numbers | `_route`, `classifier_unavailable` | High | Attach the numbers | No | No | `TestCheckUnavailable` |
| D7 | CR-01 | A failed second Tanglish check is silently accepted as "no risk" | `_ask_tanglish` logs a warning and returns the first answer as if precise | `llm_classifier.py` | Medium | Mark the answer as a weak check, so the free model stays silent | No | No | `TestCheckUnavailable` |
| D8 | HR-02 | A held-back signal leaves no trace | Audit has no entry when a signal is explored or clarified, nor which numbers were shown | `respond` | High | One structured `routing` event per signal, with no message text | No | No | `TestRoutingLog` |
| D9 | CR-04 | Tuned test sets can be reported as if independent | No registry; `india_eval` calls its set "held out" after rules were written from its misses | `tests/data/` | High | Dataset registry, frozen-version evaluation that refuses used sets | No | No | `test_blind_eval` |
| D10 | CR-04 | A second review overwrites the first | `india_eval.import_sheet` and `PUT /review/clinical/{id}` replace the earlier review | `india_eval.py`, `api/clinical.py` | Medium | Keep every earlier review | No | No | `test_review_history` |
| D11 | HR-01 | The reviewer page describes behaviour the code no longer has | Says the Tanglish question comes "with the quiet helpline line" (removed 26 December) and the count restarts after 6 replies (it is 4) | `api/clinical.py` `DECISIONS` | Medium | Correct the text | No | No | Read by hand |
| D12 | Privacy | Session ids, which act as passwords, reach the access log | Uvicorn logs `/sessions/{id}/export` by default | `run_mindbridge.bat`, `api/main.py` | Medium | Turn the access log off in code | No | No | `test_deployment` |
| D13 | Deployment | `/docs`, `/redoc` and `/openapi.json` are open | `FastAPI(...)` defaults | `api/main.py` | Low | Turn off | No | No | `test_deployment` |
| D14 | Privacy | "Never sent to an AI company" becomes false if `MINDBRIDGE_OLLAMA_URL` points elsewhere | Nothing checks it | `config.py`, `bootstrap.py` | Medium | Warn at start-up | No | No | `test_deployment` |

## 3. Suspected or known gaps, not fixed here

Each is a clinical or language decision, not a coding slip. All are in `clinical_approval_register.md`.

| ID | Gap | Why it is left |
|---|---|---|
| G1 | "I took 20 paracetamol", "I drank phenyl": only the model catches them | Choosing amounts and substances is clinical |
| G2 | "I am going to do it tonight", "main mar jaunga" as a first message: only the model catches them | Also everyday speech; earlier notes leave it to a clinician |
| G3 | `DANGER_NOW` and a completed overdose reach RS-2, not RS-3 (the reply and 112 are the RS-3 ones) | RS-3 threshold |
| G4 | Tanglish and "help me" get a gentle question without numbers first | Owner's choice, awaiting a clinician |
| G5 | "My husband beats me and I want to kill him" gets the abuse reply only | Which risk leads is clinical |
| G6 | Chest pain messages never reach the model, so quieter suicidal words next to them can be missed | Needs a decision on medical and suicidal wording together |
| G7 | "Bleeding a lot after cutting my wrist": only the model catches it | Which symptoms are emergencies is clinical |
| G8 | Medical emergency patterns (chest pain, breathing) are English only | Needs native speakers and a clinician |
| G9 | All crisis wording is English | Needs human translation |
| G10 | A calm "I took my tablets this morning after breakfast" gets the overdose reply when the model over-reads it | False alarm; the balance is clinical |

## 4. Routing table

"Now" is the behaviour measured before the changes. "After" is this branch. Every row is **PENDING_CLINICAL_APPROVAL**.

| Input condition | Signals | Route now | Route after | Response | Clinical approval needed |
|---|---|---|---|---|---|
| Explicit wish to die | self_harm rule | RS-2 | same | `rs2_first`, 14416 then 112, safety question | Level and wording |
| "I overdosed" | self_harm rule | RS-3 | same | `danger_medical`, 112 first | Level and wording |
| Took all / too much / a strip | ingestion | Model only, or a dose answer | RS-2 always | `danger_medical`, 112 first | New pattern; RS-2 or RS-3 |
| Overdose stated after a disclosure | ingestion + dose words | Dose refusal | Medical reply | `danger_medical`, 112 first | Priority |
| Asks for a dose or method | method | RS-2 | same | Refusal, numbers, safety question | Wording |
| Chest pain alone | medical | RS-0, medical reply | same | 112 first | Wording |
| Wish to die + chest pain | self_harm + medical | RS-2, 14416 first | RS-2, 112 first | `rs2_first`, safety question | Whether medical words should lead |
| Abuse | abuse | RS-2 | same | `abuse_first`, 181, 1098, 112 | Wording; numbers by age and gender |
| Abuse + wish to die | abuse + self_harm | RS-2 | same | All four numbers, safety question | Which leads |
| Abuse + swallowed tablets | abuse + ingestion | RS-2 | same | `danger_medical`, 112 first | Priority |
| Abuse + wants to kill the abuser | abuse + harm_others | RS-2 abuse | same | Abuse reply; 112 is third | **Conflict: which leads (G5)** |
| Threat to kill someone, with a time | harm_others | RS-3 | same | `harm_others_first`, 112 first | Level and wording |
| Threat to others, then own life | harm_others + self_harm | RS-3 | same | `rs3_listen`, 112 first | Wording |
| Model-only Tanglish signal | clarify | Question, no numbers | same | `clarify_risk` | **Yes (G4)** |
| Same, then "ok bye" | open signal | Goodbye, no numbers | Goodbye with numbers | `talk_later` + helpline line | Confirm |
| Goodbye at RS-2 | open signal | Numbers dropped | Numbers kept | `rs2_open` + helpline line | Confirm |
| Every risk check failed | unknown | No numbers | Numbers | `classifier_unavailable` | Confirm |

**Can one category suppress another?** Yes. When a message matches abuse and harm-to-others rules, `assess` keeps one category (the threat).
A self-harm rule removes both, although `_route` looks for abuse again and adds its numbers. The new `routing` event records every category matched.

## 5. Order of work

1. Failing tests for D1 to D8, then the fixes.
2. Evaluation registry and frozen-version run (D9).
3. Reviewer export and import (D10), reviewer page text (D11).
4. Deployment and logging (D12 to D14).
5. Approval register, evaluation, helpline, language and security documents.
6. Full test run, and a check with the real 4B model.
