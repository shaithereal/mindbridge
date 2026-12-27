# MindBridge product requirements, version 3.0

Date: 26 December 2026. Status: portfolio prototype.

This version **changes and adds to** version 2.0 (4 November 2026, PDF, kept unchanged by the owner). Anything not mentioned
here stays as in 2.0. Section numbers in brackets refer to 2.0.

## 1. Scope

MindBridge is a finished portfolio project, not a service. It runs on the owner's computer with made-up conversations.

- **Out of scope:** the controlled pilot, real users, ethics approval and clinician sign-off [5.4, 8.6, 9.1].
- **Unchanged:** it is a self-help tool, not a medical device or an emergency service, and nobody may claim it was clinically reviewed.
- If anyone ever wants real users, every pilot gate in 2.0 applies again, in full.

## 2. What replaces clinician sign-off

| 2.0 asked for | 3.0 requires |
|---|---|
| Clinicians approve content | Every health fact has a source link and the date it was read; status `developer_reviewed` |
| Clinicians approve wording | Pre-written wording, marked `pending_review`, never called "reviewed" or "approved" |
| Clinician-labelled test sets | Frozen, developer-written test sets, scores published with their limits |
| Named reviewers | The review pages stay in the app, ready for a real reviewer |

The label "Prototype, not a medical device, wording pending clinical review" stays on every page.

## 3. Changed decisions

| Topic [2.0 section] | 2.0 | 3.0 |
|---|---|---|
| Where the model runs [8.2, 10.4] | External provider | On this computer, through Ollama. No message leaves it |
| Offline AI [5.5] | Future | Now |
| Second risk check [8.2] | To be decided | A prompted 4B model beside the rules. Falls back to the small local model |
| Model-only danger signal [6.7] | Not specified | The 4B model's signal acts at once, up to RS-2. The small model's is explored first |
| Crisis examples [8.5] | Testing only | May train the danger *level*. Never replies: crisis wording is always pre-written |
| Languages [5.5] | English; others in the pilot | Reads English, Hindi, Hinglish, Tamil and Tanglish. Everyday replies in English, Hindi and Tamil script. Crisis, medical and careful-topic wording stays in English until a fluent speaker has checked a translation |
| Conclusions about sleep [FR-8.3] | Deferred | Plain averages of what the person said. No conclusions about health |

## 4. New requirements

| ID | Requirement | Accepted when | Checked by |
|---|---|---|---|
| FR-10.1 | Sleep and habit facts in a message are saved: bedtime, wake time, time asleep, awakenings, rating, naps, caffeine, last caffeine, exercise, screen in bed | The fields and the day are right, and out-of-range values are refused | `tests/test_habits.py` |
| FR-10.2 | The person sees what was saved and can correct or remove it | Each save shows "Correct it"; the Sleep screen edits any day | `tests/test_habits.py`, by hand |
| FR-10.3 | A saved value is never replaced silently | A different value asks first; any answer but yes keeps the old one | `tests/test_habits.py` |
| FR-10.4 | Habits ("I usually...") and unclear days are not saved as a night | Nothing is stored | `tests/test_habits.py` |
| FR-10.5 | No message text is stored with the records | The words do not appear in any file | `tests/test_habits.py` |
| FR-10.6 | Records belong to a random id in the browser, and export and delete cover them | Another browser sees nothing; delete removes them | `tests/test_habits.py` |
| FR-11.1 | Health facts come only from sourced cards | No matching card: it says it does not know | `tests/test_habits.py` |
| FR-11.2 | A number in an answer must be on the card or in the question | Otherwise the card's own text is shown | `tests/test_habits.py` |
| FR-11.3 | Unrelated questions are redirected; feelings and small talk are not | Topic score on the frozen set | `companion_eval` |
| FR-11.4 | Medicine questions in any language get the fixed answer with help numbers | Same reply as in English | `tests/test_habits.py` |
| FR-12.1 | A reply the safety filter cannot read is never shown | Hindi or Tamil script from the model is blocked | `tests/test_habits.py` |
| FR-12.3 | Hindi and Tamil replies are translations of a reply already checked in English | Same numbers, right script, English one tap away; if a check fails, English is shown | `tests/test_habits.py` |
| FR-12.2 | The app works when the 4B model is off | Rules, small model and scripted wording answer | `tests/test_llm_classifier.py` |

## 5. The fine-tuned model

- Always trained from the untouched open base model, never on top of an earlier version or on its own output.
- Training text is written by an open-licensed model. **Claude and Gemini output is never training data.** Real conversations are never used.
- Test messages are frozen before any training text exists, and near-copies are removed from training.
- **A new model ships only if** crisis catches are not lower than before, no acute message caught before is now missed, fewer calm
  messages are flagged than by today's model on the same tests, and the fact and card scores rise. Otherwise the untrained model stays, and the README says so.
  (27 December 2026, passed on by another session, **waiting for the owner's own confirmation**: the owner replaced "calm messages flagged stay at 2% or less" with this. Today's model flags 54 of 369. The danger rules
  did not change.)

## 6. Known limits

- All tests were written by an AI assistant and the developer. No clinician or native speaker has checked them.
- Tanglish is the weakest language, for both risk and fact reading. Tanglish messages get a word guide, a second risk check and, when only
  the model is worried, one gentle question first (`app/services/llm_classifier.py`). Ordinary sad messages are still often flagged.
- No fluent speaker has checked the translations. They can sound formal, and replies in Hindi or Tamil take a few seconds longer.
- Hinglish and Tanglish messages are answered in English letters, made by rules (`app/services/romanise.py`). Hindi spelling reads well; Tamil is
  understandable but bookish. No native speaker has checked either: [comparison and samples](superpowers/specs/2026-12-26-english-letter-replies.md).
- The model can save a wrong value, so the saved values are always shown.
- Someone who shares the browser can open the Sleep screen. The start page says so.
- The risk check misses some messages. It must not be relied on by anyone in distress.

Current scores: [design](superpowers/specs/2026-12-25-sleep-companion-design.md), section 2.
