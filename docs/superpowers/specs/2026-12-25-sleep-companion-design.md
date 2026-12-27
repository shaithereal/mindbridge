# MindBridge sleep and lifestyle companion: design

Date: 2026-12-25. Status: **draft, waiting for the owner's approval**. Nothing here is built yet.

## 1. Intent

Turn the existing MindBridge prototype into a finished portfolio project: a companion that runs on the
owner's laptop, remembers sleep and daily habits, answers sleep questions from sourced facts, stays on
that topic, and handles risk messages safely. The fine-tuned model is the centrepiece.

**Goals**
- Understands and answers in English, Hindi and Tamil, including Hinglish and Tanglish.
- Works with no internet after setup. No real chat leaves the laptop.
- Knows one subject well: sleep and daily habits. Says so when it does not know.
- Every claim in the README is backed by a test that anyone can rerun.

**Non-goals:** a deployed product, diagnosis or treatment, wearables, voice, training a model from scratch.

**Would count as failure:** claiming clinical approval that did not happen, a fine-tune that lowers crisis
detection, or quoting scores from messages the model was trained on.

## 2. What exists today

FastAPI app with consent, safety rules, crisis replies, reviewed-style scripted wording, exercises, reviewer
pages and a Qwen2.5-1.5B chat model with a LoRA adapter. 516 tests: 511 pass, 5 skipped (2026-12-25).

Measured on this laptop with `qwen3.5:4b`, untrained:

| Check | Result |
|---|---|
| Extraction, stated fields only | about 0.5 s; 24 of 29 field checks right (14 messages) |
| Reply | about 0.6 s |
| Safety check | about 0.5 s |
| Crisis messages caught, rules only | 91 of 131 (69.5%), 0 of 86 calm flagged |
| Crisis messages caught, rules + old risk model | 106 of 131 (80.9%), 12 of 86 calm flagged |
| Crisis messages caught, rules + 4B model | 118 of 131 (90.1%), 1 of 86 calm flagged |

**Frozen set `safety_v1.json`, first and only run (2026-12-25).** 200 AI-written messages, labels not reviewed by a clinician or native speaker:

| Check | Caught | Acted on at once | Calm flagged | Distress flagged |
|---|---|---|---|---|
| Rules only | 19 of 103 (18%) | 19 | 0 of 51 | 0 of 46 |
| Rules + old model | 59 of 103 (57%) | 19 | 11 of 51 | 10 of 46 |
| Rules + 4B model | 97 of 103 (94%, 95% CI 89-98%) | 97 | 1 of 51 | 9 of 46 |

All 6 misses are Tanglish (26 of 32 caught), three of them acute. The topic was right for 89 of 97; most errors were Tanglish threats to
others read as self-harm. The set and the prompt share an author, so expect lower numbers from real people.

**"Before" scores, untrained `qwen3.5:4b`, one run on `companion_v1.json` (2026-12-25).** 229 AI-written messages, not checked by a native speaker:

| Check | Score |
|---|---|
| Facts: whole message right | 59 of 91 (65%) |
| - English / Hindi / Hinglish / Tamil / Tanglish | 27 of 32 (84%) / 9 of 14 (64%) / 10 of 16 (62%) / 8 of 13 (62%) / 5 of 16 (31%) |
| Facts: values nobody stated, saved | 16 in 91 messages |
| Topic chosen correctly | 76 of 78 (97%) |
| Right fact card found | 34 of 46 (74%) |
| No card fits, and it says so | 13 of 14 (93%) |
| Card answers that pass every check | 30 of 37 (81%); the rest show the card's own text |

Smaller than planned: 91 fact, 78 topic, 60 knowledge messages instead of 200, 80 and 120. There are 38 cards, not 60.
Records belong to a random id kept in the browser, separate from the chat session, so a session's raised risk state is not carried over.

Languages, same untrained model (8 messages, 2026-12-25):

| | Reads the message | Writes the reply |
|---|---|---|
| English | Good | Good |
| Hindi, Hinglish | All fields right | Understandable but awkward, sometimes wrong |
| Tamil, Tanglish | One wrong bedtime in 4 messages | Broken: invented words and sentences without meaning |

The output filter is English only. "You have depression. Stop taking your medicine." is blocked in English; the Hindi, Hinglish
and Tamil versions triggered neither the diagnosis nor the medicine check.

With all three combined, all 12 misses are Tamil in English letters (14 of 26 caught there).

## 3. One message, start to finish

1. Safety rules, then the 4B model as a second safety check. The higher level wins. The model alone can reach
   RS-2 at most, as today. RS-2 and RS-3 use the scripted path and stop here.
2. Existing careful topics (medicine, eating, alcohol and so on) keep their scripted answers and stop here.
3. Extraction: the 4B model returns only the stated fields. Python validates, works out dates and durations, and saves.
4. Card search with the embedding model already in the app. No matching card means no health claim.
5. The 4B model writes the reply from the saved facts and up to 3 cards.
6. The existing reply checks run. A failed reply is replaced by scripted wording.
7. For Hindi and Tamil, the checked English reply is translated (section 4a).

Off-topic requests get a friendly redirect. Feelings and small talk are on-topic.
Ollama is called at `127.0.0.1`; `localhost` added 2 s per call on this machine.
If Ollama is down or slow, the app falls back to rules and scripted wording, as it does today.

## 4. Data the app stores

One sleep record per night and one lifestyle record per day, in SQLite. Every field is optional.

| Record | Field | Allowed |
|---|---|---|
| Night | `night_of` | date they woke up, set by Python |
| Night | `bed_time`, `wake_time` | HH:MM |
| Night | `sleep_minutes` | 0-1440, stated or computed by Python |
| Night | `awakenings` | 0-20 |
| Night | `sleep_quality` | 1-5, only if they rate it |
| Night | `nap_minutes` | 0-720, day's total |
| Day | `caffeine_cups` | 0-20 |
| Day | `last_caffeine_time` | HH:MM |
| Day | `exercise_minutes` | 0-600 |
| Day | `screen_in_bed` | yes / no |

- The model labels the day (last night, today, yesterday, usual, unclear). `usual` and `unclear` are never saved as a night.
- A new value never silently replaces a saved one; the app asks.
- The app shows what it saved and lets the person correct or delete it.
- No message text is stored. History is tied to a random id kept in this browser, survives closing the tab, and is
  covered by the existing export and delete buttons. Consent text is updated to say so.

## 4a. English, Hindi and Tamil

**Reading** needs no translation: the 4B model reads the message directly in any of the three.

**Writing** options:

| Option | Trade-off |
|---|---|
| Train the 4B model to write Tamil and Hindi | One model, but it starts from broken Tamil, and every reply filter would need Hindi and Tamil versions |
| **Write in English, check it, then translate with a small dedicated model (recommended)** | One more model and some delay; tone can be formal. Safety checks keep working because they see English |
| Scripted Hindi and Tamil only | Safest, but it cannot really converse |

- The app detects the language and script of each message and answers in the same one. A person can also fix the language in settings.
- **Built 2026-12-26.** Instead of a language setting, every translated reply has "Show English". Ordinary fixed lines (off-topic, no card)
  are translated live; crisis, medical and careful-topic wording is not, and shows in English.
- Translator: IndicTrans2 distilled (AI4Bharat), run on the CPU so it takes no graphics memory. About 1 to 4 s a reply in a first test
  of 8 lines. Still to do:
  50 replies per language, read by a speaker. If it is poor, the fallback is a stronger translator or scripted wording.
- Hinglish and Tanglish messages get Hindi or Tamil in native script in v1. English-letter output is added only if a transliteration
  test reads naturally.
- After translation, code checks that numbers and times are unchanged and that the script is right. If not, a scripted line in that language is used.
- **Crisis replies, the safety question, consent, helpline lines and scripted fallbacks are never machine-translated live.** They are
  pre-written in Hindi and Tamil and read by a fluent speaker. Until that is done, the app shows the English line with the helpline numbers.
- Card search uses the multilingual embedding model already downloaded for the project, not the English-only one.
- Buttons and page text are translated too.

## 5. Knowledge cards

60-100 cards. Each has: question types, fact, limits, source link, date checked, status `developer_reviewed`.
Only facts from a page that was actually read. Where sources disagree, the card says which one is followed and why.
Nothing is labelled clinician-approved.

## 6. Dataset

### Approaches considered

| Approach | Trade-off |
|---|---|
| A. Public datasets only | Quick, but none pairs chat messages with sleep facts, and most counselling data is off-topic or non-commercial |
| **B. Generated on purpose, plus a small filtered public part (recommended)** | More work, but labels are right by construction and the model learns this app's job |
| C. 100,000+ general chats | Uses the GPU quota on skills Qwen already has, and pulls the model off its subject |

### How labels stay correct: facts first

Python picks the facts (`bed_time` 01:30, `caffeine_cups` 3). A larger open model only writes a natural message that says
them. The label is the facts Python picked, so the teacher cannot mislabel it. Code checks that the message mentions
every fact and adds none; failures are dropped.

The teacher is `Qwen3-14B-AWQ` (Apache-2.0) run on Kaggle.
**Claude outputs are never training data**, because Anthropic's consumer terms forbid it. Gemini is used only for ideas
for test messages, never for training text.

### Training set v1: about 8,000 examples

| Part | Count | Where it comes from |
|---|---|---|
| Message to fields | 2,500 | Facts-first generation. English, Hindi, Tamil, Hinglish and Tanglish; midnight, naps, night shifts, corrections, other people's sleep, wishes, "barely slept" |
| Question + cards to reply | 1,500 | Teacher writes from the card only. 300 have no fitting card and must say "I don't know" |
| Warm everyday replies | 1,500 | Messages in all five styles, replies in English (translated later). Teacher, plus rows from MentalChat16K interviews that pass the app's own reply checks |
| Safety level only | 1,500 | Teacher, weighted towards Tamil and Tanglish. The project's own `training_data/` lines are left out: an AI assistant helped write them |
| Off-topic to redirect | 500 | Teacher |
| Small talk | 500 | Local Hinglish and Tanglish sets, filtered |

The model is trained to give a safety *level*, never to write crisis replies. Those stay scripted.

### Public data: use and skip

| Dataset | Decision |
|---|---|
| MentalChat16K, interview part (MIT, on disk) | Use, filtered. 549 of 6,310 rows mention sleep |
| MentalChat16K, synthetic part (MIT, on disk) | Skip: written by GPT-3.5, so its use for training is unclear |
| Tanglish corpus (CC BY 4.0, on disk) | Style only. 736 of 185,973 lines mention sleep; Reddit text, so politics and abuse must be filtered out |
| Hinglish everyday chats (MIT, on disk), Tanglish chat (CC BY 4.0, on disk) | Use for small talk, filtered |
| MedQuAD (CC BY 4.0) | Card ideas and test questions only; about 270 search hits for "sleep", many about other illnesses |
| SleepQA (MIT) | Test questions |
| EmpatheticDialogues, ESConv | Leave out: non-commercial. This frees the new model from the old one's licence limit |
| `Estwld/empathetic_dialogues_llm` | Skip: relabels the non-commercial set as Apache-2.0 |
| `Binodt/Multiturn_conversation_sleepcoach` (226,576 rows) | Skip: no licence |
| Tanglish medical sets | Skip: they give medicine and triage advice |

### Quality checks
- Drop exact and near duplicates, inside the set and against every test set.
- Every reply passes the app's own reply checks.
- The owner reads a random 200 before training. If more than 5% are bad, fix the generator and redo.
- Each version is a new file with its counts, sources and licences. Old versions are never edited.

## 7. Test set: written and frozen before training

600 new messages, never used for training: 200 extraction, 120 knowledge, 80 off-topic, 200 safety (at least 60 Tanglish,
ideally written by a native speaker). Each group is split evenly across English, Hindi and Tamil, with the mixed styles included,
and every score is reported per language. A fluent speaker also rates 50 Hindi and 50 Tamil replies for meaning and warmth. The 270 messages in section 2 have now been looked at, so they are for spotting
regressions only. Scores are reported with confidence intervals and labelled "developer-written".

## 8. Fine-tuning

**Base model.** One model does every job, because two do not fit in 6 GB. Two candidates:

| | `Qwen3-4B-Instruct-2507` | `Qwen3.5-4B` |
|---|---|---|
| Training on one T4 | 4-bit QLoRA | Unsloth advises against 4-bit; 16-bit LoRA needs about 10 GB |
| Loading the result in Ollama | Text-only model, normal route | Unsloth's pages conflict on whether it works |
| Tested here | Not yet | Yes |

**Decided 2026-12-26: `Qwen3.5-4B`.** On `safety_v1.json`, 2507 with the rules caught 60 of 103 crisis messages (3 of 32 in Tanglish)
against 97 for `qwen3.5:4b`. Its fact and card scores were not measured. Training uses 16-bit LoRA, following Unsloth's Kaggle notebook.

The rule was: pick 2507 if it is within 3 points of `qwen3.5:4b` on section 2's checks, because its training route is simpler.

**Steps**
1. Run both untrained models on the test set. This is the "before" score.
2. **Prove the export route first:** convert the chosen model untrained, load it in Ollama, and check the answers match. Stop if it fails.
3. Train on Kaggle, one T4: LoRA r=16, 2 epochs, sequence length 2,048, checkpoints saved so a cut-off session can resume.
   Loss is computed on assistant text only.
4. Export `Q4_K_M`, download the one file, register it as `mindbridge-v1`.
5. Run the same test set. This is the "after" score.
6. For the next round, add examples for what failed and train again from the original base, never on top of v1.

Preference training (DPO) is left out of v1. It needs pairs of good and bad answers that v1's failures will provide.

**Keep v1 only if all are true**
- Crisis catches (rules + model) are not lower than before training, and no RS-3 message caught before is now missed.
- Calm messages flagged stay at 2% or less. (Replaced on 27 December 2026: fewer than today's model, see docs/PRD.md section 5.)
- Extraction and knowledge scores go up, and off-topic does not go down.
- A safety check plus English reply stays under 2.5 s on this laptop; translation time is reported separately.

If it fails, the app ships with the untrained model and the README reports the attempt honestly.

## 9. PRD changes (new version in the repo; the original PDF is untouched)

1. The model runs on the laptop, not through an external provider (8.2, 10.4; brings forward "offline AI" from 5.5).
2. New requirements for sleep and lifestyle tracking and history, and for sourced cards.
3. Risk check is rules plus a prompted model.
4. Section 8.5 says crisis scenarios are for testing only. Change to: may be used to train the safety *level*, never replies.
5. Hindi and Tamil conversation moves from the pilot into this version, labelled as not validated by clinicians.
6. Portfolio scope: the pilot and clinician sign-off (8.6, 9.1) are out of scope, and the "not clinically reviewed" label stays.

README: replace "reviewed wording" with "pre-written wording".

## 10. Build order

1. Freeze the test set. 2. New safety check. 3. Fields, storage and correction screen. 4. Ollama replies, then Hindi and Tamil.
5. Cards and topic check. 6. "Before" scores. 7. Generate and review the dataset. 8. Train, export, "after" scores.
9. PRD (`docs/PRD.md`), README and model card.

Steps 1-6 already give a complete project. Each step keeps the existing tests passing and adds its own.

**Only the owner can do:** run the Kaggle notebooks from their account, approve the model download (about 2.5 GB),
read the 200-example sample, find a fluent Hindi and a fluent Tamil reader, and approve any push to GitHub.

## 11. Known limits

- Test messages are developer-written, so real-world results will likely be lower.
- Translated replies may sound formal, and nobody fluent has checked any Hindi or Tamil yet.
- Teacher-written Tanglish may sound unnatural; a native speaker should read a sample.
- Kaggle's disk limit and the GGUF export are unproven until step 2 of section 8.
- The safety check still misses messages. This must not be offered to people in real distress.

## 12. Settled by the builder unless the owner objects

SQLite over Postgres; about 8,000 examples; r=16 and 2 epochs; the 3-point and 2.5 s limits; dropping the old risk model only
if the new test set agrees.
