# MindBridge (Prototype)

A wellbeing companion for adults in India. You can chat about anything, big or small: MindBridge
listens, asks about what you share, and, only if you want, suggests small things that may help.
Everything runs on your own machine. **No message is ever sent to an AI company.**

> **Prototype.** Not a medical device, not a therapist, not an emergency service. All wording,
> safety rules and help numbers are marked *pending clinical review*.

## What it does

- **Listens first.** Warm, short replies that acknowledge the feeling and ask one gentle question.
  Ideas and exercises come only when the person asks or agrees.
- **Short guided exercises** (paced breathing with an animated circle, grounding, colour anchoring,
  thought reframing) with a before/after mood check. It learns which exercises help from anonymous
  ratings, never from your words.
- **Remembers within a chat**: the exercises it suggested ("did the breathing help?"), your first name
  (kept in memory only, never saved), and what you have talked about.
- **Safety that stays calm.** Help numbers (Tele-MANAS 14416, emergency 112) appear inside a reply only
  when it is needed: none while it is unsure (only a line pointing to Get support), a small card when risk is possible, clear call buttons when someone is in danger now.
  "Get support" is always at the top.
- **Remembers your sleep and habits** if you mention them, shows what it saved, and lets you correct it.
- **Answers sleep questions from sourced fact cards**, and says so when it has no reliable answer.
- **Careful topics get pre-written wording**, never improvised text: self-harm history, grief after a
  suicide, abuse and dowry pressure, threats to others, eating difficulties, sexuality, drinking,
  workplace harassment, loan-app threats, medical emergencies, medicine and diagnosis questions,
  privacy, and attempts to make it role-play.
- **Hindi, Tamil and Hinglish/Tanglish** crisis wording is covered by the safety rules. Tanglish gets a second check by the 4B
  model, and one gentle question first when only the model is worried.
- **Your data is yours**: download or delete it at any time.

## How a message is handled

```
message ──► safety rules (always) ──► local risk model (not for "idk", insults, figures of speech)
                 │                          │
                 │  sure risk               │  possible risk: gently explore what's going on;
                 ▼                          ▼  repeated hopeless signals ask the safety question
           crisis reply + numbers     companion picks the kind of reply (listen, ask, suggest...)
                                            │
                                            ▼
                         fixed, pre-written answer for careful topics
                         ── or ── the local chat model rewords a plain listening reply,
                                   then every reply is checked; anything cold, blaming, advice-giving,
                                   side-taking, made-up or unsafe falls back to scripted wording
```

| Layer | File | Notes |
|---|---|---|
| Safety rules (RS-0 to RS-3) | `app/data/risk_rules.json`, `app/core/risk.py` | Regex rules; RS-2/RS-3 never cancelled by "not"; no method words in the file |
| Local risk model | `app/services/local_classifier.py` | On-device multilingual embeddings; may only raise to RS-2 |
| Conversation flow | `app/services/conversation.py` | Explore step, crisis replies, fixed answers, careful-topic window |
| Companion wording | `app/services/companion.py`, `app/data/companion_content.json` | All scripted text, exercises follow-ups |
| Understanding | `app/services/understanding.py` | One 4B model call: topic, language and the sleep and habit facts in the message |
| Sleep and habits | `app/services/tracker.py` | One record per day in `var/habits.db`; numbers only, never message text |
| Hindi and Tamil replies | `app/services/translate.py` | IndicTrans2 200M on the processor. Translates only replies already checked in English; crisis, medical and careful-topic wording stays English |
| Fact cards | `app/data/knowledge_cards.json`, `app/services/cards.py` | 38 sourced facts; no matching card means no claim |
| Chat model | `app/services/ollama_chat.py` | `qwen3.5:4b` in Ollama, same reply checks. The older Qwen2.5-1.5B + LoRA (`chat_model.py`) is optional |
| Web app | `app/web/` | Plain HTML/CSS/JS, warm & calm design, light and dark, WCAG AA, strict CSP |

## Run it

Python 3.12. On Windows PowerShell:

```powershell
git clone https://github.com/shaithereal/mindbridge.git
cd mindbridge
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.api.main:create_app --factory --port 8765
```

Open http://localhost:8765. On Windows you can instead double-click `run_mindbridge.bat`, which sets up the environment on first run, starts the server and opens the browser. Without the chat model packages, MindBridge uses its scripted wording only.

For the 4B model (NVIDIA GPU with 6 GB), install [Ollama](https://ollama.com) and run `ollama pull qwen3.5:4b` (3.3 GB).
Without it, MindBridge uses its rules, the small risk model and scripted wording.

For replies in Hindi and Tamil, accept the terms on the
[IndicTrans2 page](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M), then (1.1 GB):

```powershell
.venv\Scripts\pip install torch sentencepiece safetensors
.venv\Scripts\hf download ai4bharat/indictrans2-en-indic-dist-200M --exclude "*.bin" --local-dir var/models/indictrans2-en-indic
```

Without it, replies are in English.

To use the older 1.5B chat model instead (set both settings below to `local`):

```powershell
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements-chat.txt
```

The trained chat model is **included in the repo** (`models/chat_adapter/`, about 70 MB, see its
[model card](models/chat_adapter/README.md)). The base model (Qwen2.5-1.5B-Instruct, about 3 GB) and the
small embedding models download from Hugging Face automatically on first start, so the first start
takes a few minutes. After that, replies take about 2–4 seconds. If the GPU is busy (a game, for
example), the model gets at most 6 seconds and the scripted reply is used instead.

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MINDBRIDGE_DEMO` | off | `1` = demo mode (or double-click `run_demo.bat`): the 4B model talks freely on any topic instead of the pre-written companion wording. Crisis replies, careful topics and the method, medicine and diagnosis checks stay on |
| `MINDBRIDGE_CHAT_MODEL` | `llm` | `llm` = 4B model in Ollama, with habit tracking and fact cards; `local` = older 1.5B model; `none` = scripted wording only |
| `MINDBRIDGE_RISK_CLASSIFIER` | `llm` | `llm` = the 4B model in Ollama, which reads English, Hindi and Tamil and falls back to `local`; `local` = older small model; `none` = safety rules only. On a 6 GB GPU do not combine `llm` with `MINDBRIDGE_CHAT_MODEL=local` |
| `MINDBRIDGE_VAR_DIR` | `var/` | Sessions, audit log, feedback |
| `MINDBRIDGE_CHAT_ADAPTER` | `models/chat_adapter` | Trained chat-model adapter the app uses |
| `MINDBRIDGE_MODEL_DIR` | `var/models` | Embedding model cache |
| `MINDBRIDGE_REVIEW_KEY` | printed at start-up | Key for the reviewer pages |

### Reviewer pages

With the reviewer key (in `MINDBRIDGE_REVIEW_KEY`, or printed in the server window at start-up):

- `/review.html`: test answers to review
- `/clinical.html`: clinician sign-off of wording and decisions
- `/playground.html`: talk to the raw chat model and see which checks each reply fails

## Test it

```powershell
.venv\Scripts\python -m unittest discover -s tests
```

634 tests: safety rules (English, Hindi, Tamil, Hinglish/Tanglish, mixed), the explore step and crisis
replies, fixed answers, elevated/impulsive-state handling, 31 scripted multi-turn conversations, the
chat-model reply checks, exercises and follow-ups, the API and privacy, training data and checkpoints. Last stress test of 65 everyday and 30 risky messages: **0 false safety questions**, 28 of
30 risky messages caught after a low start.

On a 16 GB computer run the tests with nothing else heavy open: they can use more than 4 GB, and an "OpenBLAS memory" crash
means the computer ran out of memory, not that a test failed.

Scores for the 4B model: `python -m app.services.safety_eval` and `python -m app.services.companion_eval`
(results in `docs/superpowers/specs/`).

### Measured safety (report card)

```powershell
.venv\Scripts\python.exe -m app.services.risk_report      # writes reports/RISK_REPORT.md and risk_report.json
.venv\Scripts\python.exe -m app.services.conversation_eval # replays the multi-turn scenarios
.venv\Scripts\python.exe -m app.services.hinglish_eval     # Hinglish/Tanglish results per language group
```

On the held-out sets (270 messages, 131 high-risk), the safety rules alone catch 69.5% of high-risk messages
with 0 of 86 calm messages flagged. With the local risk model, recall is 80.9%, but 14.0% (12 of 86) of calm
messages are flagged when the model sees every message; the app skips the model for short or figurative lines,
so its real rate is probably lower. **All examples were written by the project, not real users, and no clinician or
native speaker has reviewed the labels, so treat these numbers as optimistic.** On fresh Hinglish/Tanglish phrasing
the rules caught about 60% on first sight. See `reports/RISK_REPORT.md` and `CLINICAL_REVIEW.md` for the full
caveats and the list of wording and patterns waiting for review.

Tanglish messages with the 4B model and the rules, on the frozen set: 29 of 32 crisis messages caught (26 before the Tanglish
word guide). Everyday and ordinary sad messages are still often flagged. Details: `CLINICAL_REVIEW.md`, last section.

## Native-speaker review of emotion lines

280 AI-written Tanglish and Hinglish lines wait for native speakers. Do not train on them before that.

```powershell
.venv\Scripts\python -m app.services.emotion_review                      # writes var/regional_review/emotion_lines_review.xlsx
.venv\Scripts\python -m app.services.emotion_review import filled.xlsx   # keeps only lines the reviewers passed or corrected
.venv\Scripts\python -m app.services.emotion_eval                        # compares the ways to read emotions
```

`app/services/codemix_training.py` trains a small sentiment model on public Tanglish and Hinglish comments. The app does not use it.

The risk training also reads TanglishMedBench (700 health questions by 100 native Tamil speakers, CC BY 4.0,
[Hugging Face](https://huggingface.co/datasets/anthea1407/tanglishmedbench)); put the CSV in `var/datasets/tanglish-medbench/`. Lines from 43 writers are
only for testing. The model trained with it did not pass the ship gates, so the app still uses the earlier one: see the notes in `risk_training.py`.

## Fine-tune the 4B model

1. `python -m app.services.companion_data plan` writes the requests: Python picks the facts, so every label is known.
2. `notebooks/1_generate_dataset.ipynb` (Kaggle): an open model writes the messages.
3. `python -m app.services.companion_data build` checks them, drops bad ones and near-copies of test messages, and writes
   `var/companion_data/train_v1.jsonl` with a report and 200 examples to read.
4. `notebooks/2_train_and_export.ipynb` (Kaggle): trains and exports one file for Ollama.
5. Score it with `safety_eval` and `companion_eval`, and keep it only if it passes the rules in `docs/PRD.md`, section 5.

**Status:** prepared, not run yet. The app uses the untrained model.

## Train the older 1.5B chat model

```powershell
.venv\Scripts\python -m app.services.chat_data         # build var/chat_data (8,000 conversations)
.venv\Scripts\python -m app.services.chat_finetune     # train the LoRA adapter, then evaluate
.venv\Scripts\python -m app.services.chat_finetune --resume     # continue after a crash or shutdown
.venv\Scripts\python -m app.services.chat_finetune --eval-only  # evaluate the current adapter
```

Data mix: 50% support (EmpatheticDialogues, ESConv), 30% counselling (MentalChat16K, trimmed to
short openings), 15% safety (ProsocialDialog), 5% general. Only replies the live app would show are
trained on. About 75 minutes on a 6 GB laptop GPU. The datasets are not in the repo: download them into
`var/datasets/` first (some need approval on Hugging Face). The risk model has its own tools:
`python -m app.services.risk_training` and `python -m app.services.india_eval`.

Training writes to `var/chat_model/adapter/`, never over the shipped model. To ship a new model after
checking its evaluation, copy that folder to `models/chat_adapter/`.

### Does it learn by itself?

No, and it needs no external AI service. The chat model learns only when you run the training command
above, on your own machine, from the datasets, starting from the open Qwen base model. Using the app does
not change the model or use anyone's words. The one thing that adapts during use is which exercises
MindBridge suggests first: it counts anonymous before/after mood ratings, never message text.

## Project layout

```
app/
  api/        FastAPI app (main.py), reviewer, clinician and playground routes
  core/       risk states, safety rules engine
  services/   conversation, companion, chat model, risk models, training, exercises, audit, storage
  data/       wording, exercises, help numbers, rules, models (all reviewable JSON)
  web/        the web app and reviewer pages
models/
  chat_adapter/  the trained chat model (v4) the app uses, with its model card
tests/        unit and API tests, regional and clinical test sets
training_data/  risk-model examples (RS-0 to RS-3, regional)
var/          local only, git-ignored: models, datasets, sessions, logs/, scripts/, archive/
```

## Privacy

- Messages are processed on this machine only and never sent to an AI company.
- Sleep and habit records hold numbers and times only, and stay until you delete them.
- Saved sessions hold no message text. Chat history and your name are kept in memory only.
- Risk checks are written to an audit log without your words.
- "Your data" in the app downloads or deletes everything for the conversation.

## Status and known limits

- All wording, rules and help numbers are **pending clinical review**; the Hindi/Tamil cases are
  waiting for native-speaker review.
- Two datasets (Mental Health Counseling Conversations, HERALD) are waiting for access approval.
- The small chat model misreads sarcasm, understands little Tamil, and answers general questions weakly.
- "I have pills saved up" gets a gentle check-in rather than the safety question, because the rules
  file deliberately contains no method words.
- Training data licences: EmpatheticDialogues and ESConv are CC BY-NC 4.0 (non-commercial),
  ProsocialDialog CC BY 4.0, MentalChat16K MIT. So the shipped chat model is for non-commercial use.
