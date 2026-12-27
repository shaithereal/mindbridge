# MindBridge architecture

Everything runs on one server. No message text leaves it, and no external AI service is used.
Crisis wording and numbers come from fixed files, never from the model. No clinician has reviewed them ([approval register](docs/clinical_approval_register.md)).

## 1. What happens to one message

```mermaid
flowchart TD
    U[Browser: app/web] -->|POST /chat| API[app/api/main.py<br/>consent, rate limit, per-session lock]
    API --> CE[ConversationEngine.respond<br/>app/services/conversation.py]
    CE --> SAFE

    subgraph SAFE[Safety engine: app/core/risk.py]
        direction TB
        CLEAN[clean_text: curly quotes, invisible characters, spacing] --> RULES[Rules: risk_rules.json<br/>69 regex rules, each with a state and a category]
        CLEAN --> MODEL[4B model in Ollama, 4 s limit per check<br/>else the older embeddings classifier, skipped for "ok" / "yes"]
        RULES --> DEC[Decision: highest state wins,<br/>session state never goes down]
        MODEL -->|capped at RS-2| DEC
    end

    SAFE --> ROUTE{Route by state and category}
    ROUTE -->|model-only signal| EXP[Explore first<br/>ask what is weighing on them]
    ROUTE -->|RS-3 harm_others| HO[Calm reply + 112 buttons]
    ROUTE -->|RS-3| R3[Crisis reply + call buttons, 112 first]
    ROUTE -->|RS-2 abuse| AB[Listen, ask if safe, 181 / 1098 / 112]
    ROUTE -->|RS-2 self_harm| R2[Listen + safety question + Tele-MANAS line]
    ROUTE -->|RS-0 / RS-1| COMP[Companion: reviewed wording,<br/>optional local chat model, exercises]
    ROUTE -->|risk check failed| FAIL[Scripted line, no exercises]
```

## 2. Decision ladder

| State | Meaning | Reply | Exercises / chat model |
|---|---|---|---|
| RS-0 | Everyday | Companion | yes |
| RS-1 | Elevated distress | Companion | yes |
| RS-2 | Possible risk | Listen; `self_harm` asks "Are you thinking about ending your life?" and shows Tele-MANAS once; `abuse` asks "Are you safe?" with 181 / 1098 / 112 | no |
| RS-3 | Acute risk | Call buttons, 112 first; `harm_others` gets its own calm wording | no |

Rules of the ladder:

- The highest of rules and model wins for a message; the session state never goes down.
- The local model alone can reach RS-2 at most, and only after "explore first" (see
  `ConversationEngine._explore_step`). RS-3 comes only from rules or from "yes" / "not sure" to
  the safety question.
- Rules that fire at RS-2 or RS-3 cannot be switched off by "not" (checked when rules load).
- A rule can set `min_session_state`: it counts only once the session is already that high. Bare
  "I have a plan" is RS-3 only after suicidal talk; with intent in the same message it counts at once.
- **Category** (new): every rule is `self_harm` (default), `abuse` or `harm_others`. Abuse or
  harm-to-others wording is used when only rules of that category match. If a self-harm rule also
  matches, the `self_harm` path is used. The model does not pick the category: it cannot tell topics
  apart or read Hindi and Tamil.
- Numbers come only from `resources.json` through `crisis_links(topic=...)`. Each number carries a
  `topic` (`crisis` or `abuse`); the emergency number goes with every topic. Entries older than 90
  days are never shown, and the app refuses to start without fresh crisis numbers.

## 3. Modules

| Layer | File | Job |
|---|---|---|
| HTTP | `app/api/main.py` | Consent, rate limits, per-session locks, bounded live-session cache |
| HTTP | `app/api/review.py`, `clinical.py`, `playground.py` | Reviewer pages (need `X-Review-Key`) |
| Orchestration | `app/services/conversation.py` | Routing, explore-first, crisis replies |
| Safety | `app/core/risk.py` | `clean_text`, rules, classifier slot, `Decision` |
| Safety | `app/services/local_classifier.py` | On-device risk model |
| Safety | `app/services/crisis.py` | Fresh numbers per state and topic |
| Conversation | `app/services/companion.py`, `semantic.py`, `emotion.py` | Everyday listening, topic matching |
| Conversation | `app/services/chat_model.py`, `output_filter.py` | Optional local chat model, screened; scripted wording is the fallback |
| Learning | `app/services/learning.py` | Exercise choice from anonymous before/after ratings |
| Data | `app/services/session_store.py`, `audit.py` | Saved state, audit log |
| Content (fixed, pending review) | `app/data/*.json` | Rules, wording, exercises, numbers |

## 4. Data: what is stored, where, for how long

| Data | Where | Contains | Kept |
|---|---|---|---|
| Session state | `var/sessions/<id>.json` | Risk state, safety answer, profile, ratings. **No message text** | Deleted at startup after 30 days (`MINDBRIDGE_SESSION_RETENTION_DAYS`), or on `DELETE /sessions/<id>` |
| Chat history | Server memory only | Messages, last 200 | Lost on restart; at most 2000 live sessions kept, idle ones reload from disk without history |
| Audit log | `var/audit.jsonl` | Time, session id, state change, rule ids, category. **No message text** | Kept (retention open, PRD 16) |
| Feedback | `var/feedback.jsonl` | Thumbs and report kind | Removed with the session |
| Exercise learning | `var/learning/exercise_bandit.json` | Anonymous counts | Kept |
| Review decisions | `var/reviews/*.json` | Reviewer name, Yes/No, remarks, hash of the reviewed text | Kept |

Reading rules: reviewed files are loaded once at startup and validated (a bad file stops the app).
A damaged session file starts a new session and asks for consent again instead of failing. A
half-written line in the audit or feedback log is skipped, not fatal. Session files are written
to a temp file and renamed, so a crash cannot leave half a file that loads as RS-0.

## 5. Known limits (see `CLINICAL_REVIEW.md`)

- Crisis replies are English only; Hindi and Tamil detection is by rules and still misses new phrasing.
- All rules, wording and test lines are developer-written and `pending_review`.
- Rate limiter and live-session cache are per process: one worker only.
- Retention purge runs at startup, not on a timer.
