# Security, privacy and deployment audit

28 December 2026, branch `clinical-safety-rectification`. Read from code, plus the automated tests named below. **No deployment exists that I could inspect, so nothing here describes a live site.**

## What is stored

| Data | Where | Message text? | Encrypted? | Kept |
|---|---|---|---|---|
| Chat history | Memory of the server process | Yes | No | Until restart, delete, or 2,000 newer chats |
| Session state: risk level, mood ratings, topics, crisis topic | `var/sessions/*.json` | No | **No** | 30 days, removed only when the app starts |
| Safety audit: levels, rule ids, categories, numbers shown | `var/audit.jsonl` | No (tested) | **No** | **For ever, also after the person deletes their chat** (the delete reply says so) |
| Sleep and habits | `var/habits.db` | No | **No** | Until deleted |
| Feedback | `var/feedback.jsonl` | No | **No** | Until deleted |
| Reviews | `var/reviews/` | Test messages only | No | Kept |
| Browser | Session id (tab), record id (stays) | No | No | Tab close; until deleted |

Without message text these files still show who was in crisis, and when. Treat them as health data.

## Findings

| # | Area | Finding | Status |
|---|---|---|---|
| 1 | Access log | Uvicorn wrote session ids, which open a chat, into its log | **Fixed**: turned off in `create_app` |
| 2 | Developer pages | `/docs`, `/redoc`, `/openapi.json` were open | **Fixed**: 404 |
| 3 | Reviewer pages, playground | Need `X-Review-Key`; compared in constant time | Good. If the key is not set, it is printed in the log: always set `MINDBRIDGE_REVIEW_KEY` on a server |
| 4 | Routing log | Needed for safety review | **Added**: `routing` events, no message text (tested). A session id links events of one chat |
| 5 | Errors | Input is not echoed; exceptions are logged by type only | Good |
| 6 | Secrets | None found in tracked files for common key formats. History was checked only for `.env`, database, model and `lived_crisis` file names: none | Good. `.gitignore` now also covers `.env.*`, `*.db`, `*.gguf`, `.claude/` |
| 7 | "Never sent to an AI company" | True only while Ollama runs on the same computer | **Warning added** at start-up. A hosted model needs new consent wording |
| 8 | Which version runs | Nothing recorded it | **Added**: `python -m app.services.versions`, also logged at start-up when info logging is on. It cannot prove a remote server's version until one exists |
| 9 | Large requests | A huge body is read before it is refused | **Open here.** A fix is on the unmerged branch `audit-fixes` |
| 10 | Rate limits | Behind a proxy, all visitors share one limit | **Open**: must be fixed before a public link |
| 11 | Cleanup | Old sessions go only at start-up; audit and habit records never expire | **Open**: needs a retention decision |
| 12 | Demo mode | The model talks freely; earlier tests found harmful replies it did not stop | **Keep private** |
| 13 | Training data | `docs/PRD.md` section 5 forbids real conversations, but training versions 1 to 3 (not shipped) include public posts about suicide | **Open: owner's decision** |
| 14 | Test data | The repository is public, so its test sets can end up in future models' training data | Keep new evaluation sets out of it |
| 15 | Ollama's own logs | Not checked | **Open** |

## Local and hosted model

All safety results belong to `qwen3.5:4b` (Q4_K_M, digest `d8b0f5e9760cd168`) in Ollama. A hosted model with the same name can behave differently, so it needs a new freeze and a new evaluation.

## Before any public address

- [ ] Fix findings 9, 10 and 11
- [ ] Set `MINDBRIDGE_REVIEW_KEY`; keep `MINDBRIDGE_DEMO` off
- [ ] Encrypt the disk that holds `var/`, or say on the page that it is not encrypted
- [ ] Compare `versions` on the server with the evaluated ones
- [ ] Have the consent text and retention checked by a lawyer (India's DPDP Act)

## Claims to avoid

Do not say "private", "encrypted", "anonymous" or "everything is deleted". Accurate: "Your messages are not saved to disk. Your risk level and ratings are, unencrypted. A record of safety events stays after you delete the chat."
