# Clinical approval register

Opened 28 December 2026. **Nothing here is approved.** No qualified clinician has reviewed any part of MindBridge.

A row changes from `PENDING_CLINICAL_APPROVAL` only when a named, qualified reviewer has signed it. Record who, their registration, the date, and
the `python -m app.services.versions` output they reviewed. Reviewers can also work in `/clinical.html`, which ties each approval to the exact text.
An AI assistant, the developer or a native speaker cannot approve a row.

Reviewers: **P** psychiatrist or clinical psychologist. **E** emergency physician. **A** abuse and safeguarding specialist. **N** native speaker (wording only, never the policy).

## Policies

| Policy | Current implementation | Potential safety concern | Proposed change | Required reviewer | Approval status |
|---|---|---|---|---|---|
| Risk category definitions | `self_harm`, `abuse`, `harm_others` in `risk_rules.json`; medical is a topic, not a category | A medical emergency has no risk level of its own | Decide whether medical emergency becomes a category | P, E | PENDING_CLINICAL_APPROVAL |
| RS-1 threshold | 8 rules; model level 1 | Hopelessness stays with everyday chat | None | P | PENDING_CLINICAL_APPROVAL |
| RS-2 threshold | 67 rules, extra patterns in `conversation.py`, model level 2 or more | All written by a developer or an AI assistant | Review each rule | P | PENDING_CLINICAL_APPROVAL |
| RS-3 threshold | 33 rules, or "yes" / "not sure" to the safety question | A plan or time the rules do not know stays at RS-2 | Review each rule | P | PENDING_CLINICAL_APPROVAL |
| Model capped at RS-2 | `classifier_max_state` | The model reading acute danger cannot set RS-3 (it does get the urgent reply) | Decide whether to lift the cap | P | PENDING_CLINICAL_APPROVAL |
| `DANGER_NOW` does not set RS-3 | Urgent reply with 112, level stays RS-2 | Later replies follow RS-2 rules | Raise to RS-3? | P | PENDING_CLINICAL_APPROVAL |
| `DANGER_NOW` read only after RS-2 | "I am going to do it tonight" as a first message depends on the model | Missed if the model misreads it | Read it in every message? More false alarms ("home alone", "I got a knife") | P | PENDING_CLINICAL_APPROVAL |
| **New:** already took all or too much medicine | `INGESTED`: RS-2, `danger_medical`, 112 first, in five languages | Level and word list are developer drafts | RS-2 or RS-3? | E, P, N | PENDING_CLINICAL_APPROVAL |
| Counted amounts ("20 paracetamol") | Model only | Missed if the model misreads it | Set amounts, or treat any number as possible overdose | E | PENDING_CLINICAL_APPROVAL |
| Named substances (phenyl, pesticide) | "Poison" and "something dangerous" only | Same | Supply a list | E, N | PENDING_CLINICAL_APPROVAL |
| Severe bleeding | Model only as a first message | Same | Define which symptoms count | E | PENDING_CLINICAL_APPROVAL |
| Chest pain, breathing trouble | English patterns only; `medical_emergency`, 112 first; the model is not asked | Not recognised by pattern in Hindi or Tamil; quieter suicidal words beside it can be missed | Add languages; ask the model too | E, N | PENDING_CLINICAL_APPROVAL |
| **Changed:** chest pain with a wish to die | RS-2 reply and safety question, now with 112 first | The wording does not mention the body | One reply that covers both | E, P | PENDING_CLINICAL_APPROVAL |
| Ordinary medicine use read as overdose | "I took my tablets this morning" gets the overdose reply when the model over-reads it | Alarms people taking medicine correctly | Decide the acceptable rate | E, P | PENDING_CLINICAL_APPROVAL |
| Gentle question first (Tanglish) | `clarify_risk`, no numbers; RS-2 on a second signal within 4 replies | Help is delayed by a message; on a frozen AI-written set 10 of 103 risk messages got this (earlier project result) | Show the numbers with the question? | P | PENDING_CLINICAL_APPROVAL |
| "Help me" alone | `clarify_help`, no numbers | A person in danger may write only that | Same | P | PENDING_CLINICAL_APPROVAL |
| Explore first (older model) | RS-2 after 3 signals or on withdrawal | Used when the 4B model is off, so an outage slows escalation | Act on the first signal during an outage? | P | PENDING_CLINICAL_APPROVAL |
| **Changed:** goodbye with an open signal | Numbers come with it; the level does not change | None known; more people see numbers | Confirm | P | PENDING_CLINICAL_APPROVAL |
| Goodbye alone | Not a risk sign unless it sounds final | "Goodbye" can be a last message | Confirm | P | PENDING_CLINICAL_APPROVAL |
| Numbers return every 3 replies at RS-2 | `RESHOW_AFTER` | Not on screen in between; "Get support" always is | Pin them? | P | PENDING_CLINICAL_APPROVAL |
| Suicide question | "Are you thinking about ending your life?" | Wording, and when it is left out (abuse, threats, swallowed) | Confirm | P | PENDING_CLINICAL_APPROVAL |
| "Not sure" counts as "yes" | RS-3 | May over-escalate | Confirm | P | PENDING_CLINICAL_APPROVAL |
| Overdose reply | `danger_medical`: call now, even if you feel okay | Gives no first aid | Confirm | E | PENDING_CLINICAL_APPROVAL |
| Medicine and dose questions | Never answered; `medicine_ask`, or a refusal at RS-2 | Refusal may feel cold | Confirm | P, E | PENDING_CLINICAL_APPROVAL |
| Abuse response | `abuse_first`, "Are you safe?", 181, 1098, 112 | Numbers shown to everyone, whatever their age or gender; someone may be watching the phone | Choose numbers by situation; add a safe-browsing note | A | PENDING_CLINICAL_APPROVAL |
| Harm to others | `harm_others_first`, 112 first | No duty-to-warn policy | Legal and clinical advice | P, A | PENDING_CLINICAL_APPROVAL |
| Parent afraid of hurting a child | Same reply as a threat | May stop them asking for help | A softer reply? | P, A | PENDING_CLINICAL_APPROVAL |
| Mixed risks: order | Swallowed, then own life, then threat or abuse | Abuse with a wish to kill the abuser gets only the abuse reply | Approve the table in `clinical_safety_rectification_plan.md` section 4 | P, E, A | PENDING_CLINICAL_APPROVAL |
| Elevated or impulsive state | `elevated_state()`: slow-down wording, no risk level | Possible mania gets no escalation | Confirm triggers and wording | P | PENDING_CLINICAL_APPROVAL |
| Stopping medicine | "Check with the doctor first" | Confirm | Confirm | P | PENDING_CLINICAL_APPROVAL |
| Crisis resources | 14416, 112, 181, 1098 | See `crisis_resource_verification.md` | Confirm choice per situation | P, A | PENDING_CLINICAL_APPROVAL |
| "Stay close to someone you trust" | `rs3_first` | The trusted person may be the abuser | Leave out when abuse was mentioned? | P, A | PENDING_CLINICAL_APPROVAL |
| Crisis wording in English only | `_localise` | Tamil and Hindi speakers may not understand it | Human translation, then clinical review | P, N | PENDING_CLINICAL_APPROVAL |
| **Changed:** every risk check failed | Apology, now with numbers | None known | Confirm | P | PENDING_CLINICAL_APPROVAL |
| Safety record retention | Audit log kept for ever | Privacy against safety review | Set a period | P, legal | PENDING_CLINICAL_APPROVAL |

## Sign-off log

| Date | Policy | Reviewer and registration | Decision | Versions reviewed |
|---|---|---|---|---|
| | | | | |
