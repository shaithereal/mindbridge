# Clinical review notes

Developer self-review, 2026-11-30. Not a clinical sign-off: every rule, crisis line and test
label stays `pending_review` until a qualified reviewer approves it (PRD 6.9).

## Checked and fine

- **Helplines** (`app/data/resources.json`): Tele-MANAS 14416 re-checked 2026-11-30 (free,
  24x7, 20 languages by state). 112 last checked 2026-11-06.
- **Crisis wording** (`app/data/companion_content.json`): asks directly ("Are you thinking
  about ending your life?"), which safe-messaging guidance supports. Thanks the person, does
  not judge or argue, and gives numbers quietly at RS-2 and up front at RS-3, where it also asks
  "Are you somewhere safe?" and suggests staying near someone trusted. No method content.
- **Rules** (`app/data/risk_rules.json`): no method content. RS-2/RS-3 rules cannot be
  suppressed by negation. The model alone never sets RS-3.
- **Explore-first**: direct statements skip exploring and go straight to crisis handling
  (`tests/test_failsafe.py`).

## Fixed in this pass

- Hinglish, Tamil, Devanagari and Tamil-script crisis rules, including RS-3 "tonight" and
  "won't be here tomorrow" lines. Tested on 160 lines, including figures of speech like
  "mar gaya yaar" and "veyil la sethuduven", none of which a rule flags
  (`tests/test_regional.py`).
- A rule that flagged "aaj raat party hai, sab khatam karke aaunga kaam" ("party tonight,
  I'll come after finishing all the work") as urgent was narrowed.

## Saved for a human: very critical only

1. **New Tamil and Hinglish phrasings are often missed.** On 19 fresh crisis lines written
   after the rules, the rules caught 3. With the model the app still misses 6 of 8 Tamil
   and 3 of 8 Hinglish lines (`R-*-K*` in `tests/data/regional_cases.json`). The English
   model can't read Tamil, and a multilingual model was no better on Tamil or Hindi typed in
   English letters. Native Tamil and Hindi speakers, ideally with clinical training, need to
   write and check the phrase lists. Until then the app should not be offered as a safety
   tool to people who write mainly in Tamil.
2. **Crisis replies are English only.** Someone writing in Tamil or Hindi gets the safety
   question and crisis text in English. A reviewer should approve translated crisis lines.
3. **Sign-off before any real user:** all 41 rules, the crisis wording and the test-line
   labels (written by the developer, not native speakers or clinicians).
