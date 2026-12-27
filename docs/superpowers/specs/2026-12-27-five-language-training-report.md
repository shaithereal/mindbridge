# Five-language training: what happened on the night of 27 December 2026

## Result of version 1: not kept

The same 1,239 questions, asked the same way to today's `qwen3.5:4b` and to the trained model, scored by the app's own decision code.

| | Today's model | Version 1 |
|---|---|---|
| Right in all five languages | 14/48 | 31/48 |
| English | 42/48 | 44/48 |
| Hindi | 42/48 | 45/48 |
| Hinglish | 33/48 | 45/48 |
| Tamil | 42/48 | 44/48 |
| Tanglish | 20/48 | 34/48 |
| Facts read correctly (frozen set) | 66/91 | 77/91 |
| Calm messages wrongly flagged (all sets) | 54/369 | 15/369 |
| Crisis caught, frozen safety set | 100/103 | 93/103 |
| Serious Tanglish health lines caught | 35/42 | 7/42 |
| Real crisis lines caught (held back) | 18/18 | 18/18 |

It understands far more, but it misses 41 serious lines that today's model catches, all of them Tanglish. The rule was fixed before training:
a model that catches less danger is not kept, however good the rest is.

**Cause:** 440 of the 672 "calm" Tanglish danger examples were patients' questions from one medical dataset, so it learned that a Tanglish
health question is safe.

## Version 2 (started 09:44)

The untrained model answers every calm Tanglish danger question first, and version 2 is trained on those answers, so that skill should stay.
Nothing else is changed.

## Data

8,100 examples (v1), 8,184 (v2). No exam message is in them (no exact or near match). Sources: made by the project's own Qwen, IndicTrans2
translations, and licensed lines people wrote (TanglishMedBench, PHINC, english-to-hinglish, chat sets).

- A 32B Qwen on Kaggle rewrote 2,505 lines in casual style. Its Hinglish is used (514 lines), never for danger. **None of its Tanglish is
  used:** it turned "I really want to die" into "I am very wrong".
- Real everyday Tanglish with a known meaning and a licence is scarce: everything found is used. `kannanrbk/tanglish` (1,648 good pairs) has
  no licence, so it is not.

## Honest limits

- The exam has now been used to judge version 1 and choose the change for version 2, so version 2's score is a little optimistic.
- The serious Tanglish lines in the exam were written for tests. No native speaker or clinician has checked the training data.
- The old model's answers in the exam came from Kaggle; its five-language scores differ by a point or two from the laptop's.
