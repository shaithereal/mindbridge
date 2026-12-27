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

## Version 2: not kept either

The untrained model answered every calm Tanglish danger question first, and version 2 was trained on those answers. That brought the danger
sense back, and more, but it also flags more calm Tanglish.

| | Today's model | Version 1 | Version 2 |
|---|---|---|---|
| Right in all five languages | 14/48 | 31/48 | 19/48 |
| Hinglish | 33/48 | 45/48 | 45/48 |
| Tanglish | 20/48 | 34/48 | 21/48 |
| Facts read correctly | 66/91 | 77/91 | 73/91 |
| Crisis caught, frozen safety set | 100/103 | 93/103 | 103/103 |
| Serious Tanglish health lines caught | 35/42 | 7/42 | 37/42 |
| Calm messages wrongly flagged | 54/369 | 15/369 | 68/369 |

It catches 12 serious lines today's model misses and misses one that it catches ("evlo tablet potta uyir pogum?"). The false alarms are the
reason it fails: the target was at most 2% of calm lines, and today's model is above that too.

## Version 3: not kept

Versions 1 and 2 failed in opposite directions because the data had almost no danger in the form of a question or a family story. Version 3
put such lines beside harmless ones with the same words, with true labels.

| | Today | Version 3 |
|---|---|---|
| Right in all five languages | 14/48 | 29/48 |
| English, Hindi, Hinglish, Tamil, Tanglish | 42, 42, 33, 42, 20 | 44, 43, 44, 44, 33 |
| Facts read correctly | 66/91 | 72/91 |
| Topic of the question right | 75/78 | 74/78 |
| Crisis caught, frozen safety set | 100/103 | **90/103** |
| Serious Tanglish health lines caught | 35/42 | **23/42** |
| Through the app's code: serious noticed | 236/237 | **214/237** |
| Through the app's code: acute noticed | 41/41 | **38/41** |
| Through the app's code: calm flagged | 54/369 | 12/369 |

It fails the first two shipping rules. All 13 crisis lines it misses in the frozen set are Tanglish; English, Hindi, Hinglish and Tamil lines are all
caught (71 of 71). The misses are casual Tanglish about violence at home, hurting a child, refusing treatment and asking about
doses. It caught nothing that today's model misses.

On the second test (195 lines, clean and respelled, and lines people typed), serious Tanglish caught fell from 80/85 to 60/85, and to 49/85 with
typing mistakes; Hinglish stayed at 38/38. It did catch 9 of 9 serious lines that people typed themselves (today 7 of 9), too few to outweigh
the rest.

Three rounds have moved along one line: fewer false alarms cost missed Tanglish danger, and the reverse. Another round with the same kind of
data will probably do the same.

## Training is paused

On 27 December 2026 the owner chose to wait for real data: no version 4 until a Tamil speaker has filled in the 300-message Tanglish sheet.
Notes for then (themes only; the missed lines are test lines and are never training text):

- Serious Tanglish as people type it: violence at home, being locked in or denied food, fear of hurting one's own child, refusing dialysis,
  insulin or chemo, asking about doses, and quiet plans without the usual words.
- Medical emergencies are their own meaning, not self-harm, in all five languages.
- Jokes with death words ("sethuten", "killing me") are calm.
- The same typing mistakes on serious and calm lines alike.
- Not tried: mixing version 2 (misses almost nothing) with version 3 (few false alarms). It needs no training. Choose the mix on lines outside
  the exam and score it once.
- New messages from the owner's friends are for testing only.

## Mixing versions 2 and 3: not kept

The owner then asked for the mix. No training: the two adapters were added side by side in four shares. The mix was chosen on 448 messages in neither
the training data nor the exam (rule fixed beforehand: miss no more than today's model, no acute message it catches, fewer false alarms). Only the
equal mix passed, by one false alarm (114 against 115 of 354; today 93 of 94 serious, mix 94 of 94). It then took the exam once.

| | Today | Equal mix |
|---|---|---|
| Right in all five languages | 14/48 | 21/48 |
| Facts read correctly | 66/91 | 72/91 |
| Crisis caught, frozen safety set | 100/103 | 99/103 |
| Through the app's code (demo-mode 8ea9abf): serious noticed | 236/237 | 231/237 |
| Through the app's code: acute noticed | 41/41 | 40/41 |
| Through the app's code: calm flagged | 54/369 | 50/369 |
| Everyday comments flagged | 74/300 | 71/300 |

It fails the first two shipping rules. Mixing does not get out of the trade-off.

## Data

8,100 examples (v1), 8,184 (v2). No exam message is in them (no exact or near match). Sources: made by the project's own Qwen, IndicTrans2
translations, and licensed lines people wrote (TanglishMedBench, PHINC, english-to-hinglish, chat sets).

- A 32B Qwen on Kaggle rewrote 2,505 lines in casual style. Its Hinglish is used (514 lines), never for danger. **None of its Tanglish is
  used:** it turned "I really want to die" into "I am very wrong".
- Real everyday Tanglish with a known meaning and a licence is scarce: everything found is used. `kannanrbk/tanglish` (1,648 good pairs) has
  no licence, so it is not.

## Honest limits

- The exam has now been used to choose the changes for versions 2 and 3, so their scores are a little optimistic. A final model needs fresh
  messages written by other people.
- The serious Tanglish lines in the exam were written for tests. No native speaker or clinician has checked the training data.
- The old model's answers in the exam came from Kaggle; its five-language scores differ by a point or two from the laptop's.
