# MindBridge chat model (Prototype)

A LoRA adapter for [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
that rewords MindBridge's plain listening replies warmly. It is version **v4**, the one the app uses.

- **What it does:** short, warm replies that acknowledge a feeling and ask one gentle question.
  The app never shows its text unchecked: every reply passes MindBridge's checks (safety, warmth,
  no advice, no side-taking, no made-up exercises), or the scripted wording is used.
- **What it is not:** not a therapist, not a crisis service, not safe to use on its own outside the app.
- **Base model:** Qwen2.5-1.5B-Instruct (Apache 2.0), downloaded automatically on first use.
- **Training:** about 1,000 steps on 8,000 conversations, 50% support (EmpatheticDialogues, ESConv),
  30% counselling (MentalChat16K), 15% safety (ProsocialDialog), 5% general; trained on a laptop GPU with
  `python -m app.services.chat_finetune`. No external AI service was used to train it.
- **Evaluation:** 42 of 44 held-out test replies pass every check; 93% judged kind and warm
  (`var/chat_model/eval.json` after a training run).
- **Licence of use:** trained on EmpatheticDialogues and ESConv (CC BY-NC 4.0), so this adapter is for
  **non-commercial** use. ProsocialDialog is CC BY 4.0, MentalChat16K is MIT.
- **Status:** prototype; its wording and behaviour are pending clinical review.
