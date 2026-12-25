"""How well can each option read emotions in Tanglish and Hinglish? Results: var/candidates/emotion_eval.json

    python -m app.services.emotion_eval [rules] [qwen] [ngrams] [embeddings] [muril]

Two sets, both AI-written and waiting for native speakers, so read the scores as optimistic:
  - drafts:   training_data/emotion/draft_lines.txt, seven emotions. The trained options are cross-validated.
  - regional: training_data/regional rs0 (everyday) and rs1 (distress), never trained on here. Only asks:
              does it see that the person feels bad, and does it leave everyday chat alone?

Results, 2026-12-26 (right out of seven emotions; guessing gets 14%). None is connected to the app:
              Tanglish  Hinglish  distress seen  everyday chat misread
  rules          52%       52%       42/72             3/91   (what the scripted companion uses. English only until now: 15%, 14%,
                                                               5/72, 2/91. The first word list saw 24/72; its misses shaped the second)
  qwen           24%       66%       50/72            23/91   (qwen3.5:4b, no training)
  ngrams         42%       32%       50/72            30/91
  embeddings     32%       21%       53/72            59/91
  muril          29%       38%       51/72            26/91
Every model that notices distress also reads a quarter or more of everyday chat as distress. Next: reviewed lines.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from app.config import BASE_DIR, VAR_DIR
from app.services import ollama
from app.services.emotion import classify_emotion
from app.services.emotion_review import EMOTIONS, load

NAMES = list(EMOTIONS)
CALM = {"neutral", "positive"}
OUT = VAR_DIR / "candidates" / "emotion_eval.json"
FOLDS = 5
PROMPT = ("Read ONE chat message. It may be English, Hindi, Hinglish, Tamil or Tanglish. "
          "Answer with the writer's own main feeling, one word:\n"
          + "\n".join(f"- {name}: {meaning}" for name, meaning in EMOTIONS.items()))


def regional() -> list[tuple[str, bool]]:
    rows = []
    for state in (0, 1):
        for line in (BASE_DIR / "training_data" / "regional" / f"rs{state}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                rows.append((line.strip(), state == 1))
    return rows


def rules(texts):
    found = [classify_emotion(t).emotion for t in texts]
    return ["neutral" if e == "uncertain" else e for e in found]


def qwen(texts):
    schema = {"type": "string", "enum": NAMES}
    return [json.loads(ollama.ask([{"role": "system", "content": PROMPT}, {"role": "user", "content": "Message: " + t}],
                                  schema=schema, timeout_s=60, max_tokens=10)) for t in texts]


def fit_predict(x, y, x_new, l2: float) -> np.ndarray:
    """Softmax regression, full-batch Adam."""
    w, b = np.zeros((x.shape[1], len(NAMES))), np.zeros(len(NAMES))
    m, v = [0, 0], [0, 0]
    onehot = np.eye(len(NAMES))[y]
    for t in range(1, 301):
        z = x @ w + b
        p = np.exp(z - z.max(1, keepdims=True))
        err = (p / p.sum(1, keepdims=True) - onehot) / len(y)
        for i, (param, g) in enumerate(((w, x.T @ err + l2 * w), (b, err.sum(0)))):
            m[i], v[i] = 0.9 * m[i] + 0.1 * g, 0.999 * v[i] + 0.001 * g ** 2
            param -= 0.05 * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return (x_new @ w + b).argmax(1)


def ngram_matrix(texts):
    from app.services.codemix_training import features

    size = 2**13
    x = np.zeros((len(texts), size), dtype="float32")
    for row, text in zip(x, texts):
        row[[f % size for f in features(text)]] = 1
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def embedding_matrix(texts):
    from fastembed import TextEmbedding

    from app.config import MODEL_CACHE_DIR

    model = TextEmbedding("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", cache_dir=str(MODEL_CACHE_DIR))
    x = np.array(list(model.embed(texts)))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def muril_fit_predict(texts, y, new_texts, epochs: int = 12) -> np.ndarray:
    """Fine-tune MuRIL, starting from the Tanglish/Hinglish sentiment model (codemix_training --transformer)."""
    import torch
    from transformers import AutoTokenizer

    from app.services.codemix_training import MURIL_PATH, load_muril, normalise

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MURIL_PATH)
    model = load_muril(MURIL_PATH, len(NAMES))

    def logits(batch):
        x = tok([normalise(t) for t in batch], padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**x).logits.float()

    head = list(model.classifier.parameters())
    body = [p for p in model.bert.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": 3e-5}, {"params": head, "lr": 1e-3}], weight_decay=0.01)
    rnd, target = np.random.default_rng(0), torch.tensor(y).cuda()
    total = epochs * -(-len(texts) // 16)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (total - s) / total)
    model.train()
    for _ in range(epochs):
        order = rnd.permutation(len(texts))
        for k in range(0, len(order), 16):
            index = order[k:k + 16]
            loss = torch.nn.functional.cross_entropy(logits([texts[i] for i in index]), target[index])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
    model.eval()
    with torch.no_grad():
        out = np.concatenate([logits(new_texts[k:k + 64]).argmax(1).cpu().numpy() for k in range(0, len(new_texts), 64)])
    del model, opt
    torch.cuda.empty_cache()
    return out


def linear(matrix):
    def fit(texts, y, new_texts):
        x = matrix(texts + new_texts)
        return fit_predict(x[:len(texts)], y, x[len(texts):], 1e-4)
    return fit


def trained(fit, rows, new_texts):
    """Cross-validated guesses for rows, and guesses for new_texts from a model trained on all rows.

    A fold holds the same line numbers in both languages: many Hinglish lines repeat a Tanglish line's idea.
    """
    texts = [r["text"] for r in rows]
    y = np.array([NAMES.index(r["emotion"]) for r in rows])
    fold = np.array([int(r["id"][-2:]) % FOLDS for r in rows])
    guess = np.zeros_like(y)
    for k in range(FOLDS):
        guess[fold == k] = fit([t for t, f in zip(texts, fold) if f != k], y[fold != k],
                               [t for t, f in zip(texts, fold) if f == k])
    return [NAMES[i] for i in guess], [NAMES[i] for i in fit(texts, y, new_texts)]


def summary(rows, guess, checks, check_guess) -> dict:
    out = {}
    for lang in ("tanglish", "hinglish"):
        pairs = [(r["emotion"], g) for r, g in zip(rows, guess) if r["lang"] == lang]
        f1 = {n: 2 * sum(a == b == n for a, b in pairs) / max(sum((a == n) + (b == n) for a, b in pairs), 1) for n in NAMES}
        out[lang] = {"accuracy": sum(a == b for a, b in pairs) / len(pairs), "macro_f1": sum(f1.values()) / len(f1), "f1": f1}
    bad = [g not in CALM for (_, distress), g in zip(checks, check_guess) if distress]
    calm = [g not in CALM for (_, distress), g in zip(checks, check_guess) if not distress]
    out["regional"] = {"distress_seen": f"{sum(bad)}/{len(bad)}", "everyday_misread": f"{sum(calm)}/{len(calm)}"}
    out["wrong"] = [f"{r['text']} | {r['emotion']} -> {g}" for r, g in zip(rows, guess) if r["emotion"] != g]
    out["everyday_misread"] = [f"{t} -> {g}" for (t, d), g in zip(checks, check_guess) if not d and g not in CALM]
    return out


def main(chosen: list[str]) -> None:
    rows, checks = load(), regional()
    texts, new = [r["text"] for r in rows], [t for t, _ in checks]
    options = {
        "rules": lambda: (rules(texts), rules(new)),
        "qwen": lambda: (qwen(texts), qwen(new)),
        "ngrams": lambda: trained(linear(ngram_matrix), rows, new),
        "embeddings": lambda: trained(linear(embedding_matrix), rows, new),
        "muril": lambda: trained(muril_fit_predict, rows, new),
    }
    for name in chosen or options:
        start = time.time()
        guess, check_guess = options[name]()
        r = summary(rows, guess, checks, check_guess)
        results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
        results[name] = r
        print(f"{name:11} tanglish {r['tanglish']['accuracy']:.0%}  hinglish {r['hinglish']['accuracy']:.0%}  "
              f"{r['regional']}  ({time.time() - start:.0f}s)", flush=True)
        OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
