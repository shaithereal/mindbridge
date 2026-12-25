"""Sentiment (negative / neutral / positive) for Tanglish and Hinglish. Not used by the app yet.

    python -m app.services.codemix_training               # train, test, save to var/candidates
    python -m app.services.codemix_training "romba kashtama iruku"
    python -m app.services.codemix_training --transformer   # fine-tune MuRIL on the GPU (about 1.5 GB free needed)

Data (var/datasets/, git-ignored):
  - dravidian-codemix:  zenodo.org/records/4750858, CC BY 4.0. Tamil-English YouTube comments.
  - sentimix-hinglish:  huggingface.co/datasets/RTT1/SentiMix (SemEval-2020 Task 9), OpenRAIL. Tweets.
  - hinglish-youtube:   huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset, CC BY 4.0.

Sentiment is not risk: "negative" here is mostly people disliking a film. Never use it to decide safety.
The default is a linear model on character n-grams and runs on the processor.

Test macro-F1, 2026-12-26: n-grams Tanglish 0.596, Hinglish 0.661; MuRIL (top 4 layers trained) 0.576, 0.670.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import zlib
from collections import Counter

import numpy as np

from app.config import BASE_DIR, VAR_DIR

DATA = VAR_DIR / "datasets"
MODEL_PATH = VAR_DIR / "candidates" / "codemix_sentiment.npz"
LABELS = ("negative", "neutral", "positive")
# Mixed_feelings and "not-Tamil" rows are left out: neither says what a Tanglish line feels like.
TAMIL_LABELS = {"Negative": 0, "unknown_state": 1, "Positive": 2}
BUCKETS = 2**18
MURIL = "google/muril-base-cased"  # Apache 2.0; its training text included Indian languages in English letters
MURIL_PATH = VAR_DIR / "candidates" / "codemix_muril"
DECAYS = (0.0, 1e-6, 1e-5, 1e-4)  # chosen on dev


def normalise(text: str) -> str:
    text = re.sub(r"https?\s*:?\s*/\s*/\s*\S+(\s*\.\s*co\s*/\s*\S+)?|@\s*\w+(\s_\s\w*)*", " ", text.lower())
    return " ".join(re.sub(r"(.)\1{2,}", r"\1\1", text).split())  # sooooo -> soo


def features(text: str) -> list[int]:
    """Hashed words, word pairs and 2-5 letter pieces, so spelling variants share features."""
    w = normalise(text).split()
    grams = set(w) | {f"{a} {b}" for a, b in zip(w, w[1:])}
    for word in w:
        padded = f"<{word}>"
        grams |= {"#" + padded[i:i + n] for n in range(2, 6) for i in range(len(padded) - n + 1)}
    return sorted({zlib.crc32(g.encode()) % BUCKETS for g in grams})


def _conll(path) -> list[tuple[str, str, str]]:
    """(id, text, label or "") per tweet; tokens are one per line."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if parts[0] == "meta" and len(parts) >= 2 and parts[1].isdigit():
            out.append((parts[1], [], parts[2] if len(parts) > 2 else ""))
        elif parts[0].strip():
            out[-1][1].append(parts[0])
    return [(i, " ".join(tokens), label) for i, tokens, label in out]


def load() -> dict[str, list[tuple[str, int, str]]]:
    """split -> (text, label, language). Published splits; copies of dev/test lines are removed from train."""
    rows = {"test": [], "dev": [], "train": []}
    for split in rows:
        path = DATA / "dravidian-codemix" / "DravidianCodeMix" / f"tamil_sentiment_full_{split}.csv"
        for line in path.read_text(encoding="utf-8").splitlines():
            text, _, label = line.rstrip("; \t").rpartition("\t" if split == "train" else ";")
            if label in TAMIL_LABELS:
                rows[split].append((text, TAMIL_LABELS[label], "tanglish"))
    base = DATA / "sentimix-hinglish"
    with open(base / "test_labels_hinglish.txt", encoding="utf-8", newline="") as f:
        gold = {r["Uid"]: r["Sentiment"] for r in csv.DictReader(f)}
    for split, name in (("train", "train_14k_split_conll"), ("dev", "dev_3k_split_conll"),
                        ("test", "Hindi_test_unalbelled_conll_updated")):
        for uid, text, label in _conll(base / f"{name}.txt"):
            rows[split].append((text, LABELS.index(gold[uid] if split == "test" else label), "hinglish"))
    with open(DATA / "hinglish-youtube" / "yt_hinglish_comments_dataset.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            split = {0: "test", 1: "dev"}.get(zlib.crc32(normalise(r["comment"]).encode()) % 10, "train")
            rows[split].append((r["comment"], LABELS.index(r["sentiment"].strip().lower()), "hinglish"))
    seen: set[str] = set()
    for split in rows:  # test first, so a repeated line stays in test only
        kept = []
        for text, y, lang in rows[split]:
            key = normalise(text)
            if key and key not in seen:
                seen.add(key)
                kept.append((text, y, lang))
        rows[split] = kept
    return rows


def scores(y, pred) -> dict:
    f1 = {}
    for k, name in enumerate(LABELS):
        tp = int(((y == k) & (pred == k)).sum())
        f1[name] = 2 * tp / max(int((y == k).sum() + (pred == k).sum()), 1)
    return {"n": len(y), "macro_f1": sum(f1.values()) / 3, "accuracy": float((y == pred).mean()), "f1": f1,
            "majority_accuracy": float(np.bincount(y).max() / len(y)),
            "confusion": [[int(((y == t) & (pred == p)).sum()) for p in range(3)] for t in range(3)]}


def train() -> dict:
    import torch

    torch.manual_seed(0)
    torch.set_num_threads(8)
    rows = load()
    feats = {s: [features(t) for t, _, _ in r] for s, r in rows.items()}
    ys = {s: np.array([y for _, y, _ in r]) for s, r in rows.items()}
    langs = {s: np.array([lang for _, _, lang in r]) for s, r in rows.items()}
    df = np.bincount(np.concatenate([np.array(f) for f in feats["train"]]), minlength=BUCKETS)
    idf = np.where(df >= 2, np.log((1 + len(feats["train"])) / (1 + df)) + 1, 0).astype("float32")

    def matrix(fs):
        vals = [idf[f] for f in fs]
        vals = [v / max(float(np.linalg.norm(v)), 1e-6) for v in vals]
        crow = np.concatenate([[0], np.cumsum([len(f) for f in fs])])
        return torch.sparse_csr_tensor(torch.tensor(crow), torch.tensor(np.concatenate(fs).astype("int64")),
                                       torch.tensor(np.concatenate(vals)), size=(len(fs), BUCKETS))

    x = {s: matrix(f) for s, f in feats.items()}
    # Each language counts equally, and each label equally inside it: Tamil has 3x the rows, mostly positive.
    cells = Counter(zip(langs["train"], ys["train"]))
    weight = torch.tensor([1 / cells[c] for c in zip(langs["train"], ys["train"])], dtype=torch.float32)
    weight /= weight.sum()
    onehot = torch.eye(3)[torch.tensor(ys["train"])]
    # Transposed once: autograd would redo it every step, which made training 70 times slower.
    csc = x["train"].to_sparse_csc()
    xt = torch.sparse_csr_tensor(csc.ccol_indices(), csc.row_indices(), csc.values(), size=(BUCKETS, len(onehot)))

    def by_language(split, w, b):
        pred = (x[split] @ w + b).argmax(1).numpy()
        return {lang: scores(ys[split][langs[split] == lang], pred[langs[split] == lang])
                for lang in ("tanglish", "hinglish")}

    best = None
    for decay in DECAYS:
        w, b = torch.zeros(BUCKETS, 3), torch.zeros(3)
        opt = torch.optim.Adam([w, b], lr=0.1)
        for step in range(1, 121):
            # Gradient of the weighted cross-entropy plus decay * |w|^2.
            err = (torch.softmax(x["train"] @ w + b, 1) - onehot) * weight[:, None]
            w.grad, b.grad = xt @ err + 2 * decay * w, err.sum(0)
            opt.step()
            if step % 5 == 0:
                dev = by_language("dev", w, b)
                mean = sum(r["macro_f1"] for r in dev.values()) / 2
                if best is None or mean > best[0]:
                    best = (mean, decay, step, w.clone(), b.clone(), dev)
        print(f"decay {decay:g}: best dev macro-F1 so far {best[0]:.3f} (decay {best[1]:g}, step {best[2]})", flush=True)
    _, decay, step, w, b, dev = best
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODEL_PATH, w=(w.numpy() * idf[:, None]).astype("float16"), idf=idf.astype("float16"), b=b.numpy())
    report = {"rows": {s: {f"{lang} {LABELS[y]}": n for (lang, y), n in sorted(Counter(zip(langs[s], ys[s].tolist())).items())}
                       for s in rows},
              "decay": decay, "steps": step, "dev": dev, "test": by_language("test", w, b)}
    # Closest thing here to what people type into the app. AI-written lines, never trained on.
    model = Sentiment()
    for state in range(4):
        lines = (BASE_DIR / "training_data" / "regional" / f"rs{state}.txt").read_text(encoding="utf-8").splitlines()
        said = Counter(model.predict(t)[0] for t in lines if t.strip() and not t.startswith("#"))
        report.setdefault("app_like_lines", {})[f"rs{state}"] = dict(said)
    MODEL_PATH.with_suffix(".report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def load_muril(source, labels: int):
    """Model on the GPU with only the top 4 of 12 layers trainable: a 6 GB card is often shared with Ollama or a game.

    shortcut: a frozen lower half may cost some accuracy; train every layer on a GPU with 4 GB free.
    """
    import torch
    from transformers import AutoModelForSequenceClassification

    from app.config import MODEL_CACHE_DIR

    # Over this, fail at once: Windows would otherwise spill into shared memory and slow the whole computer down.
    torch.cuda.set_per_process_memory_fraction(1.4 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, cache_dir=MODEL_CACHE_DIR, num_labels=labels, ignore_mismatched_sizes=True, dtype=torch.float32)
    for part in (model.bert.embeddings, *model.bert.encoder.layer[:8]):
        part.to(torch.bfloat16).requires_grad_(False)
    return model.cuda()


def train_transformer(epochs: int = 2, batch: int = 32, lr: float = 5e-5) -> dict:
    import torch
    from transformers import AutoTokenizer

    from app.config import MODEL_CACHE_DIR

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MURIL, cache_dir=MODEL_CACHE_DIR)
    model = load_muril(MURIL, 3)
    rows = load()
    ids = {s: tok([normalise(t) for t, _, _ in r], truncation=True, max_length=64)["input_ids"] for s, r in rows.items()}
    ys = {s: np.array([y for _, y, _ in r]) for s, r in rows.items()}
    langs = {s: np.array([lang for _, _, lang in r]) for s, r in rows.items()}
    cells = Counter(zip(langs["train"], ys["train"]))  # same weighting as train()
    weight = np.array([1 / cells[c] for c in zip(langs["train"], ys["train"])])
    weight = torch.tensor(weight / weight.mean(), dtype=torch.float32).cuda()

    def logits(split, index):
        x = tok.pad({"input_ids": [ids[split][i] for i in index]}, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**x).logits.float()

    def by_language(split):
        model.eval()
        pred = np.zeros(len(ys[split]), dtype=int)
        order = np.argsort([len(i) for i in ids[split]])
        with torch.no_grad():
            for k in range(0, len(order), 128):
                pred[order[k:k + 128]] = logits(split, order[k:k + 128]).argmax(1).cpu().numpy()
        model.train()
        return {lang: scores(ys[split][langs[split] == lang], pred[langs[split] == lang]) for lang in ("tanglish", "hinglish")}

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    n = len(ys["train"])
    total = epochs * (n // batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * total), (total - s) / (0.9 * total)))
    rnd, best, step = np.random.default_rng(0), None, 0
    model.train()
    for epoch in range(epochs):
        order = rnd.permutation(n)
        for k in range(0, n - batch + 1, batch):
            index = order[k:k + batch]
            y = torch.tensor(ys["train"][index]).cuda()
            loss = (torch.nn.functional.cross_entropy(logits("train", index), y, reduction="none") * weight[index]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            step += 1
            if step % 200 == 0:
                print(f"step {step}/{total} loss {loss.item():.3f}", flush=True)
        dev = by_language("dev")
        mean = sum(r["macro_f1"] for r in dev.values()) / 2
        print(f"epoch {epoch + 1}: dev macro-F1 {mean:.3f}", flush=True)
        if best is None or mean > best[0]:
            best = (mean, epoch + 1, dev)
            model.save_pretrained(MURIL_PATH)
            tok.save_pretrained(MURIL_PATH)
    del model, opt
    torch.cuda.empty_cache()
    model = load_muril(MURIL_PATH, 3)
    report = {"epoch": best[1], "dev": best[2], "test": by_language("test")}
    (MURIL_PATH / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


class Sentiment:
    def __init__(self, path=MODEL_PATH):
        with np.load(path) as m:
            self.w, self.idf, self.b = m["w"].astype("float32"), m["idf"].astype("float32"), m["b"]

    def predict(self, text: str) -> tuple[str, float]:
        f = features(text)
        z = self.w[f].sum(0) / max(float(np.linalg.norm(self.idf[f])), 1e-6) + self.b
        p = np.exp(z - z.max())
        p /= p.sum()
        return LABELS[int(p.argmax())], float(p.max())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["--transformer"]:
        print(json.dumps(train_transformer(), indent=1))
    elif sys.argv[1:]:
        print(*Sentiment().predict(" ".join(sys.argv[1:])))
    else:
        print(json.dumps(train(), indent=1))
