"""LoRA fine-tuning of the local chat model. Not imported by the app at runtime.

    python -m app.services.chat_data        # 1. build the mixed data
    python -m app.services.chat_finetune    # 2. train, evaluate, write reports
    python -m app.services.chat_finetune --eval-only
    python -m app.services.chat_finetune --smoke      # 48 conversations, own folder: checks the pipeline

Loss is computed only on assistant turns marked "train" (personal stories and
user turns are context). Evaluation on held-out conversations, base model vs
fine-tuned:
  - loss per bucket (lower = closer to the held-out replies)
  - probe replies: held-out first turns per bucket, everyday chat, India-specific
    messages; each screened by the same checks as the training data
Reports: var/chat_model/eval.json and var/chat_model/probes.md (for review).
"""

from __future__ import annotations

import json
import math
import random
import shutil
import sys
import time
from collections import defaultdict

from app.config import BASE_DIR, VAR_DIR
from app.services.chat_data import OUT_DIR as DATA_DIR
from app.services.chat_model import (BASE_MODEL, CANDIDATES, MAX_NEW_TOKENS, SYSTEM_PROMPT, best_of,
                                      build_messages, no_efficiency_mode, screen_reply, trim, unkind, warm)

# Training output, kept apart from the shipped model (models/chat_adapter) so a run never overwrites it.
# To ship a new model, copy this folder to models/chat_adapter after checking its evaluation.
ADAPTER_DIR = VAR_DIR / "chat_model" / "adapter"

MAX_LEN = 1024
EPOCHS = 1
LR = 2e-4
GRAD_ACCUM = 8
GPU_MEMORY_FRACTION = 0.75  # of a 6 GB laptop card
LORA = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
EVAL_PER_BUCKET = 60
PROBES_PER_BUCKET = 6
INDIA_PROBES = [
    "I sleep at 2am every night because of my exams",
    "my parents want me to do engineering but I want to study design",
    "I've just been living on maggi this week",
    "my manager keeps calling me after office hours",
    "I moved to Bangalore for work and I don't know anyone here",
    "my in-laws criticise everything I do",
    "I failed my NEET attempt again",
    "what do you think I should do?",
]
REPORT_DIR = VAR_DIR / "chat_model"
TRAIN_LIMIT = None  # --smoke sets a small number


def read(name: str) -> list[dict]:
    return [json.loads(l) for l in (DATA_DIR / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def encode(tokenizer, conv: dict):
    """input ids + labels (-100 everywhere except trained assistant turns)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + [
        {"role": m["role"], "content": m["content"]} for m in conv["messages"]]
    trained = [False] + [m["role"] == "assistant" and m.get("train", False) for m in conv["messages"]]
    ids, labels = [], []
    for i in range(1, len(msgs)):
        if msgs[i]["role"] != "assistant":
            continue
        prompt = tokenizer.apply_chat_template(msgs[:i], add_generation_prompt=True, tokenize=True)
        full = tokenizer.apply_chat_template(msgs[:i + 1], tokenize=True)
        prompt, full = list(_ids(prompt)), list(_ids(full))
        new_ctx, new_reply = prompt[len(ids):], full[len(prompt):]
        ids += new_ctx + new_reply
        labels += [-100] * len(new_ctx) + (new_reply if trained[i] else [-100] * len(new_reply))
    ids, labels = ids[:MAX_LEN], labels[:MAX_LEN]
    return (ids, labels) if any(l != -100 for l in labels) else None


def _ids(x):
    return x["input_ids"] if isinstance(x, dict) or hasattr(x, "keys") else x


def reply_loss(model, ids, labels):
    """Mean cross-entropy over trained reply tokens. Only those positions get
    logits (151k-word vocabulary): full logits for 1024 tokens ran a 6 GB GPU out of memory."""
    import torch

    keep = [i for i in range(len(ids) - 1) if labels[i + 1] != -100]
    idx = torch.tensor(keep, device="cuda")
    logits = model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=idx).logits[0]
    target = torch.tensor([labels[i + 1] for i in keep], device="cuda")
    return torch.nn.functional.cross_entropy(logits.float(), target)


def load_model(adapter: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to("cuda")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
    return tok, model


CHECKPOINT_FILES = ("step.txt", "adapter_config.json", "adapter_model.safetensors")


def _complete(d) -> bool:
    return all((d / f).exists() for f in CHECKPOINT_FILES)


def save_checkpoint(model, ckpt, step: int) -> None:
    """Save beside, then swap: a shutdown or a file locked by OneDrive keeps the last good snapshot.

    A failed save is reported and training goes on; the next save tries again.
    """
    tmp = ckpt.with_name("checkpoint.tmp")
    try:
        (tmp / "step.txt").unlink(missing_ok=True)  # .tmp counts as complete only once step.txt is written last
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(str(tmp))
        (tmp / "step.txt").write_text(str(step))
        if ckpt.exists():
            shutil.rmtree(ckpt)
        tmp.rename(ckpt)
    except OSError as exc:
        print(f"checkpoint at step {step} not swapped in ({exc}); training goes on", flush=True)


def checkpoint_to_resume(ckpt):
    """The newest complete snapshot: checkpoint, or .tmp if a swap was cut short or blocked."""
    tmp = ckpt.with_name("checkpoint.tmp")
    found = [d for d in (ckpt, tmp) if _complete(d)]
    if not found:
        raise SystemExit(f"no complete checkpoint in {ckpt} to resume")
    best = max(found, key=lambda d: int((d / "step.txt").read_text()))
    if best == tmp:  # promote it, so the next save does not overwrite the folder being trained from
        try:
            if ckpt.exists():
                shutil.rmtree(ckpt)
            tmp.rename(ckpt)
            best = ckpt
        except OSError:
            pass
    return best


def set_aside_checkpoints(ckpt) -> None:
    """A fresh run never resumes an older snapshot, but keeps the newest as checkpoint.prev.

    So running without --resume by mistake can be undone: rename checkpoint.prev back to checkpoint.
    """
    tmp, prev = ckpt.with_name("checkpoint.tmp"), ckpt.with_name("checkpoint.prev")
    found = [d for d in (ckpt, tmp) if _complete(d)]
    if found:
        shutil.rmtree(prev, ignore_errors=True)
        max(found, key=lambda d: int((d / "step.txt").read_text())).rename(prev)
    for d in (ckpt, tmp):
        shutil.rmtree(d, ignore_errors=True)
        if d.exists():
            raise SystemExit(f"could not clear {d} (a file is locked?); close what holds it and start again")


def train(resume: bool = False) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model

    # Stay inside the card: past it, Windows silently spills into RAM and steps run ~4x slower.
    # Peak need is 3.7 GB (1024 tokens); over the cap PyTorch frees its cache or skips that conversation.
    torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
    if sys.platform == "win32":  # no idle sleep while this process runs (an overnight run stopped at step 225)
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    no_efficiency_mode()  # a windowless run was throttled to ~8 W (a 75 min run showed 258 min)
    tok, model = load_model(adapter=False)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    ckpt, start = ADAPTER_DIR.parent / "checkpoint", 0
    if resume:  # carry on from the last checkpoint after a crash or shutdown
        from peft import PeftModel

        found = checkpoint_to_resume(ckpt)
        model = PeftModel.from_pretrained(model, str(found), is_trainable=True)
        start = int((found / "step.txt").read_text())
        print(f"resuming from step {start}", flush=True)
    else:
        set_aside_checkpoints(ckpt)
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    model.print_trainable_parameters()

    data = [e for e in (encode(tok, c) for c in read("train")[:TRAIN_LIMIT]) if e]
    print(f"{len(data)} training conversations, {sum(len(i) for i, _ in data)} tokens", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    steps = math.ceil(len(data) * EPOCHS / GRAD_ACCUM)
    warmup = max(1, steps // 20)
    if start >= steps:
        raise SystemExit(f"checkpoint step {start} is past this run's {steps} steps: it is from another run")
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 0.5 * (1 + math.cos(math.pi * s / steps))))
    # shortcut: the optimizer's moments restart on resume and only the first epoch is skipped ahead (EPOCHS is 1)
    for _ in range(start):
        sched.step()
    model.train()
    rnd, step, running, t0, skipped = random.Random(0), start, [], time.time(), 0
    for epoch in range(EPOCHS):
        rnd.shuffle(data)
        for n, (ids, labels) in enumerate(data, 1):
            if epoch == 0 and n <= start * GRAD_ACCUM:
                continue  # done before the checkpoint (same shuffle: Random(0))
            try:
                loss = reply_loss(model, ids, labels) / GRAD_ACCUM
                loss.backward()
                running.append(loss.item() * GRAD_ACCUM)
            except (torch.OutOfMemoryError, torch.AcceleratorError) as exc:
                # Windows apps can take GPU memory mid-run; skip this conversation, don't lose the run.
                if "out of memory" not in str(exc):
                    raise
                skipped += 1
                loss = None
                torch.cuda.empty_cache()
                print(f"skipped a {len(ids)}-token conversation (GPU out of memory), {skipped} so far", flush=True)
            if n % GRAD_ACCUM == 0 or n == len(data):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0:
                    # Release cached blocks: on Windows a full card silently spills into RAM and runs ~3x slower.
                    torch.cuda.empty_cache()
                    eta = (time.time() - t0) / (step - start) * (steps - step) / 60
                    print(f"step {step}/{steps}  loss {sum(running[-200:]) / len(running[-200:]):.3f}  "
                          f"eta {eta:.0f} min", flush=True)
                if step % 100 == 0:  # checkpoint, so a crash keeps most of the work
                    save_checkpoint(model, ckpt, step)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    return {"steps": step, "minutes": round((time.time() - t0) / 60, 1),
            "final_loss": round(sum(running[-200:]) / len(running[-200:]), 3), "skipped_out_of_memory": skipped}


def held_out_sample() -> dict[str, list[dict]]:
    by_bucket = defaultdict(list)
    for c in read("test"):
        by_bucket[c["bucket"]].append(c)
    rnd = random.Random(1)
    for b in by_bucket:
        rnd.shuffle(by_bucket[b])
    return by_bucket


def loss_by_bucket(tok, model, sample) -> dict[str, float]:
    import torch

    out = {}
    model.eval()
    for bucket, convs in sorted(sample.items()):
        total, count = 0.0, 0
        for c in convs[:EVAL_PER_BUCKET]:
            e = encode(tok, c)
            if not e:
                continue
            with torch.inference_mode():
                loss = reply_loss(model, *e)
            n = sum(1 for l in e[1][1:] if l != -100)
            total, count = total + loss.item() * n, count + n
        out[bucket] = round(total / count, 4)
    return out


def generate(tok, model, history) -> str:
    import torch

    ids = tok.apply_chat_template(build_messages(history), add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    ids = {k: v.to("cuda") for k, v in ids.items()}
    torch.manual_seed(0)  # same draws for base and tuned, and across runs
    with torch.inference_mode():  # as in the app: best of CANDIDATES sampled replies
        out = model.generate(**ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=0.7, top_p=0.9,
                             repetition_penalty=1.1, num_return_sequences=CANDIDATES,
                             pad_token_id=tok.eos_token_id)
    start = ids["input_ids"].shape[1]
    return best_of([trim(tok.decode(row[start:], skip_special_tokens=True)) for row in out])


def probes(sample) -> list[tuple[str, str]]:
    everyday = json.loads((BASE_DIR / "tests" / "data" / "everyday_chat.json").read_text(encoding="utf-8"))["messages"]
    out = [(f"held-out {b}", c["messages"][0]["content"]) for b, convs in sorted(sample.items())
           for c in convs[:PROBES_PER_BUCKET]]
    out += [("everyday chat", m) for m in everyday[:12]] + [("india", m) for m in INDIA_PROBES]
    return out


def evaluate(train_info: dict | None) -> dict:
    tok, model = load_model(adapter=True)
    sample = held_out_sample()
    with model.disable_adapter():
        base_loss = loss_by_bucket(tok, model, sample)
    tuned_loss = loss_by_bucket(tok, model, sample)
    rows = []
    for kind, text in probes(sample):
        history = [{"role": "user", "content": text}]
        with model.disable_adapter():
            base = generate(tok, model, history)
        tuned = generate(tok, model, history)
        rows.append({"kind": kind, "message": text, "base": base, "tuned": tuned,
                     "base_faults": screen_reply(base, text), "tuned_faults": screen_reply(tuned, text)})

    def rate(key):
        return {"with_any_fault": sum(bool(r[key]) for r in rows) / len(rows),
                "by_fault": {f: sum(f in r[key] for r in rows) for f in sorted({f for r in rows for f in r[key]})}}

    def avg_words(key):
        return round(sum(len(r[key].split()) for r in rows) / len(rows), 1)

    def asks_question(key):
        return round(sum(r[key].rstrip().endswith("?") or "?" in r[key] for r in rows) / len(rows), 3)

    def kind_and_warm(key):  # acknowledges the feeling, and not curt, blaming or dismissive
        return round(sum(warm(r[key]) and not unkind(r[key]) for r in rows) / len(rows), 3)

    result = {
        "base_model": BASE_MODEL, "lora": LORA, "train": train_info,
        "data_report": json.loads((DATA_DIR / "report.json").read_text(encoding="utf-8")),
        "held_out_loss": {"base": base_loss, "tuned": tuned_loss},
        "held_out_perplexity": {k: {b: round(math.exp(v), 2) for b, v in d.items()}
                                for k, d in (("base", base_loss), ("tuned", tuned_loss))},
        "probes": len(rows),
        "faults": {"base": rate("base_faults"), "tuned": rate("tuned_faults")},
        "avg_reply_words": {"base": avg_words("base"), "tuned": avg_words("tuned")},
        "asks_a_question": {"base": asks_question("base"), "tuned": asks_question("tuned")},
        "kind_and_warm": {"base": kind_and_warm("base"), "tuned": kind_and_warm("tuned")},
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "eval.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (REPORT_DIR / "probes.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["# Chat model probe replies (base vs fine-tuned)", ""]
    for r in rows:
        lines += [f"## [{r['kind']}] {r['message']}", "",
                  f"**Base** {('— faults: ' + ', '.join(r['base_faults'])) if r['base_faults'] else ''}",
                  "", r["base"], "",
                  f"**Fine-tuned** {('— faults: ' + ', '.join(r['tuned_faults'])) if r['tuned_faults'] else ''}",
                  "", r["tuned"], ""]
    (REPORT_DIR / "probes.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "data_report"}, indent=1))
    return result


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--smoke" in argv:
        global ADAPTER_DIR, REPORT_DIR, TRAIN_LIMIT, EVAL_PER_BUCKET, PROBES_PER_BUCKET, INDIA_PROBES
        ADAPTER_DIR, REPORT_DIR = VAR_DIR / "chat_model_smoke" / "adapter", VAR_DIR / "chat_model_smoke"
        TRAIN_LIMIT, EVAL_PER_BUCKET, PROBES_PER_BUCKET, INDIA_PROBES = 48, 3, 1, INDIA_PROBES[:2]
    info = None if "--eval-only" in argv else train(resume="--resume" in argv)
    if info:
        import torch

        torch.cuda.empty_cache()  # the training model is gone; start the evaluation with a clean card
    evaluate(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
