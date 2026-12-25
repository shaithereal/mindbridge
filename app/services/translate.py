"""English to Hindi and Tamil on this machine: IndicTrans2 distilled 200M (AI4Bharat, MIT), on the processor.

The weights are run by the small forward pass below, not by the code shipped with the model: that code needs an older
transformers version. Same standard encoder-decoder (pre-norm, sinusoidal positions).

Only checked English replies are translated here. Crisis lines, helplines and other fixed wording never are.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from pathlib import Path

from app.config import MODEL_CACHE_DIR

log = logging.getLogger("mindbridge.translate")

FOLDER = MODEL_CACHE_DIR / "indictrans2-en-indic"
TAGS = {"hi": "hin_Deva", "ta": "tam_Taml"}
SCRIPT = {"hi": re.compile("[\u0904-\u0939]"), "ta": re.compile("[\u0b85-\u0bb9]")}
PAD, EOS, UNK = 1, 2, 3
LAYERS, HEADS, WIDTH = 18, 8, 512
BEAMS = 4
_NUMBER = re.compile(r"\d+")


class TranslationError(RuntimeError):
    """The translation is missing or cannot be trusted. The caller shows the English reply."""


def _to_tamil(text: str) -> str:
    """The model writes every language in Devanagari letters; Tamil sits at a fixed distance and has fewer consonants."""
    out = []
    for ch in text:
        at = ord(ch) - 0x0900
        if not 0 <= at < 0x80 or ch in "।॥" or 0x66 <= at <= 0x6F:
            out.append(ch)
            continue
        if 0x15 <= at <= 0x28 and at != 0x1C and (at - 0x15) % 5 not in (0, 4):
            at -= (at - 0x15) % 5
        elif at in (0x2B, 0x2C, 0x2D):
            at = 0x2A
        elif at == 0x36:
            at = 0x37
        out.append(chr(0x0B80 + at))
    return "".join(out)


def _split(text: str) -> list[str]:
    """Sentence by sentence: whole paragraphs lose sentences."""
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _words(sentence: str) -> str:
    """Punctuation apart from words, as in the model's training text. "1:30" and "7.5" stay whole."""
    sentence = sentence.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("—", " - ")
    sentence = re.sub(r"(?<!\d)([.,:;])|([.,:;])(?!\d)|([!?\"()])", lambda m: f" {m[0]} ", sentence)
    return re.sub(r"\s+", " ", re.sub(r"(\w)'(\w)", r"\1 '\2", sentence)).strip()


def _tidy(text: str) -> str:
    text = re.sub(r"\s+([.,!?;:।)])", r"\1", text)
    return re.sub(r"(\d)\s*:\s*(\d)", r"\1:\2", re.sub(r"\s+", " ", text)).strip()


class Translator:
    def __init__(self, folder: Path = FOLDER):
        import torch
        from safetensors.torch import load_file
        from sentencepiece import SentencePieceProcessor

        self.torch = torch
        torch.set_num_threads(4)  # measured on a 16-thread laptop: 4 took 1.7 s a reply, the default 10 took 2.6 s
        self.w = load_file(str(folder / "model.safetensors"))
        self.spm = SentencePieceProcessor(model_file=str(folder / "model.SRC"))
        self.source = json.loads((folder / "dict.SRC.json").read_text(encoding="utf-8"))
        self.target = {v: k for k, v in json.loads((folder / "dict.TGT.json").read_text(encoding="utf-8")).items()}
        half = WIDTH // 2
        angles = torch.arange(300).unsqueeze(1) * torch.exp(torch.arange(half) * -(math.log(10000) / (half - 1)))
        self.positions = torch.cat([angles.sin(), angles.cos()], dim=1)
        self._lock = threading.Lock()

    def _linear(self, name, x):
        return self.torch.nn.functional.linear(x, self.w[name + ".weight"], self.w[name + ".bias"])

    def _norm(self, name, x):
        return self.torch.nn.functional.layer_norm(x, (WIDTH,), self.w[name + ".weight"], self.w[name + ".bias"])

    def _embed(self, side, ids, start):
        x = self.torch.nn.functional.embedding(ids, self.w[f"model.{side}.embed_tokens.weight"]) * math.sqrt(WIDTH)
        first = PAD + 1 + start
        return self._norm(f"model.{side}.layernorm_embedding", x + self.positions[first:first + ids.shape[1]])

    def _heads(self, x):
        return x.view(x.shape[0], x.shape[1], HEADS, -1).transpose(1, 2)

    def _attend(self, name, x, key, value):
        y = self.torch.nn.functional.scaled_dot_product_attention(self._heads(self._linear(name + ".q_proj", x)), key, value)
        return self._linear(name + ".out_proj", y.transpose(1, 2).flatten(2))

    def _keys(self, name, x):
        return self._heads(self._linear(name + ".k_proj", x)), self._heads(self._linear(name + ".v_proj", x))

    def _feed(self, name, x):
        y = self._norm(name + ".final_layer_norm", x)
        return x + self._linear(name + ".fc2", self.torch.nn.functional.gelu(self._linear(name + ".fc1", y)))

    def _encode(self, ids):
        x = self._embed("encoder", ids, 0)
        for i in range(LAYERS):
            name = f"model.encoder.layers.{i}"
            y = self._norm(name + ".self_attn_layer_norm", x)
            x = self._feed(name, x + self._attend(name + ".self_attn", y, *self._keys(name + ".self_attn", y)))
        return self._norm("model.encoder.layer_norm", x)

    def _step(self, ids, at, memory, cache):
        """Scores for the next token; `cache` holds the earlier tokens' keys and values."""
        x = self._embed("decoder", ids, at)
        for i in range(LAYERS):
            name = f"model.decoder.layers.{i}"
            y = self._norm(name + ".self_attn_layer_norm", x)
            k, v = self._keys(name + ".self_attn", y)
            if cache[i]:
                k, v = self.torch.cat([cache[i][0], k], 2), self.torch.cat([cache[i][1], v], 2)
            cache[i] = (k, v)
            x = x + self._attend(name + ".self_attn", y, k, v)
            x = x + self._attend(name + ".encoder_attn", self._norm(name + ".encoder_attn_layer_norm", x), *memory[i])
            x = self._feed(name, x)
        x = self._norm("model.decoder.layer_norm", x[:, -1])
        return self.torch.log_softmax(x @ self.w["lm_head.weight"].T, -1)

    def _sentence(self, sentence: str, language: str) -> str:
        torch = self.torch
        pieces = ["eng_Latn", TAGS[language], *self.spm.encode_as_pieces(_words(sentence))]
        ids = torch.tensor([[self.source.get(p, UNK) for p in pieces] + [EOS]])
        encoded = self._encode(ids)
        memory = [self._keys(f"model.decoder.layers.{i}.encoder_attn", encoded) for i in range(LAYERS)]
        cache, beams, scores, done = [None] * LAYERS, [[EOS]], torch.zeros(1), []
        limit = min(250, 3 * ids.shape[1] + 20)
        for at in range(limit):
            step = self._step(torch.tensor([[b[-1]] for b in beams]), at, [(k.expand(len(beams), -1, -1, -1), v.expand(len(beams), -1, -1, -1))
                                                                          for k, v in memory], cache)
            total, best = (scores.unsqueeze(1) + step).flatten().topk(2 * BEAMS)
            size, kept, new = step.shape[1], [], []
            for score, index in zip(total.tolist(), best.tolist()):
                parent, token = divmod(index, size)
                if token == EOS:
                    done.append((score / (at + 1), beams[parent][1:]))
                elif len(new) < BEAMS:
                    kept.append(parent)
                    new.append((score, beams[parent] + [token]))
            if len(done) >= BEAMS:
                break
            scores, beams = torch.tensor([s for s, _ in new]), [b for _, b in new]
            order = torch.tensor(kept)
            cache = [(k[order], v[order]) for k, v in cache]
        if not done:
            raise TranslationError("no complete sentence")
        text = "".join(self.target.get(t, "") for t in max(done)[1]).replace("▁", " ")
        text = _tidy(_to_tamil(text) if language == "ta" else text)
        return text if text[-1:] in tuple(".!?।") else text + "."

    def translate(self, text: str, language: str) -> str:
        with self._lock, self.torch.inference_mode():
            out = " ".join(self._sentence(s, language) for s in _split(text))
        faults = translation_faults(text, out, language)
        if faults:
            raise TranslationError(", ".join(faults))
        return out


def translation_faults(english: str, translated: str, language: str) -> list[str]:
    """What code can check without knowing the language: script, numbers, length, and no sentence repeated or lost."""
    faults = []
    if len(SCRIPT[language].findall(translated)) < len(re.findall("[A-Za-z]", translated)) + 2:
        faults.append("wrong script")
    if sorted(map(int, _NUMBER.findall(english))) != sorted(map(int, _NUMBER.findall(translated))):
        faults.append("numbers changed")
    if not 0.4 <= len(translated) / max(len(english), 1) <= 2.5:
        faults.append("length")
    if re.search(r"(\S+)(?:\s+\1){2,}", translated):
        faults.append("repeats itself")
    return faults


_shared: list = []  # [Translator or None] once loaded
_loading = threading.Lock()


def translate(text: str, language: str, folder: Path = FOLDER) -> str:
    """Raises TranslationError when the model or its packages are missing, or the result fails a check."""
    with _loading:
        if not _shared:
            try:
                _shared.append(Translator(folder))
            except (ImportError, FileNotFoundError) as exc:  # not installed: do not try again
                log.warning("translator not installed (%s); replies stay in English", exc)
                _shared.append(None)
            except Exception as exc:  # for example short of memory just now: the next reply tries again
                log.warning("translator could not load (%s); this reply stays in English", exc)
                raise TranslationError("could not load") from exc
    if _shared[0] is None:
        raise TranslationError("not installed")
    return _shared[0].translate(text, language)


def warm_up() -> None:
    """Load in the background: it takes several seconds and the first person should not wait for it."""
    def load():
        try:
            translate("Hello.", "hi")
        except TranslationError:
            pass  # logged above, or a check failed on this short line; either way the model is loaded

    threading.Thread(target=load, daemon=True, name="translator-warm-up").start()
