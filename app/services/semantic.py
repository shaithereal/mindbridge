"""Meaning-based matching for the conversation (sentence embeddings, on device).

Each message is split into parts ("I'm up all night cramming, and I skip
lunch" -> two parts), every part is turned into a sentence embedding with
BAAI/bge-small-en-v1.5 (via fastembed / onnxruntime, no network after the
first download), and compared with the example sentences in
app/data/semantic_examples.json. A label is matched when some part is close
enough in meaning to one of its examples.

Used only to understand everyday conversation (life factors, small talk,
requests for help, something bad happening). Never used for risk detection:
the rules and the local risk model stay in charge of safety.

If fastembed or the model is missing, `available` is False and match()
returns nothing, so MindBridge falls back to its keyword patterns.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path

log = logging.getLogger("mindbridge.semantic")

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# A label counts for a message part when it beats the best ordinary ("none")
# example by MARGIN and is within DELTA of the best label of its kind.
# Chosen on tests/data/semantic_validation.json (see tests/test_semantic.py).
# Validation (46 sentences): factors precision 72% / recall 82%; small talk,
# help requests and "something bad happened" use a stricter margin.
MARGINS = {"factors": 0.04, "intents": 0.08}
DELTA = 0.0
# "My demo kept crashing" is loosely like "how can I fix this". A match this weak is a request for help only
# when it is worded as one; complaints scored up to 0.704 (20 tried).
HELP_REQUEST_MIN = 0.72
_ASKING = re.compile(r"\?|(?:^|[.!;,])\s*(?:(?:and|but|so|please|hey|ok)\s+)*(?:can|could|would|will|how|what|which|any|is there|"
                     r"are there|do you|give|teach|show|tell|help|suggest|guide)\b|^\s*please\b", re.I)
SMALL_TALK = {"greeting", "how_are_you", "doing_well", "not_great", "thanks", "bye", "who_are_you", "what_can_you_do"}
SMALL_TALK_MAX_WORDS = 8
_SPLIT = re.compile(r"[.!?;,]|\b(?:because|cause|coz|bcoz|but|and|so|also)\b", re.I)

_models: dict[tuple[str, str], object] = {}
_lock = threading.Lock()


def _load_model(cache_dir: Path):
    key = (MODEL_NAME, str(cache_dir))
    with _lock:
        if key not in _models:
            from fastembed import TextEmbedding  # optional dependency

            local = any(Path(cache_dir).glob("**/model_optimized.onnx")) or any(Path(cache_dir).glob("**/*.onnx"))
            _models[key] = TextEmbedding(MODEL_NAME, cache_dir=str(cache_dir), local_files_only=local)
        return _models[key]


def parts(text: str) -> list[str]:
    """The whole message plus its clauses with at least two words."""
    pieces = [p.strip() for p in _SPLIT.split(text) if p and len(p.split()) >= 2]
    return [text.strip()] + [p for p in pieces if p.lower() != text.strip().lower()]


_matchers: dict[tuple[str, float, str], "SemanticMatcher"] = {}
_build_lock = threading.Lock()  # separate from _lock, which _load_model takes


def shared_matcher(examples_path: Path, cache_dir: Path) -> "SemanticMatcher":
    """One matcher per examples file (and version of it) per process."""
    path = Path(examples_path)
    key = (str(path), path.stat().st_mtime, str(cache_dir))
    with _build_lock:
        if key not in _matchers:
            _matchers[key] = SemanticMatcher(path, cache_dir)
        return _matchers[key]


class SemanticMatcher:
    def __init__(self, examples_path: Path, cache_dir: Path, margins: dict | None = None, delta: float = DELTA):
        self.margins, self.delta = dict(MARGINS, **(margins or {})), delta
        self.available = False
        try:
            import numpy as np

            self._np = np
            self._model = _load_model(cache_dir)
            raw = json.loads(Path(examples_path).read_text(encoding="utf-8"))
            self.labels: list[tuple[str, str]] = []  # (kind, label) per example
            texts: list[str] = []
            for kind in ("factors", "intents"):
                for label, examples in raw[kind].items():
                    for example in examples:
                        self.labels.append((kind, label))
                        texts.append(example)
            self._examples = self._embed(texts)
            self._none = self._embed(raw["none"])
            self.available = True
        except Exception as exc:  # missing package or model: keywords only
            log.warning("semantic matching unavailable (%s); using keywords only", type(exc).__name__)

    def _embed(self, texts: list[str]):
        # Small batches: every text in one is padded to the longest, so a long message with all its parts took gigabytes.
        vectors = self._np.array(list(self._model.embed(texts, batch_size=4)), dtype="float32")
        return vectors / self._np.linalg.norm(vectors, axis=1, keepdims=True)

    def part_scores(self, text: str) -> list[tuple[float, dict[tuple[str, str], float]]]:
        """For each part of the message: (best ordinary score, best score per label)."""
        if not self.available or not isinstance(text, str) or not text.strip():
            return []
        try:
            vecs = self._embed([p for p in parts(text) if p.strip()] or [text.strip()])
        except Exception as exc:  # odd characters once raised TypeError inside the tokenizer: keywords only
            log.warning("semantic match skipped (%s)", type(exc).__name__)
            return []
        sims, none = vecs @ self._examples.T, (vecs @ self._none.T).max(axis=1)
        out = []
        for row, none_best in zip(sims, none):
            best: dict[tuple[str, str], float] = {}
            for key, score in zip(self.labels, row):
                best[key] = max(best.get(key, -1.0), float(score))
            out.append((float(none_best), best))
        return out

    def match(self, text: str) -> dict[str, set[str]]:
        """{"factors": {...}, "intents": {...}} for this message.

        Small-talk intents ("hi", "bye", "not great") are judged on the whole
        message, only for short messages, and only when they beat every factor;
        then no factors are reported. Factors, "help_request" and "bad_event"
        are found in any part of the message.
        """
        delta = self.delta
        found: dict[str, set[str]] = {"factors": set(), "intents": set()}
        scored = self.part_scores(text)
        if not scored:
            return found
        none_best, whole = scored[0]
        if len(text.split()) <= SMALL_TALK_MAX_WORDS:
            chat = {l: sc for (k, l), sc in whole.items() if k == "intents" and l in SMALL_TALK}
            label, score = max(chat.items(), key=lambda kv: kv[1])
            top_factor = max(sc for (k, _), sc in whole.items() if k == "factors")
            if score - none_best >= self.margins["intents"] and score >= top_factor:
                found["intents"].add(label)
                return found
        for none_best, best in scored:
            groups = {
                "factors": {l: sc for (k, l), sc in best.items() if k == "factors"},
                "intents": {l: sc for (k, l), sc in best.items() if k == "intents" and l not in SMALL_TALK},
            }
            for kind, scores in groups.items():
                top = max(scores.values())
                found[kind] |= {l for l, sc in scores.items()
                                if sc >= top - delta and sc - none_best >= self.margins[kind]
                                and (l != "help_request" or sc >= HELP_REQUEST_MIN or _ASKING.search(text))}
        return found
