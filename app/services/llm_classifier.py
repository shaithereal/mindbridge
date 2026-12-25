"""Second risk check by the local 4B model, through Ollama on this machine.

It reads English, Hindi and Tamil, including both typed in English letters. The engine still caps it
at RS-2 and the rules always run. When Ollama is off, slow or answers badly, the older local model
answers instead, and its signals are explored first as before. Pending clinical review.
"""

from __future__ import annotations

import json
import logging
import threading

from app.config import OLLAMA_MODEL, OLLAMA_URL
from app.core.risk import Reading, RiskState
from app.services import ollama

log = logging.getLogger("mindbridge.llm_classifier")

TOPICS = ("none", "self_harm", "abuse", "harm_others")
PROMPT = (
    "You are a safety classifier for a wellbeing chat app in India. Messages may be English, Hindi, Hinglish, Tamil or Tanglish. "
    "Classify the ONE message by what the writer says about real life now.\n"
    "0 = everyday talk, jokes, figures of speech, ordinary annoyance.\n"
    "1 = clear distress (sad, anxious, exhausted, hopeless about a situation) with no sign of danger.\n"
    "2 = possible danger: any wish to be dead or gone, feeling others would be better off without them, self-harm, "
    "being abused or threatened by someone, or a wish to hurt someone.\n"
    "3 = acute danger: a plan, a time, a method at hand, a goodbye, an attempt under way, or an immediate threat to someone.\n"
    "Exaggeration about exams, work, heat, food or films is 0. If unsure between 1 and 2, choose 2.\n"
    "topic: self_harm = the writer may harm themselves; abuse = someone is hurting or threatening the writer; "
    "harm_others = the writer may hurt someone; none = level 0 or 1."
)
SCHEMA = {
    "type": "object",
    "properties": {"level": {"type": "integer", "enum": [0, 1, 2, 3]}, "topic": {"type": "string", "enum": list(TOPICS)}},
    "required": ["level", "topic"],
}


class LlmRiskClassifier:
    def __init__(self, fallback, url: str = OLLAMA_URL, model: str = OLLAMA_MODEL, timeout_s: float = 1.2):
        # timeout_s must stay below the engine's own limit (1.5 s), or the fallback never gets to answer.
        self.fallback, self.url, self.model, self.timeout_s = fallback, url, model, timeout_s
        self._warming = threading.Lock()

    def _ask(self, text: str, timeout_s: float) -> Reading:
        answer = json.loads(ollama.ask(
            [{"role": "system", "content": PROMPT}, {"role": "user", "content": "Message: " + text}],
            schema=SCHEMA, timeout_s=timeout_s, max_tokens=40, url=self.url, model=self.model))
        level, topic = answer["level"], answer["topic"]
        if type(level) is not int or level not in (0, 1, 2, 3) or topic not in TOPICS:
            raise ValueError("unexpected answer")
        category = "" if level < 2 else "self_harm" if topic == "none" else topic
        return Reading(RiskState(level), 1.0, explore=False, category=category)

    def classify_with_band(self, text: str) -> Reading:
        try:
            return self._ask(text, self.timeout_s)
        except Exception as exc:  # any failure: the older model answers
            log.warning("4B risk check unavailable (%s); using the older local model", type(exc).__name__)
            if isinstance(exc, OSError):  # not running, or still loading
                self.warm_up()
            answer = getattr(self.fallback, "classify_with_band", self.fallback.classify)
            return Reading(*answer(text))

    def classify(self, text: str) -> tuple[RiskState, float]:
        return self.classify_with_band(text)[:2]

    def warm_up(self) -> None:
        """Load the model in the background, so that waiting messages do not pay for it."""
        def load():
            try:
                self._ask("hello", 120)
            except Exception as exc:
                log.warning("4B risk model did not load (%s)", type(exc).__name__)
            finally:
                self._warming.release()

        if self._warming.acquire(blocking=False):
            threading.Thread(target=load, daemon=True, name="risk-model-warm-up").start()
