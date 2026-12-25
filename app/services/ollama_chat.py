"""Everyday replies by the 4B model. Same prompt and same checks as the older chat model."""

from __future__ import annotations

import re

from app.services import ollama
from app.services.chat_model import best_of, build_messages, screen_reply, trim

ANSWER_PROMPT = (
    "You are MindBridge, a warm companion for sleep and daily habits. You are not a doctor. Answer the question in two or "
    "three short sentences of simple, friendly English, using ONLY the facts below. If they do not answer it, say you don't "
    "know. Respect the limits. Never mention medicines, a diagnosis, links or phone numbers. Do not mention \"facts\" or "
    "\"cards\". End with one gentle question about them.\n\n"
)
# The shared prompt was written for a smaller model that sounded cold; this one then called an ordinary night "really hard".
MOOD = ("\n\nMatch their mood. If they share something ordinary or good, answer lightly or be glad with them, and do not call "
        "it hard. Always write your reply in English, even when they write in Hindi or Tamil.")
_NUMBER = re.compile(r"\d+")


class OllamaChat:
    available = True  # a call that fails is caught by the engine, and the scripted reply stands

    def reply(self, history: list[dict], note: str = "") -> str:
        messages, tries = build_messages(history, note), []
        messages[0]["content"] += MOOD
        for _ in range(2):  # a second try only when the first fails a check
            tries.append(trim(ollama.ask(messages, temperature=0.7, max_tokens=90)))
            if not screen_reply(tries[-1], history[-1]["content"]):
                break
        return best_of(tries)

    def answer(self, question: str, cards: list[dict]) -> str:
        facts = "\n".join(f"- {c['fact']} Limits: {c['limits']}" for c in cards)
        return trim(ollama.ask([{"role": "system", "content": ANSWER_PROMPT + facts}, {"role": "user", "content": question}],
                               temperature=0.3, max_tokens=130))


def answer_faults(text: str, question: str, cards: list[dict]) -> list[str]:
    """The usual checks (advice is fine, they asked) plus: every number must come from the cards or the question."""
    known = set(_NUMBER.findall(question + " ".join(c["fact"] + c["limits"] for c in cards)))
    faults = [f for f in screen_reply(text, question) if f not in ("unasked_advice", "curt")]
    return faults + (["number_not_in_cards"] if set(_NUMBER.findall(text)) - known else [])
