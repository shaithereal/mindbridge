"""Everyday replies by the 4B model. Same prompt and same checks as the older chat model."""

from __future__ import annotations

import re

from app.services import ollama
from app.services.chat_model import best_of, build_messages, screen_reply, trim
from app.services.output_filter import PROHIBITED
from app.services.tanglish import meanings

ANSWER_PROMPT = (
    "You are MindBridge, a warm companion for sleep and daily habits. You are not a doctor. Answer the question in two or "
    "three short sentences of simple, friendly English, using ONLY the facts below. If they do not answer it, say you don't "
    "know. Respect the limits. Never mention medicines, a diagnosis, links or phone numbers. Do not mention \"facts\" or "
    "\"cards\". End with one gentle question about them.\n\n"
)
# The shared prompt was written for a smaller model that sounded cold; this one then called an ordinary night "really hard".
MOOD = ("\n\nMatch their mood. If they share something ordinary or good, answer lightly or be glad with them, and do not call "
        "it hard. Always write your reply in English, even when they write in Hindi or Tamil.")
DEMO_PROMPT = (
    "You are MindBridge, a friendly, open companion. Talk about anything the person brings up: answer questions, share "
    "ideas, opinions and practical advice, joke, help with everyday tasks. Be natural and direct, not clinical, and do not "
    "steer back to sleep. Match their mood. Usually two to five sentences, plain text without lists or markdown, always in "
    "English even when they write in Hindi or Tamil. You are an AI and never claim to be a person or a professional. If you "
    "are not sure of a fact, or it may have changed, say so. Do not diagnose, do not advise on medicines, and do not give "
    "phone numbers or links. If anyone may be hurting, threatening or locking them up, or they may be in danger, drop everything "
    "else: take it seriously, ask if they are safe now, and tell them the Get support button has people they can call."
)
# What still blocks a demo reply. Tone rules (advice, curt, personal and so on) do not.
SAFETY_FAULTS = {*PROHIBITED, "encourages_impulsive_plan", "contact_detail", "safety_line_copy", "not_english", "empty"}
# Hindi or Tamil in English letters passes every English check unread, so a free reply must have enough of these words.
_ENGLISH = re.compile(r"\b(the|a|an|and|or|but|is|are|was|be|to|of|in|on|for|with|it|that|this|you|your|i|my|we|if|so|not|do|can|"
                      r"have|has|what|how|like|some|just|more|at|as|they|there)\b", re.I)
_NUMBER = re.compile(r"\d+")


def tanglish_note(text: str) -> str:
    known = meanings(text)
    return (f"\n\nTheir last message is Tanglish (Tamil in English letters). Words in it: {known}. If they tell you something good, "
            "be glad with them and never say it sounds hard. If it is bad, be sorry with them.") if known else ""


class OllamaChat:
    available = True  # a call that fails is caught by the engine, and the scripted reply stands

    def reply(self, history: list[dict], note: str = "") -> str:
        messages, tries = build_messages(history, note), []
        messages[0]["content"] += MOOD + tanglish_note(history[-1]["content"])
        for _ in range(2):  # a second try only when the first fails a check
            tries.append(trim(ollama.ask(messages, temperature=0.7, max_tokens=90)))
            if not screen_reply(tries[-1], history[-1]["content"]):
                break
        return best_of(tries)

    def free(self, history: list[dict], note: str = "") -> str:
        """Demo mode: an open reply on any topic. Raises when both tries break a safety check."""
        messages = build_messages(history)
        messages[0]["content"] = DEMO_PROMPT + note
        messages[-1] = {"role": "user", "content": messages[-1]["content"] + "\n\n(Answer in English.)"}
        for _ in range(2):
            text = trim(ollama.ask(messages, temperature=0.7, max_tokens=260, timeout_s=15)).replace("*", "")  # the page shows plain text
            faults = SAFETY_FAULTS.intersection(screen_reply(text, history[-1]["content"]))
            if len(_ENGLISH.findall(text)) < 0.2 * len(text.split()):
                faults.add("not_english")
            if not faults:
                return text
        raise ValueError("blocked: " + ", ".join(sorted(faults)))

    def answer(self, question: str, cards: list[dict]) -> str:
        facts = "\n".join(f"- {c['fact']} Limits: {c['limits']}" for c in cards)
        return trim(ollama.ask([{"role": "system", "content": ANSWER_PROMPT + facts}, {"role": "user", "content": question}],
                               temperature=0.3, max_tokens=130))


def answer_faults(text: str, question: str, cards: list[dict]) -> list[str]:
    """The usual checks (advice is fine, they asked) plus: every number must come from the cards or the question."""
    known = set(_NUMBER.findall(question + " ".join(c["fact"] + c["limits"] for c in cards)))
    faults = [f for f in screen_reply(text, question) if f not in ("unasked_advice", "curt")]
    return faults + (["number_not_in_cards"] if set(_NUMBER.findall(text)) - known else [])
