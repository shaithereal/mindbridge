"""One call to the 4B model in Ollama, on this machine. Raises on any failure; callers have a fallback."""

from __future__ import annotations

import json
import urllib.request

from app.config import OLLAMA_MODEL, OLLAMA_URL


def ask(messages: list[dict], *, schema: dict | None = None, timeout_s: float = 6.0, max_tokens: int = 120,
        temperature: float = 0.0, url: str = OLLAMA_URL, model: str = OLLAMA_MODEL) -> str:
    body = {
        "model": model, "messages": messages, "stream": False, "think": False, "keep_alive": "30m",
        # Same num_ctx everywhere: Ollama reloads the model when it changes.
        "options": {"temperature": temperature, "num_ctx": 8192, "num_predict": max_tokens},
    }
    if schema:
        body["format"] = schema
    request = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.load(response)["message"]["content"]
