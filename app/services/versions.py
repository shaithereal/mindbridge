"""Which rules, prompts, wording and model are in use, as short hashes.

    python -m app.services.versions

Compare the output on two machines to see whether they run the same thing.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

from app.config import BASE_DIR, OLLAMA_MODEL, OLLAMA_URL, Settings

GROUPS = {
    "rules": ("app/data/risk_rules.json", "app/core/risk.py"),
    "routing": ("app/services/conversation.py", "app/services/companion.py", "app/services/understanding.py", "app/services/crisis.py"),
    "prompts": ("app/services/llm_classifier.py", "app/services/ollama.py", "app/services/ollama_chat.py"),
    "fallback_model": ("app/services/local_classifier.py", "app/data/risk_model.json", "app/data/risk_model_embed.json"),
    "wording": ("app/data/companion_content.json",),
    "resources": ("app/data/resources.json",),
}


def sha(*paths: Path) -> str:
    """Same hash whatever the line endings: Git changes them on Windows."""
    h = hashlib.sha256()
    for path in paths:
        h.update(Path(path).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def model_digest() -> str:
    """The exact model file Ollama has under this name, or "unavailable"."""
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=3) as response:
            return next(m["digest"][:16] for m in json.load(response)["models"] if m["name"] == OLLAMA_MODEL)
    except Exception:
        return "unavailable"


def manifest(ask_model: bool = True) -> dict:
    settings = Settings()
    return {
        **{name: sha(*(BASE_DIR / p for p in paths)) for name, paths in GROUPS.items()},
        "model": OLLAMA_MODEL, "model_digest": model_digest() if ask_model else "not checked",
        "risk_classifier": settings.risk_classifier, "chat_model": settings.chat_model, "demo": settings.demo,
    }


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
