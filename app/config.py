"""Central configuration for the MindBridge prototype.

Stdlib only (plus python-dotenv for MINDBRIDGE_* settings in .env).
MindBridge uses no external AI service: nothing a person types leaves this
server.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is expected to be present
    pass


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "app" / "data"

RESOURCES_PATH = DATA_DIR / "resources.json"
EXERCISES_PATH = DATA_DIR / "exercises.json"
RISK_RULES_PATH = DATA_DIR / "risk_rules.json"
COMPANION_CONTENT_PATH = DATA_DIR / "companion_content.json"
KNOWLEDGE_CARDS_PATH = DATA_DIR / "knowledge_cards.json"
SEMANTIC_EXAMPLES_PATH = DATA_DIR / "semantic_examples.json"
# Sentence-embedding model files (downloaded once; git-ignored). Fixed path so
# every run and test reuses the same download.
MODEL_CACHE_DIR = Path(os.environ.get("MINDBRIDGE_MODEL_DIR", BASE_DIR / "var" / "models"))
# The trained chat-model adapter the app uses. Shipped in the repo so a fresh clone works;
# training writes to var/chat_model/adapter instead and a new model is copied here on purpose.
CHAT_ADAPTER_DIR = Path(os.environ.get("MINDBRIDGE_CHAT_ADAPTER", BASE_DIR / "models" / "chat_adapter"))

# The 4B model runs in Ollama on this machine. 127.0.0.1, not localhost: Windows tries IPv6 first, 2 s per call.
OLLAMA_URL = os.environ.get("MINDBRIDGE_OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("MINDBRIDGE_OLLAMA_MODEL", "qwen3.5:4b")

# Phase 4 runtime data (git-ignored). Holds no message text.
VAR_DIR = Path(os.environ.get("MINDBRIDGE_VAR_DIR", BASE_DIR / "var"))
SESSIONS_DIR = VAR_DIR / "sessions"
AUDIT_LOG_PATH = VAR_DIR / "audit.jsonl"
FEEDBACK_LOG_PATH = VAR_DIR / "feedback.jsonl"
REVIEW_DIR = VAR_DIR / "reviews"
LEARNING_PATH = VAR_DIR / "learning" / "exercise_bandit.json"  # anonymous counts only


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Defaults match the PRD's proposed values.

    Every numeric default here is a "proposed target" per the PRD's
    Document Control conventions -- not a validated figure.
    """

    # Second risk check next to the rules: "local" (small on-device model), "llm"
    # (4B model in Ollama, falling back to "local") or "none" (rules only). MindBridge uses no external AI service.
    risk_classifier: str = field(
        default_factory=lambda: os.environ.get("MINDBRIDGE_RISK_CLASSIFIER", "llm")
    )
    # Everyday replies: "llm" (4B model in Ollama; also reads habits and answers
    # from the fact cards), "local" (older 1.5B model) or "none" (scripted wording only).
    chat_model: str = field(
        default_factory=lambda: os.environ.get("MINDBRIDGE_CHAT_MODEL", "llm")
    )

    # Demo: the 4B model talks freely on any topic instead of the pre-written companion wording. Crisis replies,
    # careful topics and the method, medicine and diagnosis checks stay on.
    demo: bool = field(default_factory=lambda: os.environ.get("MINDBRIDGE_DEMO") == "1")

    # Section 6.6 / FR-6.14: proposed timeouts. 9 s: a Tanglish message is checked twice, 4 s each at most,
    # and then the older model may still have to answer.
    risk_classifier_timeout_s: float = field(
        default_factory=lambda: _env_float(
            "MINDBRIDGE_RISK_CLASSIFIER_TIMEOUT_S", 9.0
        )
    )
    # Saved session state older than this is deleted at startup. Proposed value;
    # retention is an open decision (PRD Section 16).
    session_retention_days: int = field(
        default_factory=lambda: int(_env_float("MINDBRIDGE_SESSION_RETENTION_DAYS", 30))
    )
    # Section 3 / FR-6.4: startup logs a warning when a help number was last checked longer ago.
    resource_max_age_days: int = 90

    # Default region/language until Section 16's launch-scope decision is
    # formally signed off. English only for the prototype, per the
    # product decision to defer other languages.
    default_region: str = "IN"
    default_language: str = "en"
    supported_languages: tuple[str, ...] = ("en",)


settings = Settings()
