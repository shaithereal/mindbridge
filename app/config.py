"""Central configuration for the MindBridge prototype.

Stdlib only (plus python-dotenv, which this sandbox has). No pydantic,
no FastAPI here -- those are introduced in later phases and documented
as needing `pip install -r requirements.txt` on a machine with network
access.

PRD references: Section 11.8 (open technology decisions), Section 9.6
(scripted-only switch / offline mode), FR-9.6.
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
SCRIPTED_CONTENT_PATH = DATA_DIR / "scripted_content.json"

# Phase 4 runtime data (git-ignored). Holds no message text.
VAR_DIR = Path(os.environ.get("MINDBRIDGE_VAR_DIR", BASE_DIR / "var"))
SESSIONS_DIR = VAR_DIR / "sessions"
AUDIT_LOG_PATH = VAR_DIR / "audit.jsonl"
FEEDBACK_LOG_PATH = VAR_DIR / "feedback.jsonl"
REVIEW_DIR = VAR_DIR / "reviews"


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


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

    # FR-9.6: a scripted-only switch that disables model calls without a
    # code change. When True, the conversation engine (Phase 3) must never
    # call the LLM gateway, regardless of any other setting.
    scripted_only: bool = field(
        default_factory=lambda: _env_bool("MINDBRIDGE_SCRIPTED_ONLY", False)
    )

    # Section 8.2: model and provider decision (TBD in the PRD). Recorded
    # here so every component reads the same value instead of each
    # hardcoding a model string.
    anthropic_api_key: str | None = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY")
    )
    llm_model: str = field(
        default_factory=lambda: os.environ.get(
            "MINDBRIDGE_LLM_MODEL", "claude-haiku-5-5"
        )
    )

    # Second risk check next to the rules: "local" (free, on-device model),
    # "claude" (API, needs credit) or "none" (rules only).
    risk_classifier: str = field(
        default_factory=lambda: os.environ.get("MINDBRIDGE_RISK_CLASSIFIER", "local")
    )

    # Section 6.6 / FR-6.14: proposed timeouts.
    risk_classifier_timeout_s: float = field(
        default_factory=lambda: _env_float(
            "MINDBRIDGE_RISK_CLASSIFIER_TIMEOUT_S", 1.5
        )
    )
    llm_timeout_s: float = field(
        default_factory=lambda: _env_float("MINDBRIDGE_LLM_TIMEOUT_S", 8.0)
    )
    overall_chat_timeout_s: float = field(
        default_factory=lambda: _env_float(
            "MINDBRIDGE_CHAT_TIMEOUT_S", 10.0
        )
    )

    # Section 3 / FR-6.4: resource freshness gate (release-blocking).
    resource_max_age_days: int = 90

    # Default region/language until Section 16's launch-scope decision is
    # formally signed off. English only for the prototype, per the
    # product decision to defer other languages.
    default_region: str = "IN"
    default_language: str = "en"
    supported_languages: tuple[str, ...] = ("en",)

    def require_anthropic_key(self) -> str:
        """Raise clearly if a real LLM call is attempted without a key.

        Phase 3 must call this (or check scripted_only) before ever
        reaching the LLM gateway -- never let a missing key surface as a
        generic network error to the user.
        """
        if self.scripted_only:
            raise RuntimeError(
                "scripted_only is True; no component should be asking "
                "for the Anthropic key while scripted-only mode is on."
            )
        if not self.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Per FR-6.6, this must "
                "trigger scripted-mode fallback in the orchestrator, "
                "not an unhandled exception reaching the user."
            )
        return self.anthropic_api_key


settings = Settings()
