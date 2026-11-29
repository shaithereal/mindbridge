"""Phase 4: build the whole engine from settings, in one place.

The API layer (Phase 5) and any manual check script call build_engine() and
nothing else, so every component reads the same settings.
"""

from __future__ import annotations

from pathlib import Path

from app.config import (
    AUDIT_LOG_PATH,
    EXERCISES_PATH,
    RESOURCES_PATH,
    RISK_RULES_PATH,
    SCRIPTED_CONTENT_PATH,
    SESSIONS_DIR,
    Settings,
)
from app.core.risk import (
    Classifier,
    PlaceholderClassifier,
    RiskState,
    RulesLayer,
    SafetyEngine,
)
from app.schemas.exercise import load_exercises
from app.schemas.resource import load_resources
from app.services.audit import AuditLog
from app.services.conversation import ConversationEngine, load_scripted
from app.services.crisis import crisis_links
from app.services.llm import AnthropicGateway, LLMGateway, build_gateway
from app.services.local_classifier import MODEL_PATH as LOCAL_MODEL_PATH
from app.services.local_classifier import LocalRiskClassifier
from app.services.risk_classifier import ModelRiskClassifier
from app.services.session_store import SessionStore


class StartupError(RuntimeError):
    """Content failed validation. The app must not start (release-blocking)."""


def classifier_max_state(classifier: Classifier) -> RiskState:
    """The local model alone may raise to RS-2 (helpline + safety question), not RS-3.

    Its false alarms would otherwise often land on the emergency screen. RS-3
    still comes from the rules or a "yes" to the safety question.
    Pending clinical review: return RS_3 here to remove the cap.
    """
    return RiskState.RS_2 if isinstance(classifier, LocalRiskClassifier) else RiskState.RS_3


def default_classifier(settings: Settings) -> Classifier:
    """Pick the second risk check from settings.risk_classifier.

    "claude" falls back to the local model when no model call is allowed.
    """
    if settings.risk_classifier not in ("local", "claude", "none"):
        raise StartupError(f"unknown risk classifier {settings.risk_classifier!r}")
    if (
        settings.risk_classifier == "claude"
        and not settings.scripted_only
        and settings.anthropic_api_key
    ):
        try:
            return ModelRiskClassifier(AnthropicGateway(
                settings.anthropic_api_key,
                settings.llm_model,
                timeout_s=settings.risk_classifier_timeout_s,  # stops the call, not just the wait
                max_tokens=30,
            ))
        except Exception:
            pass
    if settings.risk_classifier != "none" and LOCAL_MODEL_PATH.exists():
        return LocalRiskClassifier.load(LOCAL_MODEL_PATH)
    return PlaceholderClassifier()


def build_engine(
    settings: Settings,
    *,
    gateway: LLMGateway | None = None,
    classifier: Classifier | None = None,
    sessions_dir: Path = SESSIONS_DIR,
    audit_path: Path = AUDIT_LOG_PATH,
) -> ConversationEngine:
    if settings.default_language not in settings.supported_languages:
        raise StartupError(f"language {settings.default_language!r} is not supported")

    resources, problems = load_resources(RESOURCES_PATH, settings.resource_max_age_days)
    if problems:
        raise StartupError("resource directory failed validation: " + "; ".join(problems))
    if not crisis_links(
        resources, RiskState.RS_3, settings.default_region, settings.resource_max_age_days
    ):
        raise StartupError(f"no crisis numbers for region {settings.default_region!r}")

    exercises, problems = load_exercises(EXERCISES_PATH)
    if problems:
        raise StartupError("exercises failed validation: " + "; ".join(problems))

    classifier = classifier or default_classifier(settings)
    safety = SafetyEngine(
        RulesLayer.from_file(RISK_RULES_PATH),
        classifier,
        timeout_s=settings.risk_classifier_timeout_s,
        classifier_max_state=classifier_max_state(classifier),
    )
    return ConversationEngine(
        safety,
        gateway if gateway is not None else build_gateway(settings),
        exercises,
        load_scripted(SCRIPTED_CONTENT_PATH),
        resources=resources,
        region=settings.default_region,
        resource_max_age_days=settings.resource_max_age_days,
        store=SessionStore(sessions_dir),
        audit=AuditLog(audit_path),
    )
