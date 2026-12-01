"""Build the whole engine from settings, in one place.

The API layer and any manual check script call build_engine() and nothing
else, so every component reads the same settings. Everything runs locally:
no external AI service is used.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

from app.config import (
    AUDIT_LOG_PATH,
    COMPANION_CONTENT_PATH,
    EXERCISES_PATH,
    LEARNING_PATH,
    MODEL_CACHE_DIR,
    RESOURCES_PATH,
    RISK_RULES_PATH,
    SEMANTIC_EXAMPLES_PATH,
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
from app.services.chat_model import shared_chat_model
from app.services.conversation import ConversationEngine, load_content
from app.services.crisis import crisis_links
from app.services.learning import ExerciseBandit
from app.services.local_classifier import EMBED_MODEL_PATH, EmbeddingRiskClassifier, LocalRiskClassifier
from app.services.local_classifier import MODEL_PATH as LOCAL_MODEL_PATH
from app.services.semantic import shared_matcher
from app.services.session_store import SessionStore


log = logging.getLogger("mindbridge.bootstrap")


class StartupError(RuntimeError):
    """Content failed validation. The app must not start (release-blocking)."""


def classifier_max_state(classifier: Classifier) -> RiskState:
    """The local model alone may raise to RS-2 (listening + safety question), not RS-3.

    Its false alarms would otherwise often land on the crisis numbers. RS-3,
    a sure crisis, comes from the rules or a "yes" to the safety question.
    Pending clinical review: return RS_3 here to remove the cap.
    """
    return RiskState.RS_2 if isinstance(classifier, LocalRiskClassifier) else RiskState.RS_3


def default_classifier(settings: Settings) -> Classifier:
    """Pick the second risk check from settings.risk_classifier ("local" or "none")."""
    if settings.risk_classifier not in ("local", "none"):
        raise StartupError(f"unknown risk classifier {settings.risk_classifier!r}")
    if settings.risk_classifier != "local":
        return PlaceholderClassifier()
    if EMBED_MODEL_PATH.exists():
        try:
            return EmbeddingRiskClassifier.load(EMBED_MODEL_PATH)
        except Exception as exc:  # fastembed or the embedding model missing
            log.warning("embedding risk model unavailable (%s); using the word-count model", type(exc).__name__)
    if LOCAL_MODEL_PATH.exists():
        return LocalRiskClassifier.load(LOCAL_MODEL_PATH)
    return PlaceholderClassifier()


def build_engine(
    settings: Settings,
    *,
    classifier: Classifier | None = None,
    sessions_dir: Path = SESSIONS_DIR,
    audit_path: Path = AUDIT_LOG_PATH,
    learning_path: Path | None = LEARNING_PATH,
    rng: random.Random | None = None,
    semantic: bool = True,
    chat: bool = False,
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

    store = SessionStore(sessions_dir)
    purged = store.purge(settings.session_retention_days)
    if purged:
        log.info("removed %d saved sessions older than %d days", purged, settings.session_retention_days)

    classifier = classifier or default_classifier(settings)
    safety = SafetyEngine(
        RulesLayer.from_file(RISK_RULES_PATH),
        classifier,
        timeout_s=settings.risk_classifier_timeout_s,
        classifier_max_state=classifier_max_state(classifier),
    )
    return ConversationEngine(
        safety,
        exercises,
        load_content(COMPANION_CONTENT_PATH),
        bandit=ExerciseBandit(exercises, learning_path),
        resources=resources,
        region=settings.default_region,
        resource_max_age_days=settings.resource_max_age_days,
        store=store,
        audit=AuditLog(audit_path),
        rng=rng,
        semantic=shared_matcher(SEMANTIC_EXAMPLES_PATH, MODEL_CACHE_DIR) if semantic else None,
        chat=shared_chat_model() if chat else None,
    )
