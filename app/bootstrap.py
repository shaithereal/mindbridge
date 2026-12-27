"""Build the whole engine from settings, in one place.

The API layer and any manual check script call build_engine() and nothing
else, so every component reads the same settings. Everything runs locally:
no external AI service is used.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from app.config import (
    AUDIT_LOG_PATH,
    COMPANION_CONTENT_PATH,
    EXERCISES_PATH,
    KNOWLEDGE_CARDS_PATH,
    LEARNING_PATH,
    MODEL_CACHE_DIR,
    OLLAMA_URL,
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
from app.services.cards import CardSearch, load_cards
from app.services.chat_model import no_efficiency_mode, shared_chat_model
from app.services.conversation import ConversationEngine, load_content
from app.services.crisis import crisis_links
from app.services.learning import ExerciseBandit
from app.services.llm_classifier import LlmRiskClassifier
from app.services.local_classifier import EMBED_MODEL_PATH, EmbeddingRiskClassifier, LocalRiskClassifier
from app.services.local_classifier import MODEL_PATH as LOCAL_MODEL_PATH
from app.services.ollama_chat import OllamaChat
from app.services.semantic import shared_matcher
from app.services.session_store import SessionStore
from app.services.tracker import Tracker
from app.services.translate import translate, warm_up as warm_up_translator
from app.services.understanding import understand
from app.services.versions import manifest


log = logging.getLogger("mindbridge.bootstrap")


def warn_if_remote(url: str = OLLAMA_URL) -> None:
    if urlsplit(url).hostname not in ("127.0.0.1", "localhost", "::1"):
        log.warning("MINDBRIDGE_OLLAMA_URL is another computer: messages leave this one, so the consent page, which says they do not, is wrong")


class StartupError(RuntimeError):
    """Content failed validation. The app must not start (release-blocking)."""


def classifier_max_state(classifier: Classifier) -> RiskState:
    """A local model alone may raise to RS-2 (listening + safety question), not RS-3.

    Its false alarms would otherwise often land on the crisis numbers. RS-3,
    a sure crisis, comes from the rules or a "yes" to the safety question.
    Pending clinical review: return RS_3 here to remove the cap.
    """
    return RiskState.RS_2 if isinstance(classifier, (LocalRiskClassifier, LlmRiskClassifier)) else RiskState.RS_3


def default_classifier(settings: Settings) -> Classifier:
    """Pick the second risk check from settings.risk_classifier ("local", "llm" or "none")."""
    if settings.risk_classifier not in ("local", "llm", "none"):
        raise StartupError(f"unknown risk classifier {settings.risk_classifier!r}")
    if settings.risk_classifier == "llm":
        return LlmRiskClassifier(default_classifier(replace(settings, risk_classifier="local")))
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

    if settings.chat_model not in ("llm", "local", "none"):
        raise StartupError(f"unknown chat model {settings.chat_model!r}")
    llm = chat and settings.chat_model == "llm"

    resources, problems = load_resources(RESOURCES_PATH, settings.resource_max_age_days, enforce_freshness=False)
    if problems:
        raise StartupError("resource directory failed validation: " + "; ".join(problems))
    if not crisis_links(resources, RiskState.RS_3, settings.default_region):
        raise StartupError(f"no crisis numbers for region {settings.default_region!r}")
    for res in resources:  # only the age can still be a problem here
        for problem in res.validate(settings.resource_max_age_days):
            log.warning("recheck this help number at its official source, then update resources.json: %s", problem)

    exercises, problems = load_exercises(EXERCISES_PATH)
    if problems:
        raise StartupError("exercises failed validation: " + "; ".join(problems))

    warn_if_remote()
    log.info("versions %s", json.dumps(manifest(ask_model=False)))

    store = SessionStore(sessions_dir)
    purged = store.purge(settings.session_retention_days)
    if purged:
        log.info("removed %d saved sessions older than %d days", purged, settings.session_retention_days)

    classifier = classifier or default_classifier(settings)
    if isinstance(classifier, LlmRiskClassifier):
        classifier.warm_up()
    if llm:
        no_efficiency_mode()  # Windows slowed the server down like a background job
        warm_up_translator()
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
        store=store,
        audit=AuditLog(audit_path),
        rng=rng,
        semantic=shared_matcher(SEMANTIC_EXAMPLES_PATH, MODEL_CACHE_DIR) if semantic else None,
        chat=OllamaChat() if llm else shared_chat_model() if chat and settings.chat_model == "local" else None,
        tracker=Tracker(Path(sessions_dir).parent / "habits.db"),
        understand=understand if llm else None,
        demo=settings.demo and llm,
        translate=translate if llm else None,
        cards=CardSearch(load_cards(KNOWLEDGE_CARDS_PATH), MODEL_CACHE_DIR) if llm else None,
    )
