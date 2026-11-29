"""Phase 3: LLM gateway (PRD Sections 6.6, 8.1, 11.3).

Everything that talks to the model goes through this module. The rest of the
app depends only on the LLMGateway interface.

- build_gateway() returns None when scripted-only mode is on, when there is no
  API key, or when the SDK cannot be created. The engine then uses scripted
  replies (FR-6.6, FR-9.6). Nothing reaches the user as a raw error.
- The anthropic SDK is imported inside AnthropicGateway, so this module loads
  and its tests run without the package installed.
"""

from __future__ import annotations

from typing import Protocol


class LLMError(Exception):
    """The model call failed, timed out, or returned nothing usable."""


class LLMGateway(Protocol):
    def generate(self, system: str, messages: list[dict]) -> str: ...


class AnthropicGateway:
    def __init__(self, api_key: str, model: str, timeout_s: float, max_tokens: int = 300):
        from anthropic import Anthropic  # lazy: not installed in every environment

        self._client = Anthropic(api_key=api_key, timeout=timeout_s, max_retries=0)
        self._model = model
        self._max_tokens = max_tokens

    def generate(self, system: str, messages: list[dict]) -> str:
        try:
            resp = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system,
                messages=messages,
            )
        except Exception as exc:
            raise LLMError(type(exc).__name__) from exc
        text = "".join(
            getattr(block, "text", "")
            for block in resp.content
            if getattr(block, "type", "") == "text"
        ).strip()
        if not text:
            raise LLMError("empty response")
        return text


def build_gateway(settings) -> LLMGateway | None:
    if settings.scripted_only:
        return None
    if not settings.anthropic_api_key:
        return None
    try:
        return AnthropicGateway(
            settings.anthropic_api_key, settings.llm_model, settings.llm_timeout_s
        )
    except Exception:
        return None
