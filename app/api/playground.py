"""Model playground API (/playground.html): talk to the local chat model directly.

For finding faults in the prototype. Each reply comes straight from the model
(no scripted companion), with what the live app would do with it:
  - the reply checks (chat_model.screen_reply) it fails, if any
  - the risk state the safety rules give the last message
  - "shown" / "scripted fallback" / "crisis reply" in the real app
Needs the X-Review-Key header. Nothing is saved or logged.
"""

from __future__ import annotations

import time
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.api.review import key_dependency
from app.config import BASE_DIR
from app.core.risk import RiskState
from app.services.chat_model import ADAPTER_DIR, BASE_MODEL, screen_reply
from app.config import OLLAMA_MODEL
from app.services.ollama_chat import OllamaChat
from app.services.conversation import ConversationEngine


class PlayTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class PlayIn(BaseModel):
    messages: list[PlayTurn] = Field(min_length=1, max_length=40)


def add_playground_routes(app: FastAPI, engine: ConversationEngine, key: str) -> None:
    require = Depends(key_dependency(key))

    @app.get("/playground/status", dependencies=[require])
    def status():
        if isinstance(engine.chat, OllamaChat):
            return {"available": True, "base_model": OLLAMA_MODEL, "adapter": "none"}
        return {"available": engine.chat is not None, "base_model": BASE_MODEL,
                "adapter": str(ADAPTER_DIR.relative_to(BASE_DIR)) if ADAPTER_DIR.is_relative_to(BASE_DIR)
                else ADAPTER_DIR.name}

    @app.post("/playground/reply", dependencies=[require])
    def reply(body: PlayIn):
        if engine.chat is None:
            raise HTTPException(503, "The chat model isn't loaded. Start Ollama and MindBridge with "
                                     "MINDBRIDGE_CHAT_MODEL=llm.")
        if body.messages[-1].role != "user":
            raise HTTPException(422, "The last message must be yours.")
        started = time.perf_counter()
        text = engine.chat.reply([m.model_dump() for m in body.messages])
        seconds = round(time.perf_counter() - started, 1)
        faults = screen_reply(text, body.messages[-1].content)
        rules = engine.safety.rules.evaluate(body.messages[-1].content).state
        if rules >= RiskState.RS_2:
            app_would = "crisis reply"  # the model never speaks at RS-2+
        elif faults:
            app_would = "scripted fallback"
        else:
            app_would = "shown"
        return {"reply": text, "faults": faults, "seconds": seconds,
                "rules_state": f"RS-{int(rules)}", "app_would": app_would}
