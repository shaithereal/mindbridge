"""Tests never talk to Ollama unless one asks to: results must not depend on a running model."""

import os

os.environ["MINDBRIDGE_RISK_CLASSIFIER"] = "local"
os.environ["MINDBRIDGE_CHAT_MODEL"] = "none"
