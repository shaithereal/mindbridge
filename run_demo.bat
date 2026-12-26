@echo off
rem Demo mode: the AI talks freely on any topic. Crisis help and the safety checks stay on. Needs Ollama.
set MINDBRIDGE_DEMO=1
set MINDBRIDGE_CHAT_MODEL=llm
set MINDBRIDGE_RISK_CLASSIFIER=llm
call "%~dp0run_mindbridge.bat"
