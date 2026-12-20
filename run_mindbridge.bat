@echo off
rem Starts MindBridge locally and opens it in the browser. First run sets up the virtual environment.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Setting up the virtual environment, this takes a few minutes...
    python -m venv .venv || goto :fail
    ".venv\Scripts\pip" install -r requirements.txt || goto :fail
)

rem Open the browser after the server has had a few seconds to start.
start "" cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8765"

".venv\Scripts\python" -m uvicorn app.api.main:create_app --factory --port 8765
goto :eof

:fail
echo Setup failed. Make sure Python 3.12 is installed and on PATH.
pause
