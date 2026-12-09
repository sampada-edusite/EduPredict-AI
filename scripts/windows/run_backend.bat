@echo off
REM FastAPI backend on http://127.0.0.1:8000  (API docs: http://127.0.0.1:8000/docs)
cd /d "%~dp0..\.."
set "PATH=%CD%\.venv\Scripts;%PATH%"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir backend --reload-dir ml
