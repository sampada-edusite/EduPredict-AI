@echo off
REM Backend + ML tests (pytest) and frontend tests (vitest)
cd /d "%~dp0..\.."
.venv\Scripts\python.exe -m pytest || exit /b 1
pushd frontend
call npm test || (popd & exit /b 1)
popd
