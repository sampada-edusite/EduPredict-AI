@echo off
REM EduPredict AI - first-time setup on Windows (run from the project root: scripts\windows\setup.bat)
cd /d "%~dp0..\.."
echo [1/6] Creating Python virtual environment (.venv)...
if not exist .venv ( python -m venv .venv || goto :error )
echo [2/6] Installing Python packages...
.venv\Scripts\python.exe -m pip install --upgrade pip || goto :error
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto :error
echo [3/6] Installing frontend packages...
pushd frontend
call npm install || goto :error
popd
echo [4/6] Creating local configuration files...
if not exist backend\.env copy backend\.env.example backend\.env >nul
if not exist frontend\.env copy frontend\.env.example frontend\.env >nul
echo [5/6] Getting the datasets...
.venv\Scripts\python.exe -m dvc pull 2>nul || (
  echo     DVC remote not available on this machine - downloading UCI dataset and generating synthetic data
  .venv\Scripts\python.exe scripts\download_uci_dataset.py || goto :error
  .venv\Scripts\python.exe scripts\generate_synthetic_data.py || goto :error
)
echo [6/6] Running the MLOps pipeline (dvc repro)...
call scripts\windows\run_pipeline.bat || goto :error
echo.
echo Setup complete. Start the app with run_backend.bat and run_frontend.bat
exit /b 0
:error
echo Setup failed - see the messages above.
exit /b 1
