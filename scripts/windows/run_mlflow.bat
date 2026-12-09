@echo off
REM MLflow tracking UI on http://127.0.0.1:5000
cd /d "%~dp0..\.."
.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
