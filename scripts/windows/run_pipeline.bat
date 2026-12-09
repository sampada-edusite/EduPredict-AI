@echo off
REM Runs the DVC pipeline: ingest -> validate -> preprocess -> featurize (Feast) -> train (MLflow) -> evaluate -> register
cd /d "%~dp0..\.."
set "PATH=%CD%\.venv\Scripts;%PATH%"
python -m dvc repro %*
