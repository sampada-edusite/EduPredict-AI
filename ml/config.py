"""Project paths and parameter loading (params.yaml is the single source of truth for DVC)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("EDUPREDICT_ROOT", Path(__file__).resolve().parents[1]))

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
UPLOAD_DIR = DATA_DIR / "uploads"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
LOGS_DIR = ROOT / "logs" / "pipeline"
FEATURE_REPO_DIR = ROOT / "feature_repo"
PARAMS_FILE = ROOT / "params.yaml"

INGESTED_FILE = INTERIM_DIR / "ingested.csv"
VALIDATION_REPORT = REPORTS_DIR / "validation_report.json"
PREPROCESS_REPORT = REPORTS_DIR / "preprocess_report.json"
CLEAN_FILE = INTERIM_DIR / "clean.csv"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"
FEATURE_PARQUET = FEATURES_DIR / "student_features.parquet"
FEATURE_REPORT = REPORTS_DIR / "feature_report.json"
MODEL_FILE = MODELS_DIR / "model.joblib"
CANDIDATES_DIR = MODELS_DIR / "candidates"
METADATA_FILE = MODELS_DIR / "metadata.json"
TRAINING_REPORT = REPORTS_DIR / "training_report.json"
METRICS_FILE = REPORTS_DIR / "metrics.json"
EVALUATION_REPORT = REPORTS_DIR / "evaluation_report.json"
REGISTRY_FILE = MODELS_DIR / "registry.json"
PIPELINE_STATUS_FILE = REPORTS_DIR / "pipeline_status.json"


@lru_cache(maxsize=1)
def _load_params(mtime: float) -> dict:
    with open(PARAMS_FILE, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_params() -> dict:
    """Load params.yaml (re-read automatically when the file changes)."""
    return _load_params(PARAMS_FILE.stat().st_mtime)


def mlflow_tracking_uri() -> str:
    uri = os.environ.get("MLFLOW_TRACKING_URI") or load_params()["mlflow"]["tracking_uri"]
    # Relative sqlite URIs are resolved against the project root so every
    # entry point (DVC, backend, CLI) shares the same tracking database.
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////") and ":" not in uri[len("sqlite:///"):]:
        uri = "sqlite:///" + (ROOT / uri[len("sqlite:///"):]).as_posix()
    return uri


def ensure_dirs() -> None:
    for d in (INTERIM_DIR, PROCESSED_DIR, FEATURES_DIR, MODELS_DIR, CANDIDATES_DIR, REPORTS_DIR, LOGS_DIR, UPLOAD_DIR):
        d.mkdir(parents=True, exist_ok=True)
