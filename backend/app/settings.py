"""Backend configuration from environment variables (see backend/.env.example)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")

from ml.config import ROOT  # noqa: E402  (after .env so EDUPREDICT_ROOT may be overridden)


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


DATABASE_PATH: Path = _resolve(os.getenv("EDUPREDICT_DB_PATH", "backend/edupredict.db"))
CORS_ORIGINS: list[str] = [o.strip() for o in os.getenv(
    "EDUPREDICT_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
# registry -> load models:/<name>@champion from MLflow (falls back to local file); local -> models/model.joblib
MODEL_SOURCE: str = os.getenv("EDUPREDICT_MODEL_SOURCE", "registry")
MLFLOW_UI_URL: str = os.getenv("MLFLOW_UI_URL", "http://127.0.0.1:5000")
MAX_UPLOAD_MB: float = float(os.getenv("EDUPREDICT_MAX_UPLOAD_MB", "5"))
ENABLE_FEAST_ONLINE: bool = os.getenv("EDUPREDICT_ENABLE_FEAST_ONLINE", "true").lower() == "true"
ALLOW_PIPELINE_RUN: bool = os.getenv("EDUPREDICT_ALLOW_PIPELINE_RUN", "true").lower() == "true"
