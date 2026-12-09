"""Records real execution status of each pipeline stage.

Every stage runs inside ``track_stage`` which writes ``reports/pipeline_status.json``
(status, start/end time, duration, log file).  The API serves this file to the
MLOps Pipeline dashboard, so the UI only ever shows executions that actually happened.
"""
from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from ml import config

STAGES: list[dict] = [
    {"key": "ingest", "name": "Data Ingestion"},
    {"key": "validate", "name": "Data Validation"},
    {"key": "preprocess", "name": "Preprocessing"},
    {"key": "featurize", "name": "Feature Engineering"},
    {"key": "train", "name": "Model Training"},
    {"key": "evaluate", "name": "Model Evaluation"},
    {"key": "register", "name": "Model Registration"},
    {"key": "deploy", "name": "Deployment"},
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_status() -> dict:
    path = config.PIPELINE_STATUS_FILE
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def write_stage(stage: str, **fields) -> None:
    config.ensure_dirs()
    status = read_status()
    entry = status.get(stage, {})
    entry.update(fields)
    status[stage] = entry
    tmp = config.PIPELINE_STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2), encoding="utf-8", newline="\n")
    tmp.replace(config.PIPELINE_STATUS_FILE)


def log_path(stage: str) -> Path:
    return config.LOGS_DIR / f"{stage}.log"


def get_logger(stage: str) -> logging.Logger:
    config.ensure_dirs()
    logger = logging.getLogger(f"edupredict.{stage}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path(stage), mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


@contextmanager
def track_stage(stage: str):
    """Context manager: logs + records running/success/failed with timings."""
    logger = get_logger(stage)
    start = time.perf_counter()
    write_stage(stage, status="running", started_at=_now(), finished_at=None, duration_seconds=None,
                error=None, log_file=str(log_path(stage).relative_to(config.ROOT)))
    logger.info("Stage '%s' started", stage)
    try:
        yield logger
    except BaseException as exc:  # noqa: BLE001 - we re-raise after recording
        duration = round(time.perf_counter() - start, 3)
        logger.error("Stage '%s' FAILED after %.2fs: %s\n%s", stage, duration, exc, traceback.format_exc())
        write_stage(stage, status="failed", finished_at=_now(), duration_seconds=duration, error=str(exc)[:500])
        raise
    else:
        duration = round(time.perf_counter() - start, 3)
        logger.info("Stage '%s' finished successfully in %.2fs", stage, duration)
        write_stage(stage, status="success", finished_at=_now(), duration_seconds=duration)
    finally:
        for h in list(logger.handlers):
            h.flush()
