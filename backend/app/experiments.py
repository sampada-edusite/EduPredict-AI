"""Reads experiment runs and registered model versions from the MLflow tracking server/database."""
from __future__ import annotations

from datetime import datetime, timezone

from backend.app import settings
from ml import config


def _ts(ms) -> str | None:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat(timespec="seconds") if ms else None


SNAPSHOT_FILE = config.ROOT / "deploy" / "model_bundle" / "experiments_snapshot.json"


def _snapshot() -> dict | None:
    """Production servers have no MLflow: they show the snapshot exported with the model bundle."""
    import json
    try:
        data = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    data["snapshot"] = True
    data["message"] = ("Read-only snapshot of the MLflow runs, exported with the deployed model "
                       "(MLflow itself runs only on the training machine).")
    return data


def compute(max_runs: int = 200) -> dict:
    try:
        import mlflow  # noqa: F401
    except ImportError:
        snap = _snapshot()
        if snap:
            return snap
    params = config.load_params()
    out = {"tracking_uri": config.mlflow_tracking_uri(), "ui_url": settings.MLFLOW_UI_URL,
           "experiment_name": params["mlflow"]["experiment_name"],
           "registered_model_name": params["mlflow"]["registered_model_name"],
           "available": False, "runs": [], "training_sessions": [], "model_versions": []}
    try:
        import mlflow
        from mlflow import MlflowClient
        mlflow.set_tracking_uri(out["tracking_uri"])
        client = MlflowClient()
        exp = client.get_experiment_by_name(out["experiment_name"])
        if exp is None:
            out["message"] = "No experiment yet - run the pipeline to create one."
            return out
        out.update(available=True, experiment_id=exp.experiment_id)
        runs = client.search_runs([exp.experiment_id], max_results=max_runs, order_by=["attributes.start_time DESC"])
        for r in runs:
            tags = r.data.tags
            out["runs"].append({
                "run_id": r.info.run_id, "run_name": r.info.run_name, "status": r.info.status,
                "start_time": _ts(r.info.start_time), "end_time": _ts(r.info.end_time),
                "parent_run_id": tags.get("mlflow.parentRunId"),
                "model_family": tags.get("model_family"), "best_model": tags.get("best_model"),
                "is_parent": "mlflow.parentRunId" not in tags,
                "params": dict(r.data.params), "metrics": dict(r.data.metrics),
            })
        parents = [r for r in out["runs"] if r["is_parent"]]
        for p in parents:
            p["children"] = [c for c in out["runs"] if c["parent_run_id"] == p["run_id"]]
        out["training_sessions"] = parents
        try:
            versions = client.search_model_versions(f"name='{out['registered_model_name']}'")
            reg = client.get_registered_model(out["registered_model_name"])
            aliases = {v: a for a, v in (reg.aliases or {}).items()}
            out["model_versions"] = sorted([{
                "version": int(v.version), "run_id": v.run_id, "status": v.status,
                "created_at": _ts(v.creation_timestamp), "description": v.description,
                "alias": aliases.get(v.version), "tags": dict(v.tags or {}),
            } for v in versions], key=lambda d: d["version"], reverse=True)
        except Exception:  # noqa: BLE001 - registry may not exist yet
            out["model_versions"] = []
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
    return out
