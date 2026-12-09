"""Stage 7 - Model registration: log the calibrated pipeline to MLflow, register it as a model
version and point the 'champion' alias at it.

Idempotent: every version is tagged with the MD5 of models/model.joblib. If the same model is
already registered (e.g. `dvc repro --force`), that version is re-used instead of duplicated.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import joblib
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from ml import config, mlflow_utils
from ml.data_access import load_split
from ml.pipeline_status import track_stage


def _md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _run_exists(client: MlflowClient, run_id: str | None) -> bool:
    if not run_id:
        return False
    try:
        client.get_run(run_id)
        return True
    except MlflowException:
        return False


def main() -> None:
    with track_stage("register") as log:
        params = config.load_params()
        meta = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
        metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
        name = params["mlflow"]["registered_model_name"]
        model_md5 = _md5(config.MODEL_FILE)
        mlflow_utils.setup()
        client = MlflowClient()

        existing = []
        try:
            existing = [v for v in client.search_model_versions(f"name='{name}'")
                        if (v.tags or {}).get("model_md5") == model_md5]
        except MlflowException:
            pass

        if existing:
            version = max(existing, key=lambda v: int(v.version))
            log.info("Model (md5 %s) already registered as version %s - re-using it", model_md5[:10], version.version)
        else:
            model = joblib.load(config.MODEL_FILE)
            example, _ = load_split("test")
            example = example[meta["features_used"]].head(3)
            run_id = meta["mlflow"]["parent_run_id"]
            # the training run is normally in this MLflow store; if the store was reset (fresh clone
            # with a cached training stage) a dedicated registration run is created instead
            run_ctx = (mlflow.start_run(run_id=run_id) if _run_exists(client, run_id)
                       else mlflow.start_run(run_name=f"registration-{datetime.now():%Y%m%d-%H%M%S}"))
            with run_ctx:
                if not _run_exists(client, run_id):
                    mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
                mlflow_utils.log_sklearn_model(model, "edupredict_model", registered_model_name=name,
                                               input_example=example)
            version = max(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
            client.set_model_version_tag(name, version.version, "model_md5", model_md5)
            log.info("Registered %s version %s", name, version.version)

        client.set_registered_model_alias(name, "champion", version.version)
        client.set_model_version_tag(name, version.version, "model_family", meta["model_name"])
        client.set_model_version_tag(name, version.version, "data_source", meta["data_source_key"])
        for k, v in metrics.items():
            client.set_model_version_tag(name, version.version, f"test_{k}", f"{v:.4f}")
        client.update_model_version(name, version.version,
                                    description=f"{meta['model_name']} (calibrated) trained on {meta['data_source']}")
        registry = {"registered_model_name": name, "version": int(version.version), "alias": "champion",
                    "run_id": version.run_id, "model_uri": f"models:/{name}@champion", "model_md5": model_md5,
                    "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "model_name": meta["model_name"]}
        config.REGISTRY_FILE.write_text(json.dumps(registry, indent=2), encoding="utf-8", newline="\n")
        log.info("Alias 'champion' -> %s version %s", name, version.version)


if __name__ == "__main__":
    main()
