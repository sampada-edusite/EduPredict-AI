"""Stage 7 - Model registration: log the calibrated pipeline to MLflow, register a new
model version and point the 'champion' alias at it."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import mlflow
from mlflow import MlflowClient

from ml import config, mlflow_utils
from ml.data_access import load_split
from ml.pipeline_status import track_stage


def main() -> None:
    with track_stage("register") as log:
        params = config.load_params()
        meta = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
        name = params["mlflow"]["registered_model_name"]
        model = joblib.load(config.MODEL_FILE)
        mlflow_utils.setup()
        client = MlflowClient()

        example, _ = load_split("test")
        example = example[meta["features_used"]].head(3)

        with mlflow.start_run(run_id=meta["mlflow"]["parent_run_id"]):
            mlflow_utils.log_sklearn_model(model, "edupredict_model", registered_model_name=name,
                                           input_example=example)
        version = max(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
        client.set_registered_model_alias(name, "champion", version.version)
        client.set_model_version_tag(name, version.version, "model_family", meta["model_name"])
        client.set_model_version_tag(name, version.version, "data_source", meta["data_source_key"])
        metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
        for k, v in metrics.items():
            client.set_model_version_tag(name, version.version, f"test_{k}", f"{v:.4f}")
        client.update_model_version(name, version.version,
                                    description=f"{meta['model_name']} (calibrated) trained on "
                                                f"{meta['data_source']}")
        registry = {"registered_model_name": name, "version": int(version.version), "alias": "champion",
                    "run_id": version.run_id, "model_uri": f"models:/{name}@champion",
                    "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "model_name": meta["model_name"]}
        config.REGISTRY_FILE.write_text(json.dumps(registry, indent=2), encoding="utf-8")
        log.info("Registered %s version %s (alias 'champion')", name, version.version)


if __name__ == "__main__":
    main()
