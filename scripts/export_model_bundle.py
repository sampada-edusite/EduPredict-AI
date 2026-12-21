"""Export the current champion model into deploy/model_bundle/ for production (Docker) deployment.

    python scripts/export_model_bundle.py

Why: models/model.joblib is a DVC output, so it is not stored in Git, and a hosting service that builds
from GitHub would not have it.  This script copies the exact model that DVC produced and MLflow
registered, together with genuine snapshots of the records the dashboard shows, into a small folder
that IS committed:

* model.joblib + registry.json     - the served model and its MLflow registry entry
* pipeline_status.json + logs/     - the real execution record of the pipeline run that built it
* experiments_snapshot.json        - the MLflow runs / model versions, read from mlflow.db

The production server cannot run the pipeline or MLflow, so it shows these snapshots (clearly labelled
as such) instead of live data.  Re-run this script after every `dvc repro` that you want to deploy.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml import config  # noqa: E402

BUNDLE = ROOT / "deploy" / "model_bundle"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    registry = json.loads(config.REGISTRY_FILE.read_text(encoding="utf-8"))
    metadata = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
    model_md5 = md5(config.MODEL_FILE)
    if registry.get("model_md5") != model_md5:
        sys.exit("models/model.joblib does not match the registered champion - run `dvc repro` first.")

    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    (BUNDLE / "logs").mkdir(parents=True)
    shutil.copy2(config.MODEL_FILE, BUNDLE / "model.joblib")
    shutil.copy2(config.REGISTRY_FILE, BUNDLE / "registry.json")
    if config.PIPELINE_STATUS_FILE.exists():
        status = json.loads(config.PIPELINE_STATUS_FILE.read_text(encoding="utf-8"))
        status.pop("deploy", None)  # the deploy stage is recorded live by the production server
        (BUNDLE / "pipeline_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    # logs are published with the app: replace the local project path (it contains the user name)
    root_forms = {str(ROOT), str(ROOT).replace("\\", "\\\\"), ROOT.as_posix()}
    for log in config.LOGS_DIR.glob("*.log"):
        if log.stem != "dvc_repro":
            text = log.read_text(encoding="utf-8", errors="replace")
            for form in sorted(root_forms, key=len, reverse=True):
                text = text.replace(form, "<project>")
            (BUNDLE / "logs" / log.name).write_text(text, encoding="utf-8", newline="\n")

    from backend.app import experiments
    snapshot = experiments.compute()
    if not snapshot.get("available"):
        sys.exit(f"Could not read MLflow experiments: {snapshot.get('error') or snapshot.get('message')}")
    snapshot["tracking_uri"] = "snapshot of mlflow.db (exported for deployment)"
    (BUNDLE / "experiments_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    manifest = {
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": metadata["model_name"], "registered_version": registry["version"],
        "model_md5": model_md5, "decision_threshold": metadata["decision_threshold"],
        "features_used": metadata["features_used"],
        "trained_with": metadata.get("environment"),
    }
    (BUNDLE / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {metadata['model_name']} (registry version {registry['version']}, md5 {model_md5[:10]}) "
          f"to {BUNDLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
