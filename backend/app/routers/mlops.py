"""Model metrics/info, experiments (MLflow), monitoring, pipeline status and datasets."""
from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from backend.app import datasets, db, experiments, monitoring, pipeline_runner, settings
from backend.app.model_service import _read_json, categories, model_service
from backend.app.schemas import ActivateBuiltin
from ml import config
from ml.pipeline_status import STAGES
from ml.schema import CATEGORICAL_FEATURES, ENGINEERED_FEATURE_LABELS, FEATURE_LABELS, FEATURES, NUMERIC_FEATURES

router = APIRouter()


# ------------------------------------------------------------------ model
@router.get("/model/metrics", tags=["model"])
def model_metrics():
    metrics = _read_json(config.METRICS_FILE)
    evaluation = _read_json(config.EVALUATION_REPORT)
    if not metrics or not evaluation:
        return {"available": False, "message": "No evaluation yet - run the pipeline (dvc repro)."}
    meta = model_service.metadata or _read_json(config.METADATA_FILE) or {}
    return {"available": True, "model_name": evaluation["model_name"], "summary": metrics,
            "final_model": evaluation["final_model"], "candidates": evaluation["candidates"],
            "feature_importance": evaluation["feature_importance"],
            "importance_method": evaluation.get("importance_method"),
            "calibration_curve": evaluation.get("calibration_curve", []),
            "selection_metric": meta.get("selection_metric"), "cv_scheme": meta.get("cv_scheme"),
            "decision_threshold": meta.get("decision_threshold", 0.5),
            "threshold_tuning": meta.get("threshold_tuning"),
            "at_default_threshold_0_5": evaluation["final_model"].get("at_default_threshold_0_5"),
            "features_used": meta.get("features_used"), "features_excluded": meta.get("features_excluded") or {},
            "features_unavailable": meta.get("features_unavailable") or [],
            "evaluated_on": "held-out test split (never used for training or model selection)"}


@router.get("/model/info", tags=["model"])
def model_info():
    meta = model_service.metadata or _read_json(config.METADATA_FILE)
    registry = _read_json(config.REGISTRY_FILE)
    schema = {
        "numeric": {f: {**spec} for f, spec in NUMERIC_FEATURES.items()},
        "categorical": {f: {**spec} for f, spec in CATEGORICAL_FEATURES.items()},
        "labels": FEATURE_LABELS, "engineered_labels": ENGINEERED_FEATURE_LABELS, "order": FEATURES,
    }
    if not meta:
        return {"available": False, "loaded": False, "schema": schema, "error": model_service.error}
    keep = ("model_name", "model_key", "best_params", "calibration", "classes", "positive_class",
            "decision_threshold", "threshold_tuning", "cv_scheme", "input_clipping",
            "features_used", "features_unavailable", "features_excluded", "engineered_features",
            "engineered_features_not_created",
            "selection_metric", "training_rows", "training_class_distribution", "data_source",
            "data_source_key", "mapping", "feature_source", "mlflow", "trained_at", "random_state",
            "environment", "data_files_md5")
    stats = meta.get("training_feature_stats", {})
    seen = {f: sorted(s["fractions"]) for f, s in stats.items() if s.get("type") == "categorical"}
    ranges = {f: {"min": s["min"], "max": s["max"], "median": s["median"]}
              for f, s in stats.items() if s.get("type") == "numeric"}
    return {"available": True, "loaded": model_service.ready, "loaded_from": model_service.loaded_from,
            "loaded_at": model_service.loaded_at, "registry": registry, "schema": schema,
            "categories": categories(), "categories_seen_in_training": seen, "training_ranges": ranges,
            **{k: meta.get(k) for k in keep}}


@router.post("/model/reload", tags=["model"])
def reload_model():
    ok = model_service.load()
    if not ok:
        raise HTTPException(503, model_service.error)
    return {"loaded": True, "loaded_from": model_service.loaded_from, "model_version": model_service.version}


@router.get("/experiments", tags=["mlflow"])
def get_experiments():
    return experiments.compute()


@router.get("/monitoring", tags=["model"])
def get_monitoring():
    return monitoring.compute()


# ------------------------------------------------------------------ pipeline
@router.get("/pipeline/status", tags=["pipeline"])
def pipeline_status(check_dvc: bool = False):
    return pipeline_runner.status(check_dvc)


@router.get("/pipeline/logs/{stage}", tags=["pipeline"])
def pipeline_logs(stage: str, tail: int = Query(400, ge=10, le=5000)):
    valid = {s["key"] for s in STAGES} | {"dvc_repro"}
    if stage not in valid:
        raise HTTPException(404, f"Unknown stage '{stage}'")
    if stage == "deploy":
        st = pipeline_runner.status()["stages"][-1]
        return {"stage": stage, "log": "\n".join(f"{k}: {v}" for k, v in st.items() if v is not None)}
    text = pipeline_runner.read_log(stage, tail)
    if text is None:
        raise HTTPException(404, "No log yet - this stage has not been executed")
    return {"stage": stage, "log": text}


@router.post("/pipeline/run", status_code=202, tags=["pipeline"])
def run_pipeline(force: bool = False):
    if not settings.ALLOW_PIPELINE_RUN:
        raise HTTPException(403, "Running the pipeline from the API is disabled (EDUPREDICT_ALLOW_PIPELINE_RUN)")
    if not pipeline_runner.start_run(force, on_finish=model_service.load):
        raise HTTPException(409, "A pipeline run is already in progress")
    return {"started": True, "force": force}


# ------------------------------------------------------------------ datasets
@router.get("/datasets", tags=["datasets"])
def list_datasets():
    with db.session() as conn:
        rows = [db.row_to_dict(r) for r in conn.execute("SELECT * FROM datasets ORDER BY id DESC").fetchall()]
    params = config.load_params()
    for r in rows:
        r["active"] = params["data"]["source"] == "upload" and params["data"]["upload_file"] == r["stored_path"]
    return {"builtin": datasets.builtin_datasets(), "uploads": rows, "active_source": params["data"]["source"]}


@router.post("/datasets/upload", status_code=201, tags=["datasets"])
async def upload_dataset(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(415, "Only .csv files are accepted")
    content = await file.read()
    if len(content) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.MAX_UPLOAD_MB} MB")
    if not content.strip():
        raise HTTPException(422, "The file is empty")
    try:
        return datasets.save_upload(file.filename, content)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Could not parse CSV: {exc}") from exc


@router.get("/datasets/{dataset_id}", tags=["datasets"])
def dataset_detail(dataset_id: int):
    with db.session() as conn:
        row = db.row_to_dict(conn.execute("SELECT * FROM datasets WHERE id = ?", [dataset_id]).fetchone())
    if not row:
        raise HTTPException(404, "Dataset not found")
    path = config.ROOT / row["stored_path"]
    if path.exists():
        row["preview"] = datasets.inspect_file(path)["preview"]
    return row


def _require_retraining_enabled():
    # choosing a training dataset edits params.yaml, which only makes sense where the pipeline can run
    if not settings.ALLOW_PIPELINE_RUN:
        raise HTTPException(403, "Retraining controls are disabled on this server (EDUPREDICT_ALLOW_PIPELINE_RUN)")


@router.post("/datasets/{dataset_id}/activate", tags=["datasets"])
def activate_dataset(dataset_id: int):
    _require_retraining_enabled()
    with db.session() as conn:
        row = db.row_to_dict(conn.execute("SELECT * FROM datasets WHERE id = ?", [dataset_id]).fetchone())
    if not row:
        raise HTTPException(404, "Dataset not found")
    if not row["has_target"]:
        raise HTTPException(422, "Dataset has no 'result' label column - it can be used for batch prediction only")
    if not row["validation"]["passed"]:
        raise HTTPException(422, "Dataset failed validation: " + "; ".join(row["validation"]["errors"]))
    datasets.set_training_source("upload", row["stored_path"])
    return {"active_source": "upload", "upload_file": row["stored_path"],
            "next_step": "Run the pipeline (MLOps Pipeline page or `dvc repro`) to retrain on this dataset."}


@router.post("/datasets/activate-builtin", tags=["datasets"])
def activate_builtin(req: ActivateBuiltin):
    _require_retraining_enabled()
    datasets.set_training_source(req.source, "")
    return {"active_source": req.source,
            "next_step": "Run the pipeline (MLOps Pipeline page or `dvc repro`) to retrain on this dataset."}


@router.post("/datasets/{dataset_id}/batch-predict", tags=["datasets"])
def batch_predict(dataset_id: int):
    import pandas as pd

    from ml.mapping import map_dataset, read_any_csv
    if not model_service.ready:
        raise HTTPException(503, "Model is not loaded")
    with db.session() as conn:
        row = db.row_to_dict(conn.execute("SELECT * FROM datasets WHERE id = ?", [dataset_id]).fetchone())
    if not row:
        raise HTTPException(404, "Dataset not found")
    raw = read_any_csv(config.ROOT / row["stored_path"])
    mapped, _ = map_dataset(raw, "auto", source_name=f"DS{dataset_id}",
                            assumed_school_days=config.load_params()["data"]["uci_assumed_school_days"])
    if len(mapped) > 5000:
        raise HTTPException(413, "Batch prediction is limited to 5000 rows")
    names = mapped["student_name"] if "student_name" in mapped else mapped["student_id"]
    records = mapped[FEATURES].astype(object).where(mapped[FEATURES].notna(), None).to_dict(orient="records")
    probs = model_service.predict_proba(records)
    from backend.app.model_service import recommendations, risk_level
    n_risk = 0
    with db.session() as conn:
        for sid, name, feats, p in zip(mapped["student_id"], names, records, probs):
            p = float(p)
            res = "At Risk" if p >= model_service.metadata.get("decision_threshold", 0.5) else "Pass"
            n_risk += res == "At Risk"
            db.upsert_student(conn, str(sid), str(name) if pd.notna(name) else str(sid), feats,
                              source=f"dataset:{row['filename']}")
            db.insert_prediction(conn, {
                "student_id": str(sid), "student_name": str(name) if pd.notna(name) else str(sid), "inputs": feats,
                "predicted_result": res, "probability_at_risk": round(p, 4),
                "confidence": round(p if res == "At Risk" else 1 - p, 4), "risk_level": risk_level(p),
                "contributions": [], "recommendations": recommendations(feats, res),
                "model_name": model_service.metadata.get("model_name"), "model_version": model_service.version,
                "latency_ms": None, "source": f"batch:{dataset_id}"})
    return {"dataset_id": dataset_id, "predicted": len(records), "at_risk": n_risk, "pass": len(records) - n_risk}


@router.delete("/datasets/{dataset_id}", tags=["datasets"])
def delete_dataset(dataset_id: int):
    with db.session() as conn:
        row = db.row_to_dict(conn.execute("SELECT * FROM datasets WHERE id = ?", [dataset_id]).fetchone())
        if not row:
            raise HTTPException(404, "Dataset not found")
        params = config.load_params()
        if params["data"]["source"] == "upload" and params["data"]["upload_file"] == row["stored_path"]:
            raise HTTPException(409, "This dataset is the active training source - activate another one first")
        conn.execute("DELETE FROM datasets WHERE id = ?", [dataset_id])
    (config.ROOT / row["stored_path"]).unlink(missing_ok=True)
    return {"deleted": dataset_id}


# ------------------------------------------------------------------ settings
@router.get("/settings", tags=["system"])
def get_settings():
    params = config.load_params()
    return {"database_path": str(settings.DATABASE_PATH.relative_to(config.ROOT))
            if settings.DATABASE_PATH.is_relative_to(config.ROOT) else str(settings.DATABASE_PATH),
            "cors_origins": settings.CORS_ORIGINS, "model_source": settings.MODEL_SOURCE,
            "mlflow_tracking_uri": config.mlflow_tracking_uri(), "mlflow_ui_url": settings.MLFLOW_UI_URL,
            "max_upload_mb": settings.MAX_UPLOAD_MB, "feast_online_writes": settings.ENABLE_FEAST_ONLINE,
            "pipeline_run_enabled": settings.ALLOW_PIPELINE_RUN, "params": params}
