"""Health, prediction, students and analytics endpoints."""
from __future__ import annotations

import logging
import sqlite3
from datetime import date
from typing import Literal, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from fastapi.responses import JSONResponse

from backend.app import analytics, db, settings
from backend.app.model_service import model_service
from backend.app.schemas import PredictRequest, StudentCreate
from ml import feature_store as fs
from ml.schema import ENTITY_ID, FEATURES

router = APIRouter()
log = logging.getLogger("edupredict.api")


def _require_model():
    if not model_service.ready:
        raise HTTPException(503, detail=model_service.error or "Model is not loaded. Run the pipeline first.")


def _push_to_feature_store(student_id: str, features: dict) -> None:
    if not (settings.ENABLE_FEAST_ONLINE and fs.available()):
        return
    try:
        import pandas as pd
        fs.push_online(pd.DataFrame([{ENTITY_ID: student_id, **features}]))
    except Exception as exc:  # noqa: BLE001 - the online store is an optimisation, never block the API
        log.warning("Feast online write failed for %s: %s", student_id, exc)


@router.get("/health", tags=["system"])
def health():
    db_ok = True
    try:
        with db.session() as conn:
            conn.execute("SELECT 1")
    except sqlite3.Error:
        db_ok = False
    return {"status": "ok" if db_ok and model_service.ready else "degraded",
            "database": "ok" if db_ok else "error",
            "model_loaded": model_service.ready, "model_name": (model_service.metadata or {}).get("model_name"),
            "model_version": model_service.version, "model_error": model_service.error,
            "feature_store": "available" if fs.available() else "not initialised"}


@router.post("/predict", tags=["prediction"])
def predict(req: PredictRequest, background: BackgroundTasks):
    _require_model()
    features = req.model_dump(include=set(FEATURES))
    # Inputs the model actually uses are mandatory: silently filling them with training medians would
    # produce a confident-looking prediction for a student we know nothing about.
    missing = [f for f in model_service.features_used if features.get(f) is None]
    if missing:
        return JSONResponse(status_code=422, content={"detail": "Validation failed", "errors": [
            {"field": f, "message": "Required: this input is used by the current model"} for f in missing]})
    result = model_service.predict_one(features)
    with db.session() as conn:
        if req.save_student:
            db.upsert_student(conn, req.student_id, req.student_name, features, source="prediction_form")
        pred_id = db.insert_prediction(conn, {
            "student_id": req.student_id, "student_name": req.student_name, "inputs": features,
            **{k: result[k] for k in ("predicted_result", "probability_at_risk", "confidence", "risk_level",
                                      "contributions", "recommendations", "model_name", "model_version",
                                      "latency_ms")},
            "source": "form"})
        created = conn.execute("SELECT created_at FROM predictions WHERE id = ?", [pred_id]).fetchone()[0]
    if req.save_student:
        background.add_task(_push_to_feature_store, req.student_id, features)
    return {"id": pred_id, "student_id": req.student_id, "student_name": req.student_name, "inputs": features,
            "created_at": created, **result}


@router.post("/predict/student/{student_id:path}", tags=["prediction"])
def predict_from_feature_store(student_id: str):
    """Predict for a stored student using features fetched from the Feast ONLINE store."""
    _require_model()
    if not fs.available():
        raise HTTPException(503, "Feature store is not initialised - run the pipeline (featurize stage).")
    row = fs.online_features([student_id])[0]
    if not row["found"]:
        raise HTTPException(404, f"No online features for student '{student_id}'")
    features = {f: row[f] for f in FEATURES}
    with db.session() as conn:
        student = db.get_student(conn, student_id)
    name = student["name"] if student else student_id
    result = model_service.predict_one(features)
    with db.session() as conn:
        pred_id = db.insert_prediction(conn, {
            "student_id": student_id, "student_name": name, "inputs": features,
            **{k: result[k] for k in ("predicted_result", "probability_at_risk", "confidence", "risk_level",
                                      "contributions", "recommendations", "model_name", "model_version",
                                      "latency_ms")},
            "source": "feature_store"})
    return {"id": pred_id, "student_id": student_id, "student_name": name, "inputs": features,
            "feature_source": "Feast online store", **result}


@router.get("/features/{student_id:path}", tags=["feature store"])
def online_features(student_id: str):
    if not fs.available():
        raise HTTPException(503, "Feature store is not initialised - run the pipeline (featurize stage).")
    row = fs.online_features([student_id])[0]
    if not row["found"]:
        raise HTTPException(404, f"No online features for student '{student_id}'")
    return {"feature_view": fs.FEATURE_VIEW, **row}


@router.get("/predictions", tags=["prediction"])
def predictions(limit: int = Query(20, ge=1, le=500), offset: int = Query(0, ge=0),
                student_id: Optional[str] = None):
    with db.session() as conn:
        items, total = db.list_predictions(conn, limit, offset, student_id)
    return {"items": items, "total": total}


@router.get("/predictions/{prediction_id}", tags=["prediction"])
def prediction_detail(prediction_id: int):
    with db.session() as conn:
        row = db.row_to_dict(conn.execute("SELECT * FROM predictions WHERE id = ?", [prediction_id]).fetchone())
    if not row:
        raise HTTPException(404, "Prediction not found")
    return row


@router.delete("/predictions", tags=["prediction"])
def clear_predictions(confirm: bool = False):
    if not confirm:
        raise HTTPException(400, "Pass confirm=true to delete the whole prediction history")
    with db.session() as conn:
        n = conn.execute("DELETE FROM predictions").rowcount
    return {"deleted": n}


@router.get("/students", tags=["students"])
def students(search: str = "", result: str = "", limit: int = Query(50, ge=1, le=500),
             offset: int = Query(0, ge=0),
             sort: str = "created_at", order: Literal["asc", "desc"] = "desc"):
    with db.session() as conn:
        items, total = db.list_students(conn, search.strip(), result, limit, offset, sort, order)
    return {"items": items, "total": total}


@router.post("/students", status_code=201, tags=["students"])
def add_student(req: StudentCreate, background: BackgroundTasks):
    features = req.model_dump(include=set(FEATURES))
    with db.session() as conn:
        if db.get_student(conn, req.student_id):
            raise HTTPException(409, f"Student ID '{req.student_id}' already exists")
        db.insert_student(conn, req.student_id, req.student_name, features, source="manual")
        student = db.get_student(conn, req.student_id)
    background.add_task(_push_to_feature_store, req.student_id, features)
    return student


@router.get("/students/{student_id:path}", tags=["students"])
def student_detail(student_id: str):
    with db.session() as conn:
        student = db.get_student(conn, student_id)
        if not student:
            raise HTTPException(404, "Student not found")
        history, _ = db.list_predictions(conn, 50, 0, student_id)
    return {**student, "predictions": history}


@router.delete("/students/{student_id:path}", tags=["students"])
def delete_student(student_id: str):
    with db.session() as conn:
        n = conn.execute("DELETE FROM students WHERE student_id = ?", [student_id]).rowcount
        m = conn.execute("DELETE FROM predictions WHERE student_id = ?", [student_id]).rowcount
    if not n:
        raise HTTPException(404, "Student not found")
    return {"deleted_student": student_id, "deleted_predictions": m}


@router.get("/analytics", tags=["analytics"])
def get_analytics(start_date: Optional[date] = None, end_date: Optional[date] = None,
                  academic_year: Optional[str] = Query(None, pattern=r"^\d{4}-\d{2}$")):
    if start_date and end_date and start_date > end_date:
        raise HTTPException(422, "start_date must be before end_date")
    return analytics.compute(start_date, end_date, academic_year)
