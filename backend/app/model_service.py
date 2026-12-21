"""Loads the trained model (MLflow registry 'champion' or local artifact) and serves predictions.

Loading a model is the pipeline's *Deployment* stage: its real outcome is written to
reports/pipeline_status.json so the MLOps dashboard reflects what is actually being served.
"""
from __future__ import annotations

import json
import logging
import threading
import time

import joblib
import numpy as np
import pandas as pd

from backend.app import settings
from ml import config
from ml.pipeline_status import _now, write_stage
from ml.schema import CATEGORICAL_FEATURES, FEATURE_LABELS, FEATURES, NEGATIVE_CLASS, NUMERIC_FEATURES, POSITIVE_CLASS

log = logging.getLogger("edupredict.model")


def _read_json(path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def risk_level(p_at_risk: float) -> str:
    if p_at_risk >= 0.7:
        return "High"
    if p_at_risk >= 0.4:
        return "Moderate"
    return "Low"


class ModelService:
    def __init__(self) -> None:
        self.model = None
        self.metadata: dict | None = None
        self.registry: dict | None = None
        self.loaded_from: str | None = None
        self.loaded_at: str | None = None
        self.error: str | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ loading
    @property
    def ready(self) -> bool:
        return self.model is not None and self.metadata is not None

    def load(self) -> bool:
        with self._lock:
            start = time.perf_counter()
            write_stage("deploy", status="running", started_at=_now(), finished_at=None, error=None,
                        duration_seconds=None, log_file=None)
            metadata = _read_json(config.METADATA_FILE)
            registry = _read_json(config.REGISTRY_FILE)
            model, source, error = None, None, None
            if metadata is None:
                error = "No trained model found - run the pipeline (dvc repro)."
            else:
                if settings.MODEL_SOURCE == "registry" and registry:
                    try:
                        import mlflow
                        import mlflow.sklearn
                        mlflow.set_tracking_uri(config.mlflow_tracking_uri())
                        model = mlflow.sklearn.load_model(registry["model_uri"])
                        source = f"MLflow registry: {registry['model_uri']} (version {registry['version']})"
                    except Exception as exc:  # noqa: BLE001
                        log.warning("Registry load failed (%s); falling back to local artifact", exc)
                if model is None and config.MODEL_FILE.exists():
                    model = joblib.load(config.MODEL_FILE)
                    source = f"Local artifact: {config.MODEL_FILE.relative_to(config.ROOT)}"
                if model is None:
                    error = "Model artifact not found."
            duration = round(time.perf_counter() - start, 3)
            if model is None:
                self.model, self.error = None, error
                write_stage("deploy", status="failed", finished_at=_now(), duration_seconds=duration, error=error)
                return False
            self.model, self.metadata, self.registry = model, metadata, registry
            self.loaded_from, self.loaded_at, self.error = source, _now(), None
            write_stage("deploy", status="success", finished_at=_now(), duration_seconds=duration,
                        model_source=source, model_version=(registry or {}).get("version"),
                        model_name=metadata.get("model_name"))
            log.info("Model loaded from %s in %.2fs", source, duration)
            return True

    # ------------------------------------------------------------------ prediction
    @property
    def features_used(self) -> list[str]:
        return self.metadata["features_used"] if self.metadata else []

    @property
    def version(self) -> str | None:
        if self.registry:
            return str(self.registry.get("version"))
        return None

    def _frame(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame([{f: r.get(f) for f in self.features_used} for r in rows], columns=self.features_used)
        for f in self.features_used:
            if f in NUMERIC_FEATURES:
                df[f] = pd.to_numeric(df[f], errors="coerce").astype(float)
            else:
                df[f] = df[f].astype(object).where(df[f].notna(), np.nan)
        return df

    def predict_proba(self, rows: list[dict]) -> np.ndarray:
        return self.model.predict_proba(self._frame(rows))[:, 1]

    def _reference_values(self) -> dict:
        stats = self.metadata.get("training_feature_stats", {})
        ref = {}
        for f in self.features_used:
            s = stats.get(f, {})
            if s.get("type") == "numeric":
                ref[f] = s["median"]
            elif s.get("type") == "categorical" and s.get("fractions"):
                ref[f] = max(s["fractions"], key=s["fractions"].get)
        return ref

    def contributions(self, row: dict, p_at_risk: float) -> list[dict]:
        """Local, model-agnostic explanation: how much the at-risk probability changes when a
        feature is replaced by the typical (median / most common) training value."""
        ref = self._reference_values()
        variants = []
        for f in self.features_used:
            alt = dict(row)
            alt[f] = ref.get(f)
            variants.append(alt)
        probs = self.predict_proba(variants)
        out = []
        for f, p_ref in zip(self.features_used, probs):
            delta = float(p_at_risk - p_ref)  # >0: this value pushes towards At Risk
            out.append({"feature": f, "label": FEATURE_LABELS[f], "value": row.get(f),
                        "reference_value": ref.get(f), "effect_on_risk": round(delta, 4),
                        "direction": "increases risk" if delta > 0.005 else
                        "decreases risk" if delta < -0.005 else "neutral"})
        return sorted(out, key=lambda d: abs(d["effect_on_risk"]), reverse=True)

    def out_of_range(self, row: dict) -> list[dict]:
        """Numeric inputs outside the range seen in training. The model clips them to the nearest
        training value, so the user is told the prediction treats them as that edge value."""
        stats = self.metadata.get("training_feature_stats", {})
        out = []
        for f in self.features_used:
            s, v = stats.get(f, {}), row.get(f)
            if s.get("type") == "numeric" and v is not None and not (s["min"] <= v <= s["max"]):
                out.append({"feature": f, "label": FEATURE_LABELS[f], "value": v,
                            "training_min": s["min"], "training_max": s["max"]})
        return out

    def predict_one(self, row: dict) -> dict:
        start = time.perf_counter()
        p = float(self.predict_proba([row])[0])
        threshold = self.metadata.get("decision_threshold", 0.5)
        result = POSITIVE_CLASS if p >= threshold else NEGATIVE_CLASS
        contributions = self.contributions(row, p)
        missing_inputs = [f for f in self.features_used if row.get(f) is None]
        return {
            "predicted_result": result,
            "probability_at_risk": round(p, 4),
            "probability_pass": round(1 - p, 4),
            "decision_threshold": threshold,
            "inputs_outside_training_range": self.out_of_range(row),
            "confidence": round(p if result == POSITIVE_CLASS else 1 - p, 4),
            "risk_level": risk_level(p),
            "contributions": contributions,
            "recommendations": recommendations(row, result),
            "features_used": self.features_used,
            "features_ignored": [f for f in FEATURES if f not in self.features_used],
            "missing_inputs_imputed": missing_inputs,
            "model_name": self.metadata.get("model_name"),
            "model_version": self.version,
            "probability_note": f"Calibrated probability ({self.metadata.get('calibration', 'calibrated')})",
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        }


def recommendations(row: dict, result: str) -> list[dict]:
    """Rule-based academic guidance derived from the entered values (general advice,
    not a model output)."""
    recs = []

    def add(priority, title, detail):
        recs.append({"priority": priority, "title": title, "detail": detail})

    att, study, marks = row.get("attendance_pct"), row.get("study_hours_per_week"), row.get("previous_marks")
    assign, sleep, extra = row.get("assignments_completed_pct"), row.get("sleep_hours_per_day"), \
        row.get("extracurricular_level")
    if att is not None and att < 75:
        add("high", "Improve class attendance",
            f"Attendance is {att:.0f}%. Aim for at least 85% - set up attendance check-ins with a mentor.")
    elif att is not None and att < 85:
        add("medium", "Keep attendance consistent", f"Attendance is {att:.0f}%; target 90%+ for steady progress.")
    if marks is not None and marks < 50:
        add("high", "Remedial support for core topics",
            f"Previous marks are {marks:.0f}%. Schedule weekly remedial sessions and revisit foundational topics.")
    elif marks is not None and marks < 65:
        add("medium", "Targeted revision", "Identify weak topics from past assessments and practise them weekly.")
    if study is not None and study < 5:
        add("high" if result == POSITIVE_CLASS else "medium", "Increase structured study time",
            f"{study:.1f} h/week of study. Build a timetable with at least 8-10 focused hours per week.")
    if assign is not None and assign < 70:
        add("high", "Complete pending assignments",
            f"Only {assign:.0f}% of assignments completed. Use a weekly checklist and submission reminders.")
    if sleep is not None and (sleep < 6 or sleep > 10):
        add("medium", "Healthy sleep routine",
            f"{sleep:.1f} h/day of sleep. 7-9 hours supports concentration and memory.")
    if extra == "High" and result == POSITIVE_CLASS:
        add("medium", "Balance extracurricular load",
            "High extracurricular involvement - agree a balanced weekly plan with academic priorities.")
    if result == POSITIVE_CLASS:
        add("high", "Assign an academic mentor", "Schedule a fortnightly review with a faculty mentor.")
    if not recs:
        add("low", "Maintain current habits", "Indicators look healthy - keep the current study routine.")
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(recs, key=lambda r: order[r["priority"]])


model_service = ModelService()


def categories() -> dict:
    return {f: spec["categories"] for f, spec in CATEGORICAL_FEATURES.items()}
