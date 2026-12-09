"""Model monitoring: prediction volume, latency, class mix and input drift (PSI) vs. training data."""
from __future__ import annotations

import numpy as np

from backend.app import db
from backend.app.analytics import _predictions_frame
from backend.app.model_service import model_service
from ml.schema import FEATURE_LABELS

MIN_SAMPLES_FOR_DRIFT = 30


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, 1e-4, None)
    a = np.clip(actual, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _drift_status(psi: float) -> str:
    return "stable" if psi < 0.1 else "moderate shift" if psi < 0.25 else "significant shift"


def compute(window: int = 500) -> dict:
    with db.session() as conn:
        df = _predictions_frame(conn)
    meta = model_service.metadata or {}
    stats = meta.get("training_feature_stats", {})
    out = {"model_ready": model_service.ready, "model_name": meta.get("model_name"),
           "model_version": model_service.version, "loaded_from": model_service.loaded_from,
           "loaded_at": model_service.loaded_at, "total_predictions": int(len(df)),
           "min_samples_for_drift": MIN_SAMPLES_FOR_DRIFT}
    if df.empty:
        return {**out, "daily": [], "drift": [], "latency": None, "class_mix": None, "confidence": None}

    recent = df.sort_values("id").tail(window)
    daily = (df.assign(day=df["created_at"].dt.strftime("%Y-%m-%d"))
             .groupby("day").agg(predictions=("id", "count"),
                                 at_risk=("predicted_result", lambda s: int((s == "At Risk").sum())),
                                 avg_confidence=("confidence", "mean"), avg_latency_ms=("latency_ms", "mean"))
             .reset_index())
    daily_list = [{"day": r.day, "predictions": int(r.predictions), "at_risk": int(r.at_risk),
                   "avg_confidence": round(float(r.avg_confidence), 4),
                   "avg_latency_ms": round(float(r.avg_latency_ms), 2) if r.avg_latency_ms == r.avg_latency_ms
                   else None} for r in daily.itertuples()]

    train_dist = meta.get("training_class_distribution", {})
    total_train = sum(train_dist.values()) or 1
    class_mix = {"recent_at_risk_rate": round(float((recent["predicted_result"] == "At Risk").mean()), 4),
                 "training_at_risk_rate": round(train_dist.get("At Risk", 0) / total_train, 4),
                 "window": int(len(recent))}

    drift = []
    for f in meta.get("features_used", []):
        s = stats.get(f)
        values = recent[f].dropna() if f in recent else []
        item = {"feature": f, "label": FEATURE_LABELS[f], "n": int(len(values))}
        if s is None or len(values) < MIN_SAMPLES_FOR_DRIFT:
            item.update({"psi": None, "status": "insufficient data"})
        elif s["type"] == "numeric":
            edges = np.array(s["bin_edges"], dtype=float)
            edges[0], edges[-1] = -np.inf, np.inf
            counts, _ = np.histogram(values.astype(float), bins=edges)
            psi = _psi(np.array(s["bin_fractions"]), counts / counts.sum())
            item.update({"psi": round(psi, 4), "status": _drift_status(psi),
                         "training_mean": round(s["mean"], 2), "recent_mean": round(float(values.mean()), 2)})
        else:
            cats = sorted(set(s["fractions"]) | set(values.unique()))
            exp = np.array([s["fractions"].get(c, 0.0) for c in cats])
            act = np.array([(values == c).mean() for c in cats])
            psi = _psi(exp, act)
            item.update({"psi": round(psi, 4), "status": _drift_status(psi),
                         "training_distribution": s["fractions"],
                         "recent_distribution": {c: round(float(a), 4) for c, a in zip(cats, act)}})
        drift.append(item)

    lat = recent["latency_ms"].dropna()
    return {**out, "daily": daily_list, "drift": drift, "class_mix": class_mix,
            "latency": {"p50_ms": round(float(lat.quantile(0.5)), 2), "p95_ms": round(float(lat.quantile(0.95)), 2)}
            if len(lat) else None,
            "confidence": {"mean": round(float(recent["confidence"].mean()), 4),
                           "low_confidence_share": round(float((recent["confidence"] < 0.6).mean()), 4)}}
