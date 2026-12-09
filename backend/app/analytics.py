"""Dashboard analytics computed from the real SQLite records (no fabricated values).

Every section returns an empty list / null when there is no data, so the frontend
can show a meaningful empty state instead of placeholder numbers.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from backend.app import db
from backend.app.model_service import _read_json, model_service
from ml import config
from ml.schema import FEATURE_LABELS


def academic_year(ts: pd.Timestamp) -> str:
    start = ts.year if ts.month >= 6 else ts.year - 1  # academic year runs June -> May
    return f"{start}-{(start + 1) % 100:02d}"


def _predictions_frame(conn) -> pd.DataFrame:
    rows = conn.execute("SELECT * FROM predictions ORDER BY id").fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame([dict(r) for r in rows])
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, format="ISO8601")
    inputs = df["inputs"].map(json.loads).apply(pd.Series)
    df = pd.concat([df.drop(columns=["inputs"]), inputs], axis=1)
    df["academic_year"] = df["created_at"].map(academic_year)
    df["month"] = df["created_at"].dt.strftime("%Y-%m")
    return df


def _filter(df: pd.DataFrame, start: date | None, end: date | None, year: str | None) -> pd.DataFrame:
    if df.empty:
        return df
    if start:
        df = df[df["created_at"].dt.date >= start]
    if end:
        df = df[df["created_at"].dt.date <= end]
    if year:
        df = df[df["academic_year"] == year]
    return df


def _trend(current: float | None, previous: float | None) -> dict | None:
    if current is None or previous is None:
        return None
    change = current - previous
    pct = (change / previous * 100) if previous else None
    return {"change": round(change, 2), "change_pct": round(pct, 1) if pct is not None else None}


def _band(marks: float | None) -> str:
    if marks is None or np.isnan(marks):
        return "Unknown"
    if marks >= 85:
        return "Excellent (85-100)"
    if marks >= 70:
        return "Good (70-84)"
    if marks >= 50:
        return "Average (50-69)"
    return "Below 50"


def _att_band(a: float | None) -> str:
    if a is None or np.isnan(a):
        return "Unknown"
    if a < 60:
        return "<60%"
    if a < 75:
        return "60-74%"
    if a < 90:
        return "75-89%"
    return "90-100%"


def compute(start: date | None = None, end: date | None = None, year: str | None = None) -> dict:
    with db.session() as conn:
        total_students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        avg_marks_row = conn.execute("SELECT AVG(previous_marks), COUNT(previous_marks) FROM students").fetchone()
        all_preds = _predictions_frame(conn)

    years = sorted(all_preds["academic_year"].unique().tolist(), reverse=True) if not all_preds.empty else []
    preds = _filter(all_preds, start, end, year)
    latest = preds.sort_values("id").groupby("student_id").tail(1) if not preds.empty else preds

    metrics = _read_json(config.METRICS_FILE)
    evaluation = _read_json(config.EVALUATION_REPORT) or {}

    # ---------------- KPI cards
    n_pred_students = int(latest["student_id"].nunique()) if not latest.empty else 0
    n_pass = int((latest["predicted_result"] == "Pass").sum()) if not latest.empty else 0
    n_risk = int((latest["predicted_result"] == "At Risk").sum()) if not latest.empty else 0

    trends = {}
    if not preds.empty and preds["month"].nunique() >= 2:
        months = sorted(preds["month"].unique())
        cur, prev = preds[preds["month"] == months[-1]], preds[preds["month"] == months[-2]]
        trends = {
            "period": f"{months[-1]} vs {months[-2]}",
            "students_predicted": _trend(cur["student_id"].nunique(), prev["student_id"].nunique()),
            "predicted_pass": _trend(int((cur["predicted_result"] == "Pass").sum()),
                                     int((prev["predicted_result"] == "Pass").sum())),
            "at_risk": _trend(int((cur["predicted_result"] == "At Risk").sum()),
                              int((prev["predicted_result"] == "At Risk").sum())),
            "average_score": _trend(round(float(cur["previous_marks"].mean()), 2),
                                    round(float(prev["previous_marks"].mean()), 2))
            if cur["previous_marks"].notna().any() and prev["previous_marks"].notna().any() else None,
        }

    kpis = {
        "total_students": total_students,
        "students_predicted": n_pred_students,
        "predicted_pass": n_pass,
        "at_risk": n_risk,
        "model_accuracy": metrics.get("accuracy") if metrics else None,
        "model_f1": metrics.get("f1") if metrics else None,
        "model_accuracy_source": "held-out test split (reports/metrics.json)" if metrics else None,
        "average_score": round(avg_marks_row[0], 2) if avg_marks_row[1] else None,
        "average_score_basis": f"mean Previous Marks of {avg_marks_row[1]} registered students"
        if avg_marks_row[1] else None,
        "trends": trends,
    }

    # ---------------- charts
    distribution = []
    if not latest.empty:
        bands = latest["previous_marks"].map(_band).value_counts()
        order = ["Excellent (85-100)", "Good (70-84)", "Average (50-69)", "Below 50", "Unknown"]
        distribution = [{"band": b, "count": int(bands[b])} for b in order if b in bands]

    monthly = []
    if not preds.empty:
        for m, g in preds.groupby("month"):
            monthly.append({
                "month": m, "predictions": int(len(g)),
                "pass": int((g["predicted_result"] == "Pass").sum()),
                "at_risk": int((g["predicted_result"] == "At Risk").sum()),
                "pass_rate": round(float((g["predicted_result"] == "Pass").mean() * 100), 1),
                "avg_previous_marks": round(float(g["previous_marks"].mean()), 1)
                if g["previous_marks"].notna().any() else None,
                "avg_attendance": round(float(g["attendance_pct"].mean()), 1)
                if g["attendance_pct"].notna().any() else None,
            })

    by_attendance = []
    if not latest.empty:
        latest = latest.assign(att_band=latest["attendance_pct"].map(_att_band))
        for b in ["<60%", "60-74%", "75-89%", "90-100%", "Unknown"]:
            g = latest[latest["att_band"] == b]
            if len(g):
                by_attendance.append({"band": b, "pass": int((g["predicted_result"] == "Pass").sum()),
                                      "at_risk": int((g["predicted_result"] == "At Risk").sum())})

    scatter = []
    if not latest.empty:
        pts = latest.dropna(subset=["attendance_pct", "previous_marks"]).tail(500)
        scatter = [{"student_id": r.student_id, "name": r.student_name, "attendance": r.attendance_pct,
                    "previous_marks": r.previous_marks, "result": r.predicted_result,
                    "probability_at_risk": r.probability_at_risk} for r in pts.itertuples()]

    importance = evaluation.get("feature_importance", [])

    # ---------------- recent predictions
    recent = []
    if not preds.empty:
        for r in preds.sort_values("id", ascending=False).head(100).itertuples():
            recent.append({"id": r.id, "student_id": r.student_id, "student_name": r.student_name,
                           "study_hours_per_week": _nan(r.study_hours_per_week),
                           "attendance_pct": _nan(r.attendance_pct), "previous_marks": _nan(r.previous_marks),
                           "predicted_result": r.predicted_result, "confidence": r.confidence,
                           "probability_at_risk": r.probability_at_risk, "risk_level": r.risk_level,
                           "created_at": r.created_at.isoformat()})

    # ---------------- insights
    attention = []
    if not latest.empty:
        risky = latest[latest["predicted_result"] == "At Risk"].sort_values("probability_at_risk", ascending=False)
        for r in risky.head(6).itertuples():
            reasons = []
            att, marks, study = _nan(r.attendance_pct), _nan(r.previous_marks), _nan(r.study_hours_per_week)
            if att is not None and att < 75:
                reasons.append(f"attendance {att:.0f}%")
            if marks is not None and marks < 50:
                reasons.append(f"previous marks {marks:.0f}%")
            if study is not None and study < 5:
                reasons.append(f"{study:.1f} study h/week")
            attention.append({"student_id": r.student_id, "student_name": r.student_name,
                              "probability_at_risk": r.probability_at_risk, "reasons": reasons})

    improvements = []
    if not preds.empty:
        for sid, g in preds.sort_values("id").groupby("student_id"):
            if len(g) >= 2:
                first, last = g.iloc[0], g.iloc[-1]
                improvements.append({
                    "student_id": sid, "student_name": last["student_name"],
                    "first_probability_at_risk": float(first["probability_at_risk"]),
                    "latest_probability_at_risk": float(last["probability_at_risk"]),
                    "change": round(float(last["probability_at_risk"] - first["probability_at_risk"]), 4),
                    "first_result": first["predicted_result"], "latest_result": last["predicted_result"],
                    "assessments": int(len(g))})
        improvements.sort(key=lambda d: d["change"])

    model_insights = []
    meta = model_service.metadata
    if meta:
        if importance:
            top = importance[0]
            model_insights.append(f"'{top['label']}' is the most influential input (permutation importance "
                                  f"{top['importance']:.3f} ROC-AUC drop on the test split).")
        if meta.get("features_unavailable"):
            labels = ", ".join(FEATURE_LABELS[f] for f in meta["features_unavailable"])
            model_insights.append(f"Not used by the current model (absent from the training data): {labels}.")
        if metrics and evaluation.get("final_model"):
            base = evaluation["final_model"].get("baseline_majority_class_accuracy")
            model_insights.append(
                f"{meta['model_name']} test accuracy {metrics['accuracy']:.1%} vs. {base:.1%} for always "
                f"predicting the majority class; At-Risk recall {metrics['recall']:.1%}.")
        model_insights.append(f"Trained on: {meta.get('data_source')}.")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filters": {"start_date": start.isoformat() if start else None,
                    "end_date": end.isoformat() if end else None, "academic_year": year},
        "academic_years": years,
        "kpis": kpis,
        "charts": {"performance_distribution": distribution, "monthly_performance": monthly,
                   "pass_vs_risk_by_attendance": by_attendance, "feature_importance": importance,
                   "attendance_vs_performance": scatter},
        "recent_predictions": recent,
        "insights": {"students_requiring_attention": attention,
                     "improvement_trends": improvements[:6],
                     "model_insights": model_insights},
        "model_ready": model_service.ready,
    }


def _nan(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v
