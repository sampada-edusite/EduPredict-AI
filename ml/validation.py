"""Data validation rules for the canonical schema (used by the pipeline and the upload API)."""
from __future__ import annotations

import pandas as pd

from ml.schema import CATEGORICAL_FEATURES, CLASSES, ENTITY_ID, FEATURES, NUMERIC_FEATURES, TARGET

MIN_ROWS = 50
MAX_MISSING_RATE = 0.4  # for features that are available at all


def validate_frame(df: pd.DataFrame, unavailable: list[str] | None = None, require_target: bool = True,
                   min_rows: int = MIN_ROWS) -> dict:
    """Return a structured validation report.  ``passed`` is False when an error was found."""
    unavailable = set(unavailable or [])
    errors: list[str] = []
    warnings: list[str] = []
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str, severity: str = "error"):
        checks.append({"check": name, "passed": bool(ok), "detail": detail, "severity": severity})
        if not ok:
            (errors if severity == "error" else warnings).append(f"{name}: {detail}")

    check("row_count", len(df) >= min_rows, f"{len(df)} rows (minimum {min_rows})")
    missing_cols = [c for c in [ENTITY_ID, *FEATURES] if c not in df.columns]
    check("required_columns", not missing_cols, "all canonical columns present" if not missing_cols
          else f"missing columns: {missing_cols}")

    available = [f for f in FEATURES if f in df.columns and f not in unavailable and df[f].notna().any()]
    check("available_features", len(available) >= 2,
          f"{len(available)} usable features: {available}")
    if unavailable:
        warnings.append(f"features unavailable in this dataset (will not be used): {sorted(unavailable)}")

    for f in available:
        miss = float(df[f].isna().mean())
        check(f"missing_rate:{f}", miss <= MAX_MISSING_RATE, f"{miss:.1%} missing", severity="warning")
        if f in NUMERIC_FEATURES:
            spec = NUMERIC_FEATURES[f]
            vals = pd.to_numeric(df[f], errors="coerce")
            non_numeric = int(vals.isna().sum() - df[f].isna().sum())
            check(f"numeric_type:{f}", non_numeric == 0, f"{non_numeric} non-numeric values")
            out = int(((vals < spec["min"]) | (vals > spec["max"])).sum())
            check(f"value_range:{f}", out == 0, f"{out} values outside [{spec['min']}, {spec['max']}]",
                  severity="warning")
        else:
            allowed = set(CATEGORICAL_FEATURES[f]["categories"])
            bad = sorted(set(df[f].dropna().astype(str)) - allowed)
            check(f"allowed_categories:{f}", not bad, f"unexpected values: {bad}" if bad else "ok",
                  severity="warning")

    if ENTITY_ID in df.columns:
        dup_ids = int(df[ENTITY_ID].duplicated().sum())
        check("unique_student_id", dup_ids == 0, f"{dup_ids} duplicated IDs", severity="warning")

    if require_target:
        if TARGET not in df.columns or df[TARGET].isna().all():
            check("target_present", False, f"target column '{TARGET}' missing or empty")
        else:
            labels = df[TARGET].dropna()
            bad = sorted(set(labels) - set(CLASSES))
            check("target_values", not bad, f"unexpected labels: {bad}" if bad else "Pass / At Risk only")
            counts = labels.value_counts().to_dict()
            check("both_classes", len(counts) == 2, f"class counts: {counts}")
            if len(counts) == 2:
                minority = min(counts.values()) / sum(counts.values())
                check("class_balance", minority >= 0.05, f"minority class share {minority:.1%}",
                      severity="warning")
            check("target_missing", labels.size == len(df), f"{len(df) - labels.size} rows without label",
                  severity="warning")

    return {
        "passed": not errors,
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "available_features": available,
        "unavailable_features": sorted(unavailable),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }
