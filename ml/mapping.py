"""Data-mapping layer: converts source datasets to the canonical EduPredict schema.

Source datasets rarely have exactly the fields the application asks for.  Instead of
pretending they match, each *mapping profile* states explicitly

* which canonical feature comes from which source column and how it is transformed,
* which canonical features are NOT available in the source (left empty -> the
  training stage drops them, and the API reports them as "not used by the model"),
* how the target label is derived.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ml.schema import CATEGORICAL_FEATURES, ENTITY_ID, FEATURES, NEGATIVE_CLASS, POSITIVE_CLASS, TARGET

# ---------------------------------------------------------------- canonical / aliases
_ALIASES = {
    "student_id": ["student_id", "studentid", "id"],
    "student_name": ["student_name", "name", "studentname"],
    "study_hours_per_week": ["study_hours_per_week", "studyhoursperweek", "study_hours", "weekly_study_hours"],
    "attendance_pct": ["attendance_pct", "attendance_percentage", "attendance", "attendancepercent"],
    "previous_marks": ["previous_marks", "previousmarks", "previous_score", "previous_grade"],
    "assignments_completed_pct": ["assignments_completed_pct", "assignments_completed_percentage",
                                   "assignments_completed", "assignment_completion"],
    "sleep_hours_per_day": ["sleep_hours_per_day", "sleep_hours", "sleephoursperday"],
    "extracurricular_level": ["extracurricular_level", "extracurricular_activity_level", "extracurricular"],
    "family_income_category": ["family_income_category", "family_income", "income_category"],
    "result": ["result", "target", "outcome", "pass_status"],
}


def _norm(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")


def _canonical_rename(df: pd.DataFrame) -> dict:
    # compare names ignoring case, spaces, punctuation and underscores
    squashed = {_norm(c).replace("_", ""): c for c in df.columns}
    rename = {}
    for canon, aliases in _ALIASES.items():
        for a in aliases:
            src = squashed.get(a.replace("_", ""))
            if src is not None and src not in rename:
                rename[src] = canon
                break
    return rename


def normalise_target(series: pd.Series) -> pd.Series:
    def conv(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip().lower().replace("_", " ").replace("-", " ")
        if s in {"pass", "passed", "1", "yes", "true"}:
            return NEGATIVE_CLASS
        if s in {"at risk", "atrisk", "fail", "failed", "risk", "0", "no", "false"}:
            return POSITIVE_CLASS
        return np.nan
    return series.map(conv)


def _normalise_categories(df: pd.DataFrame) -> pd.DataFrame:
    for col, spec in CATEGORICAL_FEATURES.items():
        if col not in df:
            continue
        lookup = {c.lower(): c for c in spec["categories"]}
        lookup.update({"medium": "Moderate", "mid": "Middle", "none": "No Activity", "no": "No Activity",
                       "nil": "No Activity"})
        df[col] = df[col].map(lambda v: lookup.get(str(v).strip().lower(), np.nan) if pd.notna(v) else np.nan)
    return df


# ---------------------------------------------------------------- profiles
def map_canonical(df: pd.DataFrame, source_name: str = "upload", **_) -> tuple[pd.DataFrame, dict]:
    rename = _canonical_rename(df)
    out = df.rename(columns=rename)
    keep = [c for c in [ENTITY_ID, "student_name", *FEATURES, TARGET] if c in out.columns]
    out = out[keep].copy()
    for f in FEATURES:
        if f not in out:
            out[f] = np.nan
    if ENTITY_ID not in out:
        out[ENTITY_ID] = [f"{source_name.upper()}-{i + 1:05d}" for i in range(len(out))]
    out[ENTITY_ID] = out[ENTITY_ID].astype(str)
    if TARGET in out:
        out[TARGET] = normalise_target(out[TARGET])
    out = _normalise_categories(out)
    unavailable = [f for f in FEATURES if out[f].isna().all()]
    info = {
        "profile": "canonical",
        "column_mapping": {v: k for k, v in rename.items()},
        "unavailable_features": unavailable,
        "assumptions": [],
        "has_target": bool(TARGET in out and out[TARGET].notna().any()),
    }
    return out, info


UCI_STUDYTIME_HOURS = {1: 1.0, 2: 3.5, 3: 7.5, 4: 12.0}  # midpoints of the UCI weekly bands


def map_uci(df: pd.DataFrame, source_name: str = "uci", assumed_school_days: int = 180, **_) -> tuple[pd.DataFrame, dict]:
    """UCI Student Performance (Cortez & Silva, 2008; CC BY 4.0)."""
    df = df.copy()
    for c in ("G1", "G2", "G3", "absences", "studytime"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    out = pd.DataFrame()
    out[ENTITY_ID] = [f"{source_name.upper()}-{i + 1:04d}" for i in range(len(df))]
    out["study_hours_per_week"] = df["studytime"].map(UCI_STUDYTIME_HOURS)
    out["attendance_pct"] = (100 * (1 - df["absences"] / assumed_school_days)).clip(0, 100).round(1)
    out["previous_marks"] = (df["G1"] * 5).round(1)
    out["assignments_completed_pct"] = np.nan
    out["sleep_hours_per_day"] = np.nan
    out["extracurricular_level"] = df["activities"].map({"yes": "Moderate", "no": "No Activity"})
    out["family_income_category"] = np.nan
    out[TARGET] = np.where(df["G3"] >= 10, NEGATIVE_CLASS, POSITIVE_CLASS)
    # pseudo identity used for group-aware splitting (same student can appear in both
    # the Maths and Portuguese files - see the dataset's student-merge.R)
    ident_cols = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
                  "Mjob", "Fjob", "reason", "nursery", "internet"]
    out["group_key"] = df[ident_cols].astype(str).agg("|".join, axis=1).values
    info = {
        "profile": "uci_student_performance",
        "column_mapping": {
            "study_hours_per_week": "studytime (band 1-4 -> band midpoint hours: 1, 3.5, 7.5, 12)",
            "attendance_pct": f"absences (100 * (1 - absences / {assumed_school_days}), estimated)",
            "previous_marks": "G1 (first-period grade 0-20, x5 -> percentage)",
            "extracurricular_level": "activities (yes -> Moderate, no -> No Activity; approximation)",
            "result": "G3 (final grade >= 10 -> Pass, otherwise At Risk)",
        },
        "unavailable_features": ["assignments_completed_pct", "sleep_hours_per_day", "family_income_category"],
        "assumptions": [
            "Attendance is estimated from the absence count assuming "
            f"{assumed_school_days} school days; the source does not record attendance %.",
            "Study hours use the midpoint of UCI's weekly study-time bands.",
            "Extracurricular level is binary in the source (yes/no).",
            "G2 and G3 are never used as inputs (G3 defines the target, G2 is near-final).",
        ],
        "has_target": True,
    }
    return out, info


def detect_profile(df: pd.DataFrame) -> str:
    cols = set(df.columns)
    if {"studytime", "absences", "G1", "G3", "activities"} <= cols:
        return "uci_student_performance"
    return "canonical"


PROFILES = {"canonical": map_canonical, "uci_student_performance": map_uci}


def map_dataset(df: pd.DataFrame, profile: str = "auto", **kwargs) -> tuple[pd.DataFrame, dict]:
    profile = detect_profile(df) if profile == "auto" else profile
    return PROFILES[profile](df, **kwargs)


def read_any_csv(path) -> pd.DataFrame:
    """Read a CSV that may be comma- or semicolon-separated."""
    # keep_default_na=False: a literal "None" (e.g. no extracurricular activity) must stay a value
    return pd.read_csv(path, sep=None, engine="python", keep_default_na=False,
                       na_values=["", "NA", "N/A", "NaN", "nan", "null", "NULL", "#N/A", "?"])
