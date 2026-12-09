"""Canonical student-feature schema shared by the pipeline, the API and the feature store.

Every dataset is mapped onto this schema (see ``ml.mapping``) before it is used.
"""
from __future__ import annotations

ENTITY_ID = "student_id"
TARGET = "result"
POSITIVE_CLASS = "At Risk"  # the class we want to detect early
NEGATIVE_CLASS = "Pass"
CLASSES = [NEGATIVE_CLASS, POSITIVE_CLASS]

NUMERIC_FEATURES: dict[str, dict] = {
    "study_hours_per_week": {"label": "Study Hours Per Week", "min": 0, "max": 80, "unit": "h/week"},
    "attendance_pct": {"label": "Attendance Percentage", "min": 0, "max": 100, "unit": "%"},
    "previous_marks": {"label": "Previous Marks", "min": 0, "max": 100, "unit": "%"},
    "assignments_completed_pct": {"label": "Assignments Completed Percentage", "min": 0, "max": 100, "unit": "%"},
    "sleep_hours_per_day": {"label": "Sleep Hours Per Day", "min": 0, "max": 24, "unit": "h/day"},
}

CATEGORICAL_FEATURES: dict[str, dict] = {
    "extracurricular_level": {
        "label": "Extracurricular Activity Level",
        "categories": ["No Activity", "Low", "Moderate", "High"],
    },
    "family_income_category": {
        "label": "Family Income Category",
        "categories": ["Low", "Middle", "High"],
    },
}

FEATURES: list[str] = list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)

FEATURE_LABELS: dict[str, str] = {
    **{k: v["label"] for k, v in NUMERIC_FEATURES.items()},
    **{k: v["label"] for k, v in CATEGORICAL_FEATURES.items()},
}

# Columns produced inside the model pipeline by ml.features.FeatureEngineer
ENGINEERED_FEATURE_LABELS: dict[str, str] = {
    "effective_study_hours": "Effective Study Hours (study hours x attendance)",
    "low_attendance_flag": "Low Attendance (< 75%)",
    "engagement_index": "Engagement Index (attendance & assignments)",
}
