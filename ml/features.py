"""Feature engineering + preprocessing pipeline builders.

All transformations live inside a scikit-learn Pipeline that is fitted on the
training split only and saved with the model, so training and serving apply
identical logic and no statistics leak from the test set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


LOW_ATTENDANCE_CUTOFF = 75.0


def applicable_engineered(base: set) -> list[str]:
    """Engineered features whose inputs are all among the base features."""
    out = []
    if {"study_hours_per_week", "attendance_pct"} <= base:
        out.append("effective_study_hours")
    if "attendance_pct" in base:
        out.append("low_attendance_flag")
    if {"attendance_pct", "assignments_completed_pct"} <= base:
        out.append("engagement_index")
    return out


def supported_engineered(features: list[str], train: pd.DataFrame, min_support: int = 20) -> tuple[list, dict]:
    """Decide (from the TRAINING data) which engineered features can be learned reliably.

    A yes/no flag is only useful when enough training rows fall on each side of it. Example: in the
    UCI data only 2 of 835 students have estimated attendance below 75 %, so a "low attendance" flag
    would be learned from 2 rows and create an artificial jump in the predicted risk at 75 %.
    """
    keep, dropped = [], {}
    for name in applicable_engineered(set(features)):
        if name == "low_attendance_flag":
            att = pd.to_numeric(train["attendance_pct"], errors="coerce").dropna()
            minority = int(min((att < LOW_ATTENDANCE_CUTOFF).sum(), (att >= LOW_ATTENDANCE_CUTOFF).sum()))
            if minority < min_support:
                dropped[name] = (f"only {minority} training rows on the minority side of the "
                                 f"{LOW_ATTENDANCE_CUTOFF:.0f}% cut-off (minimum {min_support})")
                continue
        keep.append(name)
    return keep, dropped


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Clips inputs to the training range, then adds engineered features computed only from the
    row itself (no target information).

    * clipping: every numeric input is limited to the [min, max] seen in the training data, so the
      model never extrapolates to values it has no evidence about (e.g. 20 % attendance when the
      training data only covers 58-100 %). The limits are learned in ``fit`` - on the training split
      only - and saved with the model, so serving applies exactly the same limits.
    * effective_study_hours = study_hours_per_week * attendance_pct / 100
    * low_attendance_flag   = 1 if attendance_pct < 75
    * engagement_index      = mean(attendance_pct, assignments_completed_pct)

    ``engineered`` fixes which engineered columns are produced (decided once from the training data by
    ``supported_engineered``); when None, every applicable one is produced.
    """

    def __init__(self, base_features: list[str] | None = None, engineered: list[str] | None = None,
                 clip: bool = True):
        self.base_features = base_features
        self.engineered = engineered
        self.clip = clip

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        base = set(self.base_features or X.columns)
        applicable = applicable_engineered(base)
        self.engineered_ = applicable if self.engineered is None else [e for e in applicable
                                                                       if e in self.engineered]
        self.clip_min_, self.clip_max_ = {}, {}
        if self.clip:
            for f in base:
                if f in NUMERIC_FEATURES and f in X:
                    col = pd.to_numeric(X[f], errors="coerce")
                    if col.notna().any():
                        self.clip_min_[f], self.clip_max_[f] = float(col.min()), float(col.max())
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        # models saved before clipping existed have no clip_min_ attribute: they keep working unchanged
        for f, lo in getattr(self, "clip_min_", {}).items():
            if f in X:
                X[f] = pd.to_numeric(X[f], errors="coerce").clip(lo, self.clip_max_[f])
        if "effective_study_hours" in self.engineered_:
            X["effective_study_hours"] = X["study_hours_per_week"] * X["attendance_pct"] / 100.0
        if "low_attendance_flag" in self.engineered_:
            X["low_attendance_flag"] = np.where(X["attendance_pct"].isna(), np.nan,
                                                (X["attendance_pct"] < LOW_ATTENDANCE_CUTOFF).astype(float))
        if "engagement_index" in self.engineered_:
            X["engagement_index"] = X[["attendance_pct", "assignments_completed_pct"]].mean(axis=1)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(input_features or []) + self.engineered_)


def engineered_names(features: list[str], engineered: list[str] | None = None) -> list[str]:
    applicable = applicable_engineered(set(features))
    return applicable if engineered is None else [e for e in applicable if e in engineered]


def build_preprocessor(features: list[str], scale: bool, engineered: list[str] | None = None) -> Pipeline:
    engineered = engineered_names(features, engineered)
    numeric = [f for f in features if f in NUMERIC_FEATURES] + engineered
    categorical = [f for f in features if f in CATEGORICAL_FEATURES]

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), numeric)]
    if categorical:
        cats = [CATEGORICAL_FEATURES[c]["categories"] for c in categorical]
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(categories=cats, handle_unknown="ignore", sparse_output=False)),
        ]), categorical))

    return Pipeline([
        ("engineer", FeatureEngineer(features, engineered)),
        ("columns", ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)),
    ])
