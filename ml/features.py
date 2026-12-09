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


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds engineered features computed only from the row itself (no target information).

    * effective_study_hours = study_hours_per_week * attendance_pct / 100
    * low_attendance_flag   = 1 if attendance_pct < 75
    * engagement_index      = mean(attendance_pct, assignments_completed_pct)
    Each feature is created only when all of its inputs are among ``base_features``.
    """

    def __init__(self, base_features: list[str] | None = None):
        self.base_features = base_features

    def fit(self, X, y=None):
        base = set(self.base_features or X.columns)
        self.engineered_ = []
        if {"study_hours_per_week", "attendance_pct"} <= base:
            self.engineered_.append("effective_study_hours")
        if "attendance_pct" in base:
            self.engineered_.append("low_attendance_flag")
        if {"attendance_pct", "assignments_completed_pct"} <= base:
            self.engineered_.append("engagement_index")
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        if "effective_study_hours" in self.engineered_:
            X["effective_study_hours"] = X["study_hours_per_week"] * X["attendance_pct"] / 100.0
        if "low_attendance_flag" in self.engineered_:
            X["low_attendance_flag"] = np.where(X["attendance_pct"].isna(), np.nan,
                                                (X["attendance_pct"] < 75).astype(float))
        if "engagement_index" in self.engineered_:
            X["engagement_index"] = X[["attendance_pct", "assignments_completed_pct"]].mean(axis=1)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(input_features or []) + self.engineered_)


def engineered_names(features: list[str]) -> list[str]:
    return FeatureEngineer(features).fit(pd.DataFrame(columns=features)).engineered_


def build_preprocessor(features: list[str], scale: bool) -> Pipeline:
    numeric = [f for f in features if f in NUMERIC_FEATURES] + engineered_names(features)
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
        ("engineer", FeatureEngineer(features)),
        ("columns", ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)),
    ])
