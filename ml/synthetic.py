"""Generator for a SMALL, CLEARLY LABELLED SYNTHETIC development dataset.

These rows are NOT real students.  Every row carries ``data_source = SYNTHETIC`` and
IDs are prefixed ``SYN-``.  The dataset exists so that every field of the canonical
schema (including those missing from the UCI data) can be exercised in development
and tests.  The label is produced by a documented rule with random noise; any model
trained on it only learns that rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.schema import NEGATIVE_CLASS, POSITIVE_CLASS


def generate(n: int = 600, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    study = np.clip(rng.gamma(4.0, 3.0, n), 0, 60).round(1)
    attendance = np.clip(rng.normal(82, 11, n), 30, 100).round(1)
    previous = np.clip(rng.normal(64, 15, n), 5, 100).round(1)
    assignments = np.clip(rng.normal(78, 16, n), 0, 100).round(1)
    sleep = np.clip(rng.normal(7, 1.2, n), 3, 11).round(1)
    extra = rng.choice(["No Activity", "Low", "Moderate", "High"], n, p=[0.25, 0.3, 0.3, 0.15])
    income = rng.choice(["Low", "Middle", "High"], n, p=[0.3, 0.5, 0.2])

    score = (0.35 * previous + 0.25 * attendance + 0.2 * assignments + 0.9 * study
             - 2.0 * np.abs(sleep - 7.5) + rng.normal(0, 6, n))
    result = np.where(score >= np.quantile(score, 0.27), NEGATIVE_CLASS, POSITIVE_CLASS)

    df = pd.DataFrame({
        "student_id": [f"SYN-{i + 1:04d}" for i in range(n)],
        "study_hours_per_week": study,
        "attendance_pct": attendance,
        "previous_marks": previous,
        "assignments_completed_pct": assignments,
        "sleep_hours_per_day": sleep,
        "extracurricular_level": extra,
        "family_income_category": income,
        "result": result,
        "data_source": "SYNTHETIC",
    })
    # sprinkle realistic data-quality problems so cleaning code is exercised
    miss_idx = rng.choice(n, size=max(1, n // 40), replace=False)
    df.loc[miss_idx, "sleep_hours_per_day"] = np.nan
    df = pd.concat([df, df.iloc[: max(1, n // 100)]], ignore_index=True)  # a few duplicates
    return df
