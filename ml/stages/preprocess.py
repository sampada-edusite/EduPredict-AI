"""Stage 3 - Preprocessing: cleaning, duplicate removal, outlier inspection, reproducible split.

Imputation, encoding and scaling are deliberately NOT done here: they are part of the
model pipeline and are fitted on the training split only (prevents data leakage).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ml import config
from ml.pipeline_status import track_stage
from ml.schema import CATEGORICAL_FEATURES, ENTITY_ID, FEATURES, NUMERIC_FEATURES, TARGET


def clean(df: pd.DataFrame, log) -> tuple[pd.DataFrame, dict]:
    report: dict = {"rows_in": int(len(df))}

    subset = [c for c in df.columns if c not in (ENTITY_ID, "data_source", "group_key")]
    dup_rows = int(df.duplicated(subset=subset + [ENTITY_ID]).sum())
    df = df.drop_duplicates(subset=subset + [ENTITY_ID]).copy()
    dup_ids = int(df[ENTITY_ID].duplicated().sum())
    df = df.drop_duplicates(subset=[ENTITY_ID], keep="first")
    report["duplicates_removed"] = dup_rows
    report["duplicate_ids_removed"] = dup_ids
    log.info("Removed %d duplicate rows and %d rows with duplicated IDs", dup_rows, dup_ids)

    invalid = {}
    for f, spec in NUMERIC_FEATURES.items():
        vals = pd.to_numeric(df[f], errors="coerce")
        bad = (vals < spec["min"]) | (vals > spec["max"])
        invalid[f] = int(bad.sum())
        df[f] = vals.mask(bad)  # impossible values -> missing, imputed later inside the model pipeline
    for f, spec in CATEGORICAL_FEATURES.items():
        bad = df[f].notna() & ~df[f].isin(spec["categories"])
        invalid[f] = int(bad.sum())
        df[f] = df[f].mask(bad)
    report["invalid_values_set_to_missing"] = invalid

    no_target = int(df[TARGET].isna().sum())
    df = df[df[TARGET].notna()]
    report["rows_without_target_dropped"] = no_target

    report["missing_values"] = {f: int(df[f].isna().sum()) for f in FEATURES}
    report["missing_value_strategy"] = ("numeric: median imputation, categorical: most-frequent imputation; "
                                        "fitted on the training split only inside the model pipeline")

    outliers = {}
    for f in NUMERIC_FEATURES:
        s = df[f].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outliers[f] = {"lower_bound": round(float(lo), 2), "upper_bound": round(float(hi), 2),
                       "n_outliers": int(((s < lo) | (s > hi)).sum()),
                       "min": round(float(s.min()), 2), "max": round(float(s.max()), 2)}
    report["outlier_inspection"] = outliers
    report["outlier_policy"] = ("IQR outliers are reported but kept: they are valid (in-range) values and "
                                "tree models are robust; impossible values were set to missing above")
    report["rows_out"] = int(len(df))
    report["class_distribution"] = df[TARGET].value_counts().to_dict()
    return df, report


def split(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    n_splits = max(2, int(round(1 / test_size)))
    y = df[TARGET].values
    if "group_key" in df and df["group_key"].notna().all():
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, test_idx = next(splitter.split(df, y, groups=df["group_key"]))
        method = f"StratifiedGroupKFold(1 of {n_splits} folds as test; same student never in both sets)"
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, test_idx = next(splitter.split(df, y))
        method = f"StratifiedKFold(1 of {n_splits} folds as test)"
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy(), method


def main() -> None:
    config.ensure_dirs()
    with track_stage("preprocess") as log:
        params = config.load_params()
        df = pd.read_csv(config.INGESTED_FILE)
        df, report = clean(df, log)
        df.to_csv(config.CLEAN_FILE, index=False)

        train, test, method = split(df, params["split"]["test_size"], params["split"]["random_state"])
        if "group_key" in df:
            overlap = set(train["group_key"]) & set(test["group_key"])
            report["group_overlap_train_test"] = len(overlap)
        train.to_csv(config.TRAIN_FILE, index=False)
        test.to_csv(config.TEST_FILE, index=False)
        report.update({
            "split_method": method,
            "random_state": params["split"]["random_state"],
            "train_rows": int(len(train)), "test_rows": int(len(test)),
            "train_class_distribution": train[TARGET].value_counts().to_dict(),
            "test_class_distribution": test[TARGET].value_counts().to_dict(),
        })
        config.PREPROCESS_REPORT.write_text(json.dumps(report, indent=2, default=lambda o: o.item()
                                                       if isinstance(o, np.generic) else str(o)),
                                            encoding="utf-8", newline="\n")
        log.info("Clean rows: %d | train: %d | test: %d | %s", len(df), len(train), len(test), method)
        log.info("Outlier inspection: %s", {k: v["n_outliers"] for k, v in report["outlier_inspection"].items()})


if __name__ == "__main__":
    main()
