"""Stage 5 - Model training: compare LR / Decision Tree / Random Forest / KNN with
cross-validation on the TRAINING split only, pick the best, calibrate it, track in MLflow."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ml import config, mlflow_utils
from ml.data_access import load_split
from ml.features import build_preprocessor, engineered_names, supported_engineered
from ml.pipeline_status import track_stage
from ml.schema import CATEGORICAL_FEATURES, CLASSES, FEATURES, NUMERIC_FEATURES, POSITIVE_CLASS, TARGET

SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}


def candidates(seed: int) -> dict:
    return {
        "logistic_regression": {
            "display": "Logistic Regression", "scale": True,
            "estimator": LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed),
            "grid": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        },
        "decision_tree": {
            "display": "Decision Tree", "scale": False,
            "estimator": DecisionTreeClassifier(class_weight="balanced", random_state=seed),
            "grid": {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [1, 5, 15]},
        },
        "random_forest": {
            "display": "Random Forest", "scale": False,
            "estimator": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed,
                                                n_jobs=-1),
            "grid": {"clf__max_depth": [4, 8, None], "clf__min_samples_leaf": [1, 5, 10]},
        },
        "knn": {
            "display": "K-Nearest Neighbors", "scale": True,
            "estimator": KNeighborsClassifier(),
            "grid": {"clf__n_neighbors": [5, 11, 21, 31], "clf__weights": ["uniform", "distance"]},
        },
    }


def cv_splits(X: pd.DataFrame, y: np.ndarray, groups, folds: int, seed: int, repeats: int = 1) -> list:
    """Group-aware stratified k-fold, repeated with different shuffles (seed, seed+1, ...)."""
    splits = []
    for r in range(repeats):
        if groups is not None:
            cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed + r)
            splits += list(cv.split(X, y, groups))
        else:
            splits += list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed + r).split(X, y))
    return splits


THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
_THRESHOLD_SCORERS = {"f1": f1_score, "precision": precision_score, "recall": recall_score,
                      "accuracy": accuracy_score}


def tune_threshold(pipe, X: pd.DataFrame, y: np.ndarray, groups, splits: list, method: str,
                   metric: str, inner_folds: int) -> dict:
    """Choose the Pass / At Risk cut-off from OUT-OF-FOLD predictions on the training split.

    For each outer fold a calibrated copy of the model is fitted on the other folds and predicts the
    held-out fold, so every training row gets a probability from a model that never saw it. The
    cut-off that maximises ``metric`` on those predictions is used. The test split is not touched.
    """
    oof = np.zeros(len(y))
    for tr_idx, va_idx in splits:
        g = groups[tr_idx] if groups is not None else None
        inner = cv_splits(X.iloc[tr_idx], y[tr_idx], g, inner_folds, 0)
        model = CalibratedClassifierCV(clone(pipe), method=method, cv=inner)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
    score = _THRESHOLD_SCORERS[metric]
    scores = np.array([score(y, (oof >= t).astype(int), **({} if metric == "accuracy" else {"zero_division": 0}))
                       for t in THRESHOLD_GRID])
    best = float(THRESHOLD_GRID[int(np.argmax(scores))])

    def at(t):
        pred = (oof >= t).astype(int)
        return {"threshold": t, "accuracy": float(accuracy_score(y, pred)),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0))}
    return {"threshold": best, "metric": metric, "method": "out-of-fold predictions on the training split",
            "oof_at_tuned_threshold": at(best), "oof_at_0_5": at(0.5),
            "curve": [{"threshold": float(t), metric: float(s)} for t, s in zip(THRESHOLD_GRID[::5], scores[::5])]}


def training_stats(df: pd.DataFrame, features: list[str]) -> dict:
    """Reference distribution of the training data (used for drift monitoring)."""
    stats = {}
    for f in features:
        if f in NUMERIC_FEATURES:
            s = df[f].dropna()
            edges = np.unique(np.quantile(s, np.linspace(0, 1, 11)))
            counts, _ = np.histogram(s, bins=edges)
            stats[f] = {"type": "numeric", "mean": float(s.mean()), "std": float(s.std()),
                        "min": float(s.min()), "max": float(s.max()), "median": float(s.median()),
                        "bin_edges": edges.tolist(), "bin_fractions": (counts / counts.sum()).tolist()}
        else:
            vc = df[f].value_counts(normalize=True)
            stats[f] = {"type": "categorical", "fractions": {k: float(v) for k, v in vc.items()}}
    return stats


def main() -> None:
    config.ensure_dirs()
    with track_stage("train") as log:
        params = config.load_params()
        seed = params["split"]["random_state"]
        folds = params["training"]["cv_folds"]
        repeats = int(params["training"].get("cv_repeats", 1))
        metric = params["training"]["selection_metric"]
        threshold_metric = params["training"].get("threshold_metric", "f1")

        train, data_source = load_split("train", log)
        excluded_cfg = (params["training"].get("exclude_features") or {}).get(params["data"]["source"]) or {}
        available = [f for f in FEATURES if train[f].notna().any()]
        unavailable = [f for f in FEATURES if f not in available]
        excluded = {f: excluded_cfg[f] for f in available if f in excluded_cfg}
        features = [f for f in available if f not in excluded]
        engineered, engineered_dropped = supported_engineered(
            features, train, int(params["training"].get("engineered_min_support", 20)))
        log.info("Features used: %s", features)
        log.info("Features unavailable in training data (not used): %s", unavailable)
        for f, why in excluded.items():
            log.info("Feature excluded by params.yaml (training.exclude_features): %s - %s", f, why)
        log.info("Engineered features: %s; not created: %s", engineered, engineered_dropped or "none")

        X = train[features]
        y = (train[TARGET] == POSITIVE_CLASS).astype(int).values
        groups = train["group_key"].values if "group_key" in train and train["group_key"].notna().all() else None
        splits = cv_splits(X, y, groups, folds, seed, repeats)   # model selection: folds x repeats
        base_splits = splits[:folds]                              # calibration + threshold: one k-fold
        log.info("Cross-validation: %d-fold x %d repeats = %d validation folds", folds, repeats, len(splits))

        exp_name = mlflow_utils.setup()
        ingest_info = json.loads((config.REPORTS_DIR / "ingest_report.json").read_text(encoding="utf-8"))
        results = {}
        with mlflow.start_run(run_name=f"training-{datetime.now():%Y%m%d-%H%M%S}") as parent:
            mlflow.set_tags({"stage": "training", "data_source": ingest_info.get("dataset", ""),
                             "feature_source": data_source})
            mlflow.log_params({"cv_folds": folds, "cv_repeats": repeats, "threshold_metric": threshold_metric,
                               "selection_metric": metric, "random_state": seed,
                               "n_train_rows": len(train), "features": ",".join(features),
                               "data_source": params["data"]["source"]})
            for key in params["training"]["models"]:
                spec = candidates(seed)[key]
                pipe = Pipeline([("prep", build_preprocessor(features, spec["scale"], engineered)),
                                 ("clf", spec["estimator"])])
                search = GridSearchCV(pipe, spec["grid"], scoring=SCORING, refit=metric, cv=splits, n_jobs=-1)
                search.fit(X, y)
                i = search.best_index_
                cv = {m: {"mean": float(search.cv_results_[f"mean_test_{m}"][i]),
                          "std": float(search.cv_results_[f"std_test_{m}"][i])} for m in SCORING}
                best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
                joblib.dump(search.best_estimator_, config.CANDIDATES_DIR / f"{key}.joblib")
                with mlflow.start_run(run_name=spec["display"], nested=True) as child:
                    mlflow.set_tags({"model_family": spec["display"], "candidate": key})
                    mlflow.log_params({**best_params, "scaled_features": spec["scale"]})
                    mlflow.log_metrics({f"cv_{m}": v["mean"] for m, v in cv.items()})
                    mlflow.log_metrics({f"cv_{m}_std": v["std"] for m, v in cv.items()})
                    mlflow_utils.log_sklearn_model(search.best_estimator_, "model")
                    run_id = child.info.run_id
                results[key] = {"display_name": spec["display"], "best_params": best_params, "cv": cv,
                                "mlflow_run_id": run_id}
                log.info("%-22s CV %s=%.3f (+/- %.3f) | params %s", spec["display"], metric,
                         cv[metric]["mean"], cv[metric]["std"], best_params)

            best_key = max(results, key=lambda k: results[k]["cv"][metric]["mean"])
            log.info("Selected best model: %s (CV %s = %.3f)", results[best_key]["display_name"], metric,
                     results[best_key]["cv"][metric]["mean"])

            method = params["training"]["calibration_method"]
            best_pipe = joblib.load(config.CANDIDATES_DIR / f"{best_key}.joblib")
            threshold = tune_threshold(best_pipe, X, y, groups, base_splits, method, threshold_metric, folds)
            log.info("Decision threshold tuned on out-of-fold training predictions: %.2f (OOF %s %.3f; "
                     "at 0.50 it would be %.3f)", threshold["threshold"], threshold_metric,
                     threshold["oof_at_tuned_threshold"][threshold_metric],
                     threshold["oof_at_0_5"][threshold_metric])
            final = CalibratedClassifierCV(clone(best_pipe), method=method, cv=base_splits)
            final.fit(X, y)
            joblib.dump(final, config.MODEL_FILE)
            mlflow.set_tags({"best_model": results[best_key]["display_name"]})
            mlflow.log_metric(f"best_cv_{metric}", results[best_key]["cv"][metric]["mean"])
            mlflow.log_metric("decision_threshold", threshold["threshold"])
            mlflow.log_metrics({f"oof_{k}": v for k, v in threshold["oof_at_tuned_threshold"].items()
                                if k != "threshold"})
            parent_id = parent.info.run_id

        metadata = {
            "model_name": results[best_key]["display_name"],
            "model_key": best_key,
            "best_params": results[best_key]["best_params"],
            "calibration": f"CalibratedClassifierCV(method='{method}', {folds}-fold)",
            "classes": CLASSES,
            "positive_class": POSITIVE_CLASS,
            "decision_threshold": threshold["threshold"],
            "threshold_tuning": threshold,
            "cv_scheme": f"{folds}-fold x {repeats} repeats ({'group-aware ' if groups is not None else ''}"
                         f"stratified), training split only",
            "features_used": features,
            "features_unavailable": unavailable,
            "features_excluded": excluded,
            "engineered_features": engineered_names(features, engineered),
            "engineered_features_not_created": engineered_dropped,
            "input_clipping": "numeric inputs are clipped to the min-max range of the training data "
                              "before prediction (no extrapolation)",
            "categorical_levels": {f: CATEGORICAL_FEATURES[f]["categories"] for f in features
                                   if f in CATEGORICAL_FEATURES},
            "selection_metric": f"cv_{metric} (positive class = {POSITIVE_CLASS})",
            "cv_results": results,
            "training_rows": int(len(train)),
            "training_class_distribution": train[TARGET].value_counts().to_dict(),
            "training_feature_stats": training_stats(train, features),
            "data_source": ingest_info.get("dataset"),
            "data_source_key": params["data"]["source"],
            "mapping": {k: ingest_info.get(k) for k in ("profile", "column_mapping", "assumptions")},
            "data_files_md5": ingest_info.get("files"),
            "feature_source": data_source,
            "mlflow": {"experiment": exp_name, "parent_run_id": parent_id,
                       "best_candidate_run_id": results[best_key]["mlflow_run_id"]},
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "random_state": seed,
            "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                            "pandas": pd.__version__, "numpy": np.__version__},
        }
        config.METADATA_FILE.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8", newline="\n")
        config.TRAINING_REPORT.write_text(json.dumps({"selection_metric": metric, "best_model": best_key,
                                                      "cv_scheme": metadata["cv_scheme"],
                                                      "threshold_tuning": threshold,
                                                      "candidates": results}, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
