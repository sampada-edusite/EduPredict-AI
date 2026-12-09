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
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ml import config, mlflow_utils
from ml.data_access import load_split
from ml.features import build_preprocessor, engineered_names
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


def cv_splits(X: pd.DataFrame, y: np.ndarray, groups, folds: int, seed: int) -> list:
    if groups is not None:
        return list(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y, groups))
    return list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y))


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
        metric = params["training"]["selection_metric"]

        train, data_source = load_split("train", log)
        features = [f for f in FEATURES if train[f].notna().any()]
        unavailable = [f for f in FEATURES if f not in features]
        log.info("Features used: %s", features)
        log.info("Features unavailable in training data (not used): %s", unavailable)

        X = train[features]
        y = (train[TARGET] == POSITIVE_CLASS).astype(int).values
        groups = train["group_key"].values if "group_key" in train and train["group_key"].notna().all() else None
        splits = cv_splits(X, y, groups, folds, seed)

        exp_name = mlflow_utils.setup()
        ingest_info = json.loads((config.REPORTS_DIR / "ingest_report.json").read_text(encoding="utf-8"))
        results = {}
        with mlflow.start_run(run_name=f"training-{datetime.now():%Y%m%d-%H%M%S}") as parent:
            mlflow.set_tags({"stage": "training", "data_source": ingest_info.get("dataset", ""),
                             "feature_source": data_source})
            mlflow.log_params({"cv_folds": folds, "selection_metric": metric, "random_state": seed,
                               "n_train_rows": len(train), "features": ",".join(features),
                               "data_source": params["data"]["source"]})
            for key in params["training"]["models"]:
                spec = candidates(seed)[key]
                pipe = Pipeline([("prep", build_preprocessor(features, spec["scale"])), ("clf", spec["estimator"])])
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
            final = CalibratedClassifierCV(clone(best_pipe), method=method, cv=splits)
            final.fit(X, y)
            joblib.dump(final, config.MODEL_FILE)
            mlflow.set_tags({"best_model": results[best_key]["display_name"]})
            mlflow.log_metric(f"best_cv_{metric}", results[best_key]["cv"][metric]["mean"])
            parent_id = parent.info.run_id

        metadata = {
            "model_name": results[best_key]["display_name"],
            "model_key": best_key,
            "best_params": results[best_key]["best_params"],
            "calibration": f"CalibratedClassifierCV(method='{method}', {folds}-fold)",
            "classes": CLASSES,
            "positive_class": POSITIVE_CLASS,
            "decision_threshold": 0.5,
            "features_used": features,
            "features_unavailable": unavailable,
            "engineered_features": engineered_names(features),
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
                                                      "candidates": results}, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
