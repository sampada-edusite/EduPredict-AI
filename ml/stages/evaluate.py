"""Stage 6 - Model evaluation on the held-out TEST split (never used for training or selection)."""
from __future__ import annotations

import json

import joblib
import mlflow
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from ml import config, mlflow_utils
from ml.data_access import load_split
from ml.pipeline_status import track_stage
from ml.schema import FEATURE_LABELS, NEGATIVE_CLASS, POSITIVE_CLASS, TARGET


def metrics_for(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "brier_score": float(brier_score_loss(y_true, proba)),
        "confusion_matrix": {
            "labels": [NEGATIVE_CLASS, POSITIVE_CLASS],
            "matrix": cm.tolist(),  # rows = actual, columns = predicted
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        },
    }


def main() -> None:
    with track_stage("evaluate") as log:
        params = config.load_params()
        meta = json.loads(config.METADATA_FILE.read_text(encoding="utf-8"))
        features = meta["features_used"]
        test, _ = load_split("test", log)
        X, y = test[features], (test[TARGET] == POSITIVE_CLASS).astype(int).values

        model = joblib.load(config.MODEL_FILE)
        proba = model.predict_proba(X)[:, 1]
        threshold = float(meta["decision_threshold"])
        final = metrics_for(y, proba, threshold)
        final["decision_threshold"] = threshold
        final["classification_report"] = classification_report(
            y, (proba >= threshold).astype(int), target_names=[NEGATIVE_CLASS, POSITIVE_CLASS], output_dict=True,
            zero_division=0)
        # same model at the default 0.5 cut-off, so the effect of threshold tuning is visible
        final["at_default_threshold_0_5"] = {k: v for k, v in metrics_for(y, proba, 0.5).items()
                                             if k != "confusion_matrix"}
        final["test_rows"] = int(len(test))
        final["test_class_distribution"] = test[TARGET].value_counts().to_dict()
        majority = max(final["test_class_distribution"].values()) / len(test)
        final["baseline_majority_class_accuracy"] = float(majority)
        log.info("Decision threshold (tuned on training out-of-fold predictions): %.2f", threshold)
        log.info("Final calibrated model (%s) on test: acc=%.3f prec=%.3f rec=%.3f f1=%.3f auc=%.3f brier=%.3f",
                 meta["model_name"], final["accuracy"], final["precision"], final["recall"], final["f1"],
                 final["roc_auc"], final["brier_score"])
        log.info("Majority-class baseline accuracy: %.3f", majority)

        # every candidate on the same test split - for comparison only (selection used CV)
        comparison = {}
        for key, res in meta["cv_results"].items():
            cand = joblib.load(config.CANDIDATES_DIR / f"{key}.joblib")
            m = metrics_for(y, cand.predict_proba(X)[:, 1])
            comparison[key] = {"display_name": res["display_name"], "cv": res["cv"],
                               "test": {k: v for k, v in m.items() if k != "confusion_matrix"},
                               "confusion_matrix": m["confusion_matrix"], "mlflow_run_id": res["mlflow_run_id"],
                               "selected": key == meta["model_key"]}
            log.info("  %-22s test f1=%.3f acc=%.3f (uncalibrated)", res["display_name"], m["f1"], m["accuracy"])

        imp = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=15,
                                     random_state=params["split"]["random_state"], n_jobs=-1)
        importance = sorted(
            [{"feature": f, "label": FEATURE_LABELS[f], "importance": float(imp.importances_mean[i]),
              "std": float(imp.importances_std[i])} for i, f in enumerate(features)],
            key=lambda d: d["importance"], reverse=True)
        log.info("Permutation importance (ROC-AUC drop): %s",
                 {d["feature"]: round(d["importance"], 4) for d in importance})

        # calibration curve data for the dashboard
        bins = np.linspace(0, 1, 6)
        idx = np.clip(np.digitize(proba, bins) - 1, 0, 4)
        calibration = [{"bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}", "mean_predicted": float(proba[idx == b].mean()),
                        "observed_rate": float(y[idx == b].mean()), "count": int((idx == b).sum())}
                       for b in range(5) if (idx == b).any()]

        summary = {k: final[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "brier_score")}
        config.METRICS_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
        report = {"model_name": meta["model_name"], "final_model": final, "candidates": comparison,
                  "candidates_note": "candidates are compared uncalibrated at a 0.5 cut-off on the test split, "
                                     "for information only; selection used cross-validation on the training split",
                  "selection_metric": meta.get("selection_metric"), "cv_scheme": meta.get("cv_scheme"),
                  "feature_importance": importance, "importance_method": "permutation importance on test split "
                  "(mean drop in ROC-AUC over 15 shuffles)", "calibration_curve": calibration}
        config.EVALUATION_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")

        mlflow_utils.setup()
        with mlflow.start_run(run_id=meta["mlflow"]["parent_run_id"]):
            mlflow.log_metrics({f"test_{k}": v for k, v in summary.items()})
            mlflow.log_artifact(str(config.EVALUATION_REPORT), artifact_path="evaluation")
            mlflow.log_artifact(str(config.METADATA_FILE), artifact_path="model_metadata")
        for key, c in comparison.items():
            with mlflow.start_run(run_id=c["mlflow_run_id"]):
                mlflow.log_metrics({f"test_{k}": v for k, v in c["test"].items()})


if __name__ == "__main__":
    main()
