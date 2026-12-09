"""MLflow helpers (tracking URI, experiment, version-tolerant model logging)."""
from __future__ import annotations

import mlflow

from ml import config


def setup() -> str:
    params = config.load_params()
    mlflow.set_tracking_uri(config.mlflow_tracking_uri())
    name = params["mlflow"]["experiment_name"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(config.ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(name)
    return name


# Types MLflow's skops serializer asks us to trust explicitly.  Every model logged here is
# produced by this pipeline itself (never loaded from an outside source).
TRUSTED_TYPES = [
    "ml.features.FeatureEngineer",
    "numpy.dtype",
    "sklearn.tree._tree.Tree",                          # Decision Tree / Random Forest
    "sklearn.neighbors._kd_tree.KDTree",                # KNN index structures
    "sklearn.neighbors._ball_tree.BallTree",
    "sklearn.metrics._dist_metrics.EuclideanDistance64",
    "sklearn.calibration._CalibratedClassifier",        # probability calibration wrapper
    "sklearn.calibration._SigmoidCalibration",
]


def log_sklearn_model(model, name: str, registered_model_name: str | None = None, input_example=None):
    import inspect

    import mlflow.sklearn
    kwargs = {"registered_model_name": registered_model_name, "input_example": input_example}
    if "skops_trusted_types" in inspect.signature(mlflow.sklearn.log_model).parameters:
        kwargs["skops_trusted_types"] = TRUSTED_TYPES
    try:  # MLflow >= 3
        return mlflow.sklearn.log_model(model, name=name, **kwargs)
    except TypeError:  # MLflow 2.x
        return mlflow.sklearn.log_model(model, artifact_path=name, **kwargs)
