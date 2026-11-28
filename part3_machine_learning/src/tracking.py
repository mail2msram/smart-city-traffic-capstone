"""MLflow experiment tracking helpers (Task 4 advanced technique + Task 6.2).

Tracking store : part3_machine_learning/mlflow/mlflow.db   (SQLite, includes the model registry)
Artifact store : part3_machine_learning/mlflow/artifacts/  (models, figures, metrics files)

Browse the runs with:
    mlflow ui --backend-store-uri sqlite:///part3_machine_learning/mlflow/mlflow.db
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager

from common import MLFLOW_DIR, Part3Error, rel

logger = logging.getLogger(__name__)

TRACKING_URI = f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (MLFLOW_DIR / "artifacts").resolve().as_uri()


def _mlflow():
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow  # imported lazily: only the scripts that track experiments need it
    mlflow.set_tracking_uri(TRACKING_URI)
    return mlflow


def get_experiment(name: str) -> str:
    mlflow = _mlflow()
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        exp_id = mlflow.create_experiment(name, artifact_location=f"{ARTIFACT_ROOT}/{name}")
        logger.info("Created MLflow experiment '%s' (id %s) in %s", name, exp_id, rel(MLFLOW_DIR))
        return exp_id
    return exp.experiment_id


@contextmanager
def run(experiment: str, run_name: str, tags: dict | None = None):
    mlflow = _mlflow()
    exp_id = get_experiment(experiment)
    with mlflow.start_run(experiment_id=exp_id, run_name=run_name, tags=tags or {}) as active:
        logger.info("MLflow run started: experiment=%s run=%s id=%s", experiment, run_name,
                    active.info.run_id)
        yield mlflow
    logger.info("MLflow run finished: %s", run_name)


def log_sklearn_model(mlflow, model, registered_name: str, input_example=None) -> str | None:
    """Log the fitted pipeline and register a new version in the model registry."""
    from mlflow.exceptions import MlflowException

    # MLflow 3 serialises sklearn models with skops and only loads reviewed types.
    # These models are trained in this script, so their tree predictor type is trusted.
    trusted = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]
    try:
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=registered_name,
                                        input_example=input_example, skops_trusted_types=trusted)
    except MlflowException as exc:
        raise Part3Error(f"MLflow could not log model {registered_name}: {exc.message[:300]}") from exc
    version = getattr(info, "registered_model_version", None)
    logger.info("Registered %s version %s in the MLflow model registry", registered_name, version)
    return version
