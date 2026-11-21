"""MLflow experiment-tracking wrapper — local file-store backend (no server
required), so the whole MLOps loop runs offline-first as required.
"""

from __future__ import annotations

import subprocess
from contextlib import contextmanager

import mlflow

from aqiaf.config.settings import SETTINGS
from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return "no-git-repo"


@contextmanager
def tracked_run(experiment_name: str, run_name: str, params: dict | None = None):
    mlflow.set_tracking_uri(SETTINGS.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_param("git_commit", _git_commit())
        mlflow.log_param("random_seed", SETTINGS.random_seed)
        if params:
            mlflow.log_params(params)
        logger.info("MLflow run started: %s (experiment=%s)", run.info.run_id, experiment_name)
        yield run
