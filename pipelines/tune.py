"""Hyperparameter tuning for the production XGBoost forecaster.

Uses RandomizedSearchCV with a time-series-aware cross-validator
(sklearn's TimeSeriesSplit, which — like our own walk-forward splitter —
never trains on future data relative to its validation fold) so tuning
doesn't leak future information into model selection.

This is run once, real, against the actual dataset, and the result is
compared honestly against the untuned default configuration already
benchmarked in pipelines/train.py — if tuning doesn't help, that's reported
too, not hidden.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from aqiaf.config.settings import SETTINGS
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.forecasting.models import _mape
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.tune")

PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 300, 400, 600],
    "max_depth": [3, 4, 5, 6, 8, 10],
    "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1, 0.15],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7],
    "reg_alpha": [0, 0.01, 0.1, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0, 5.0],
}


def main(n_iter: int = 25, cv_splits: int = 4, holdout_frac: float = 0.15):
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    feat = build_feature_frame(df)
    cols = feature_columns(feat)
    X, y = feat[cols].to_numpy(), feat["load_kw"].to_numpy()

    # hold out the final chunk entirely — never touched during search — for
    # an honest final comparison against the untuned model's benchmark numbers
    n_holdout = int(len(X) * holdout_frac)
    X_search, y_search = X[:-n_holdout], y[:-n_holdout]
    X_holdout, y_holdout = X[-n_holdout:], y[-n_holdout:]

    base_model = xgb.XGBRegressor(
        objective="reg:squarederror", random_state=SETTINGS.random_seed, n_jobs=-1
    )
    tscv = TimeSeriesSplit(n_splits=cv_splits)

    logger.info("Starting RandomizedSearchCV: %d candidates x %d folds", n_iter, cv_splits)
    t0 = time.perf_counter()
    search = RandomizedSearchCV(
        base_model,
        PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        cv=tscv,
        scoring="neg_mean_absolute_error",
        random_state=SETTINGS.random_seed,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_search, y_search)
    search_seconds = time.perf_counter() - t0

    tuned_model = search.best_estimator_
    tuned_preds = tuned_model.predict(X_holdout)
    tuned_mae = float(mean_absolute_error(y_holdout, tuned_preds))
    tuned_rmse = float(np.sqrt(mean_squared_error(y_holdout, tuned_preds)))
    tuned_mape = _mape(y_holdout, tuned_preds)

    # untuned default, evaluated on the SAME holdout for a fair comparison
    default_model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SETTINGS.random_seed,
        n_jobs=-1,
        objective="reg:squarederror",
    )
    default_model.fit(X_search, y_search)
    default_preds = default_model.predict(X_holdout)
    default_mae = float(mean_absolute_error(y_holdout, default_preds))
    default_rmse = float(np.sqrt(mean_squared_error(y_holdout, default_preds)))
    default_mape = _mape(y_holdout, default_preds)

    result = {
        "search_seconds": round(search_seconds, 2),
        "n_candidates_evaluated": n_iter,
        "cv_splits": cv_splits,
        "best_params": search.best_params_,
        "holdout_size": n_holdout,
        "tuned": {
            "mae": round(tuned_mae, 4),
            "rmse": round(tuned_rmse, 4),
            "mape": round(tuned_mape, 4),
        },
        "default": {
            "mae": round(default_mae, 4),
            "rmse": round(default_rmse, 4),
            "mape": round(default_mape, 4),
        },
        "improvement_pct_mae": round(100 * (default_mae - tuned_mae) / default_mae, 3),
    }
    out_path = SETTINGS.paths.experiments / "hyperparameter_tuning.json"
    out_path.write_text(json.dumps(result, indent=2))
    logger.info(
        "Tuning done in %.1fs. Holdout MAE — default=%.3f tuned=%.3f (%.2f%% change)",
        search_seconds,
        default_mae,
        tuned_mae,
        result["improvement_pct_mae"],
    )
    return result


if __name__ == "__main__":
    main()
