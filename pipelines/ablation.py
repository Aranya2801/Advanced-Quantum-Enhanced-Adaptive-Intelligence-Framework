"""Ablation study: measures whether each added component of the forecasting
pipeline actually improves accuracy, rather than assuming more complexity is
automatically better. Every row is a real, trained-and-evaluated model.

Stages:
  1. baseline_naive_calendar_only  — linear regression, calendar features only
  2. plus_lag_rolling_features     — linear regression, + lag/rolling/exogenous features
  3. plus_ensemble                 — random forest on full feature set
  4. plus_gradient_boosting        — XGBoost on full feature set (production model)
  5. plus_neural_net               — MLPRegressor on full feature set (scaled)

All evaluated on the SAME walk-forward test folds so the comparison isolates
the effect of each addition.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from aqiaf.config.settings import SETTINGS
from aqiaf.features.engineer import add_calendar_features, build_feature_frame, feature_columns
from aqiaf.forecasting.models import _mape, walk_forward_splits
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.ablation")


def main():
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")

    # Stage 1: calendar features only
    calendar_only = add_calendar_features(df).dropna().reset_index(drop=True)
    calendar_cols = [
        c
        for c in calendar_only.columns
        if c not in ("load_kw", "timestamp", "is_anomaly", "anomaly_type")
    ]

    # Stages 2-5: full feature set (lag/rolling/exogenous + calendar)
    full = build_feature_frame(df)
    full_cols = feature_columns(full)

    results = []

    def _evaluate(name, X: pd.DataFrame, y: pd.Series, model_factory, scale=False, n_folds=4):
        X_arr, y_arr = X.to_numpy(), y.to_numpy()
        fold_metrics = []
        for train_idx, test_idx in walk_forward_splits(len(X), n_folds=n_folds):
            Xtr, Xte = X_arr[train_idx], X_arr[test_idx]
            if scale:
                scaler = StandardScaler()
                Xtr, Xte = scaler.fit_transform(Xtr), scaler.transform(Xte)
            model = model_factory()
            t0 = time.perf_counter()
            model.fit(Xtr, y_arr[train_idx])
            train_s = time.perf_counter() - t0
            preds = model.predict(Xte)
            y_true = y_arr[test_idx]
            fold_metrics.append(
                {
                    "mae": mean_absolute_error(y_true, preds),
                    "rmse": np.sqrt(mean_squared_error(y_true, preds)),
                    "mape": _mape(y_true, preds),
                    "train_seconds": train_s,
                }
            )
        avg = pd.DataFrame(fold_metrics).mean().to_dict()
        avg["stage"] = name
        avg["n_features"] = X.shape[1]
        results.append(avg)
        logger.info("Ablation stage '%s': MAE=%.3f MAPE=%.2f%%", name, avg["mae"], avg["mape"])

    _evaluate(
        "1_baseline_calendar_only_linear",
        calendar_only[calendar_cols],
        calendar_only["load_kw"],
        lambda: LinearRegression(),
    )
    _evaluate(
        "2_plus_lag_rolling_features_linear",
        full[full_cols],
        full["load_kw"],
        lambda: LinearRegression(),
    )
    _evaluate(
        "3_plus_ensemble_random_forest",
        full[full_cols],
        full["load_kw"],
        lambda: RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=SETTINGS.random_seed, n_jobs=-1
        ),
    )
    _evaluate(
        "4_plus_gradient_boosting_xgboost",
        full[full_cols],
        full["load_kw"],
        lambda: xgb.XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SETTINGS.random_seed,
            n_jobs=-1,
        ),
    )
    _evaluate(
        "5_plus_neural_net_mlp",
        full[full_cols],
        full["load_kw"],
        lambda: MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=400,
            early_stopping=True,
            random_state=SETTINGS.random_seed,
        ),
        scale=True,
    )

    out = pd.DataFrame(results)[["stage", "n_features", "mae", "rmse", "mape", "train_seconds"]]
    out_path = SETTINGS.paths.experiments / "ablation_study.json"
    out.to_json(out_path, orient="records", indent=2)
    logger.info("Ablation study written to %s\n%s", out_path, out.to_string())
    return out


if __name__ == "__main__":
    main()
