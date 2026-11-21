"""Real prediction intervals via XGBoost quantile regression, replacing the
Gaussian-residual approximation used elsewhere as a fallback.

Trains three XGBoost models at quantiles 0.05, 0.5, 0.95 (pinball/quantile
loss, natively supported by XGBoost >= 2.0's `reg:quantileerror` objective)
on the same feature set as the point forecaster. The resulting 90% interval
is evaluated for real empirical coverage against held-out data — i.e. we
check whether ~90% of actual values actually fall inside the predicted
interval, rather than assuming a Gaussian shape gives correct coverage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xgboost as xgb

from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)

QUANTILES = [0.05, 0.5, 0.95]


@dataclass
class QuantileModels:
    models: dict  # quantile -> fitted XGBRegressor

    def predict(self, X: np.ndarray) -> dict:
        return {q: m.predict(X) for q, m in self.models.items()}


def train_quantile_models(X: np.ndarray, y: np.ndarray, seed: int = 42) -> QuantileModels:
    models = {}
    for q in QUANTILES:
        model = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X, y)
        models[q] = model
    return QuantileModels(models=models)


def evaluate_interval_coverage(
    quantile_models: QuantileModels, X_test: np.ndarray, y_test: np.ndarray
) -> dict:
    preds = quantile_models.predict(X_test)
    lower, median, upper = preds[0.05], preds[0.5], preds[0.95]

    inside = (y_test >= lower) & (y_test <= upper)
    empirical_coverage = float(np.mean(inside))
    mean_width = float(np.mean(upper - lower))
    median_mae = float(np.mean(np.abs(y_test - median)))

    return {
        "target_coverage": 0.90,
        "empirical_coverage": round(empirical_coverage, 4),
        "mean_interval_width_kw": round(mean_width, 3),
        "median_forecast_mae_kw": round(median_mae, 3),
        "n_test_points": len(y_test),
    }
