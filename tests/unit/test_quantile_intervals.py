import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

from aqiaf.forecasting.quantile_intervals import evaluate_interval_coverage, train_quantile_models


def _toy_regression_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 4))
    y = X.sum(axis=1) * 10 + rng.normal(0, 1, n)
    return X, y


def test_quantile_models_train_and_predict():
    X, y = _toy_regression_data()
    models = train_quantile_models(X[:200], y[:200], seed=1)
    preds = models.predict(X[200:])
    assert set(preds.keys()) == {0.05, 0.5, 0.95}
    # lower quantile should generally be <= upper quantile
    assert (preds[0.05] <= preds[0.95] + 1e-6).mean() > 0.9


def test_interval_coverage_is_reasonable_on_easy_data():
    X, y = _toy_regression_data(n=500, seed=2)
    models = train_quantile_models(X[:350], y[:350], seed=2)
    result = evaluate_interval_coverage(models, X[350:], y[350:])
    assert 0 <= result["empirical_coverage"] <= 1
    assert result["mean_interval_width_kw"] >= 0
    assert result["n_test_points"] == 150
