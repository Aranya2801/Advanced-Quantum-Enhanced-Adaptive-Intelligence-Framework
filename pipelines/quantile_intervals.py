"""Pipeline: train XGBoost quantile-regression models (0.05/0.5/0.95) and
evaluate real empirical interval coverage on a held-out tail, as a measured
alternative to the Gaussian-residual approximation used by the API/daily
report for speed. Both are documented; neither is hidden."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from aqiaf.config.settings import SETTINGS
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.forecasting.quantile_intervals import evaluate_interval_coverage, train_quantile_models
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.quantile_intervals")


def main(holdout_frac: float = 0.15):
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    feat = build_feature_frame(df)
    cols = feature_columns(feat)

    n = len(feat)
    split = int(n * (1 - holdout_frac))
    X_train, X_test = feat[cols].iloc[:split].to_numpy(), feat[cols].iloc[split:].to_numpy()
    y_train, y_test = (
        feat["load_kw"].iloc[:split].to_numpy(),
        feat["load_kw"].iloc[split:].to_numpy(),
    )

    t0 = time.perf_counter()
    qm = train_quantile_models(X_train, y_train, seed=SETTINGS.random_seed)
    train_s = time.perf_counter() - t0

    result = evaluate_interval_coverage(qm, X_test, y_test)
    result["train_seconds"] = round(train_s, 2)

    out_path = SETTINGS.paths.experiments / "quantile_interval_coverage.json"
    out_path.write_text(json.dumps(result, indent=2))
    logger.info(
        "Quantile intervals: target=%.0f%% empirical=%.2f%% mean_width=%.2fkW (trained in %.1fs)",
        result["target_coverage"] * 100,
        result["empirical_coverage"] * 100,
        result["mean_interval_width_kw"],
        train_s,
    )
    return result


if __name__ == "__main__":
    main()
