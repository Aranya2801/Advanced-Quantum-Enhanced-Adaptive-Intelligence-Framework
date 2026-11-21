"""Pipeline step 7: evidence-based retraining decision + candidate training.

Policy: new data -> quality validation -> drift detection -> performance
evaluation -> retrain candidate ONLY if evidence supports it -> evaluate ->
compare against production -> promote only if it wins (see mlops/registry.py
`promote`, which enforces the "never deploy a worse model" rule).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd

from aqiaf.config.settings import SETTINGS
from aqiaf.data.validate import detect_drift, validate_quality
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.forecasting.models import train_production_model
from aqiaf.mlops.registry import get_production_model_path, promote, register_model
from aqiaf.models.adaptive_engine import decide_retraining
from aqiaf.monitoring.monitor import compute_recent_mape
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.retrain")


def main():
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    feat = build_feature_frame(df)
    cols = feature_columns(feat)

    quality = validate_quality(df)
    mid = len(df) // 2
    drift = detect_drift(df["load_kw"].iloc[:mid], df["load_kw"].iloc[mid:])

    model_path = get_production_model_path("forecast_xgboost")
    if not model_path:
        logger.info("No production model yet — nothing to compare against, skipping retrain gate.")
        return

    model = joblib.load(model_path)
    recent = feat.tail(300)
    y_pred = model.predict(recent[cols].to_numpy())
    recent_mape = compute_recent_mape(recent["load_kw"].to_numpy(), y_pred)

    should_retrain = decide_retraining(drift["severity"], recent_mape, reference_mape=10.0)
    logger.info(
        "Retrain decision: %s (drift=%s, recent_mape=%.2f%%, quality=%.3f)",
        should_retrain,
        drift["severity"],
        recent_mape,
        quality.quality_score,
    )
    if not should_retrain:
        return

    candidate = train_production_model(feat[cols], feat["load_kw"], seed=SETTINGS.random_seed)
    register_model(
        candidate,
        name="forecast_xgboost",
        version="2",
        metrics={"mae": float(recent_mape)},
        stage="development",
    )
    promote("forecast_xgboost", "2", "production", comparison_metric="mae")


if __name__ == "__main__":
    main()
