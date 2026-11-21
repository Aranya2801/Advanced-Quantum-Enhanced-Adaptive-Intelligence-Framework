"""Pipeline step 6: monitoring snapshot for data/model/system health."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd

from aqiaf.config.settings import SETTINGS
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.mlops.registry import get_production_model_path
from aqiaf.monitoring.monitor import build_snapshot
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.monitor")


def main():
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    feat = build_feature_frame(df)
    cols = feature_columns(feat)

    model_path = get_production_model_path("forecast_xgboost")
    if not model_path:
        logger.warning(
            "No production model yet — run pipelines/train.py and pipelines/evaluate.py first."
        )
        return
    model = joblib.load(model_path)

    mid = len(df) // 2
    reference_df, current_df = df.iloc[:mid], df.iloc[mid:]

    recent = feat.tail(200)
    X_recent, y_recent = recent[cols], recent["load_kw"].to_numpy()
    y_pred_recent = model.predict(X_recent.to_numpy())

    snapshot = build_snapshot(reference_df, current_df, model, X_recent, y_recent, y_pred_recent)

    out_path = SETTINGS.paths.experiments / "monitoring_snapshot.json"
    out_path.write_text(json.dumps(snapshot.__dict__, indent=2, default=str))
    logger.info("Monitoring snapshot written to %s", out_path)
    return snapshot


if __name__ == "__main__":
    main()
