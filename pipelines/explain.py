"""Generate explainability artifacts (global feature importance + a few
local explanations) from the production forecasting model using SHAP."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from aqiaf.config.settings import SETTINGS
from aqiaf.explainability.shap_explain import (
    compute_shap_values,
    explain_single_prediction,
    global_feature_importance,
)
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.mlops.registry import get_production_model_path
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.explain")


def main():
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    feat = build_feature_frame(df)
    cols = feature_columns(feat)

    model_path = get_production_model_path("forecast_xgboost")
    if not model_path:
        logger.warning("No production model — run pipelines/train.py + evaluate.py first.")
        return
    model = joblib.load(model_path)

    explainer, shap_values, X_sample = compute_shap_values(model, feat[cols], sample_size=1500)
    importance = global_feature_importance(shap_values, cols)

    out_dir = SETTINGS.paths.experiments
    importance.to_json(out_dir / "shap_global_importance.json", orient="records", indent=2)

    fig, ax = plt.subplots(figsize=(7, 6))
    top = importance.head(15)
    ax.barh(top["feature"][::-1], top["mean_abs_shap"][::-1])
    ax.set_title("Top 15 features by mean |SHAP value| — forecast_xgboost")
    fig.tight_layout()
    fig.savefig(SETTINGS.paths.figures / "11_shap_global_importance.png", bbox_inches="tight")
    plt.close(fig)

    # one local explanation for the most recent point
    local = explain_single_prediction(explainer, feat[cols].tail(1), top_k=5)
    (out_dir / "shap_local_explanation_latest.json").write_text(json.dumps(local, indent=2))

    logger.info("Top global drivers: %s", importance.head(5)["feature"].tolist())
    logger.info("Explainability artifacts written to %s", out_dir)
    return importance, local


if __name__ == "__main__":
    main()
