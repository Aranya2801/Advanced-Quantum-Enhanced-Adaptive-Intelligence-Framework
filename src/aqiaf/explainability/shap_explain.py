"""Explainability layer built on SHAP (TreeExplainer for the XGBoost forecaster).

Provides both global (feature importance across the dataset) and local
(single-prediction) explanations, and a plain-language summary generator
for the daily intelligence report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)


def compute_shap_values(model, X: pd.DataFrame, sample_size: int = 1000, seed: int = 42):
    if len(X) > sample_size:
        X_sample = X.sample(sample_size, random_state=seed)
    else:
        X_sample = X
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)
    return explainer, shap_values, X_sample


def global_feature_importance(shap_values, feature_names: list[str]) -> pd.DataFrame:
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def explain_single_prediction(explainer, x_row: pd.DataFrame, top_k: int = 5) -> dict:
    sv = explainer(x_row)
    values = sv.values[0]
    base_value = float(sv.base_values[0])
    contributions = sorted(
        zip(x_row.columns, values, strict=False), key=lambda t: abs(t[1]), reverse=True
    )[:top_k]
    prediction = base_value + float(values.sum())
    return {
        "prediction": round(prediction, 3),
        "base_value": round(base_value, 3),
        "top_contributors": [
            {"feature": f, "shap_value": round(float(v), 4)} for f, v in contributions
        ],
    }
