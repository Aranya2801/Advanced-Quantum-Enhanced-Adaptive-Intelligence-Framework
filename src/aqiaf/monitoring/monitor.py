"""Production-style monitoring: data health, model performance, drift, and
lightweight system metrics — all computed, not simulated with sleep().
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aqiaf.data.validate import detect_drift, validate_quality
from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class MonitoringSnapshot:
    data_quality_score: float
    drift: dict
    recent_mape: float
    prediction_latency_ms: float
    n_rows_monitored: int


def measure_inference_latency(model, X_sample: pd.DataFrame, n_repeats: int = 20) -> float:
    X_arr = X_sample.to_numpy()
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        model.predict(X_arr)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def compute_recent_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def build_snapshot(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    model,
    X_recent: pd.DataFrame,
    y_recent: np.ndarray,
    y_pred_recent: np.ndarray,
) -> MonitoringSnapshot:
    quality = validate_quality(current_df)
    drift = detect_drift(reference_df["load_kw"], current_df["load_kw"])
    mape = compute_recent_mape(y_recent, y_pred_recent)
    latency = measure_inference_latency(model, X_recent.iloc[: min(200, len(X_recent))])

    snapshot = MonitoringSnapshot(
        data_quality_score=quality.quality_score,
        drift=drift,
        recent_mape=mape,
        prediction_latency_ms=latency,
        n_rows_monitored=len(current_df),
    )
    logger.info(
        "Monitoring snapshot: quality=%.3f drift=%s mape=%.2f%% latency=%.2fms",
        snapshot.data_quality_score,
        drift["severity"],
        mape,
        latency,
    )
    return snapshot
