import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd

from aqiaf.anomaly.detector import detect, evaluate_against_ground_truth


def _df_with_injected_spike(n=500):
    rng = np.random.default_rng(7)
    load = 30 + rng.normal(0, 2, n)
    is_anom = np.zeros(n, dtype=bool)
    load[250] *= 4  # obvious spike
    is_anom[250] = True
    ts = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "load_kw": load,
            "temperature_c": rng.normal(15, 5, n),
            "occupancy_ratio": rng.random(n),
            "is_anomaly": is_anom,
        }
    )


def test_detect_flags_injected_spike():
    df = _df_with_injected_spike()
    result = detect(df, contamination=0.02)
    assert result.scores[250] > np.median(result.scores)


def test_evaluate_against_ground_truth_returns_valid_metrics():
    df = _df_with_injected_spike()
    result = detect(df, contamination=0.02)
    metrics = evaluate_against_ground_truth(result, df["is_anomaly"])
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1"] <= 1
