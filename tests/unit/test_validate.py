import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd

from aqiaf.data.validate import (
    detect_drift,
    population_stability_index,
    validate_quality,
    validate_schema,
)


def _valid_df(n=200):
    ts = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "load_kw": np.random.default_rng(1).random(n) * 50 + 10,
            "temperature_c": np.random.default_rng(2).random(n) * 30,
            "occupancy_ratio": np.random.default_rng(3).random(n),
            "is_holiday": False,
            "day_of_week": ts.dayofweek,
            "is_anomaly": False,
            "anomaly_type": "none",
        }
    )


def test_schema_passes_on_valid_frame():
    ok, issues = validate_schema(_valid_df())
    assert ok and not issues


def test_schema_fails_on_missing_column():
    df = _valid_df().drop(columns=["temperature_c"])
    ok, issues = validate_schema(df)
    assert not ok
    assert any("temperature_c" in i for i in issues)


def test_quality_score_is_1_for_clean_data():
    report = validate_quality(_valid_df())
    assert report.quality_score == 1.0
    assert report.n_duplicates == 0


def test_quality_score_penalizes_duplicates():
    df = pd.concat([_valid_df(50), _valid_df(50).iloc[:10]], ignore_index=True)
    report = validate_quality(df)
    assert report.n_duplicates == 10
    assert report.quality_score < 1.0


def test_psi_is_zero_for_identical_distributions():
    x = np.random.default_rng(0).normal(0, 1, 1000)
    psi = population_stability_index(x, x.copy())
    assert psi < 1e-6


def test_drift_detected_for_shifted_distribution():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 1000))
    shifted = pd.Series(rng.normal(5, 1, 1000))
    result = detect_drift(ref, shifted)
    assert result["drift_detected"] is True
    assert result["severity"] == "HIGH"
