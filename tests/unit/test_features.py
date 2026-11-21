"""Unit tests for feature engineering — mainly guarding against data leakage."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np
import pandas as pd

from aqiaf.features.engineer import (
    add_lag_and_rolling_features,
    build_feature_frame,
    feature_columns,
)


def _toy_df():
    ts = pd.date_range("2024-01-01", periods=300, freq="h")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "load_kw": np.arange(300, dtype=float),
            "temperature_c": np.sin(np.arange(300) / 10),
            "occupancy_ratio": np.random.default_rng(0).random(300),
            "is_holiday": False,
            "day_of_week": ts.dayofweek,
        }
    )


def test_lag_features_do_not_leak_future():
    df = _toy_df()
    out = add_lag_and_rolling_features(df, target_col="load_kw")
    # lag_1 at row i must equal load_kw at row i-1, never i or later
    valid = out.dropna(subset=["load_kw_lag_1"])
    assert (valid["load_kw_lag_1"].to_numpy() == valid["load_kw"].to_numpy() - 1).all()


def test_rolling_features_exclude_current_row():
    df = _toy_df()
    out = add_lag_and_rolling_features(df, target_col="load_kw")
    # rolling mean of window=3 shifted by 1 at row i should be mean(load[i-3:i]), not including load[i]
    row = out.iloc[10]
    expected = df["load_kw"].iloc[7:10].mean()
    assert abs(row["load_kw_rollmean_3"] - expected) < 1e-9


def test_build_feature_frame_has_no_nans():
    df = _toy_df()
    feat = build_feature_frame(df)
    assert feat.isna().sum().sum() == 0


def test_feature_columns_excludes_target_and_labels():
    df = _toy_df()
    df["is_anomaly"] = False
    df["anomaly_type"] = "none"
    feat = build_feature_frame(df)
    cols = feature_columns(feat)
    assert "load_kw" not in cols
    assert "timestamp" not in cols
    assert "is_anomaly" not in cols
