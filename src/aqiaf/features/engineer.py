"""Feature engineering: calendar, lag, rolling-statistics and temporal features.

Design note (data leakage): all lag/rolling features are computed using only
past values (shift >= 1, rolling windows use `closed="left"` semantics via
manual shift) so none of them peek at the target at prediction time. This is
verified in tests/unit/test_features.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 6, 12, 24, 48, 168]  # hours; 168 = 1 week
ROLLING_WINDOWS = [3, 6, 24, 168]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek
    df["day_of_year"] = ts.dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)
    return df


def add_lag_and_rolling_features(df: pd.DataFrame, target_col: str = "load_kw") -> pd.DataFrame:
    df = df.copy()
    for lag in LAGS:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)
    for window in ROLLING_WINDOWS:
        shifted = df[target_col].shift(1)  # never include current value
        df[f"{target_col}_rollmean_{window}"] = shifted.rolling(window).mean()
        df[f"{target_col}_rollstd_{window}"] = shifted.rolling(window).std()
        df[f"{target_col}_rollmin_{window}"] = shifted.rolling(window).min()
        df[f"{target_col}_rollmax_{window}"] = shifted.rolling(window).max()
    return df


def add_exogenous_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temp_lag_1"] = df["temperature_c"].shift(1)
    df["temp_rollmean_24"] = df["temperature_c"].shift(1).rolling(24).mean()
    df["heating_degree"] = np.clip(18 - df["temperature_c"], 0, None)
    df["cooling_degree"] = np.clip(df["temperature_c"] - 22, 0, None)
    return df


def build_feature_frame(df: pd.DataFrame, target_col: str = "load_kw") -> pd.DataFrame:
    out = add_calendar_features(df)
    out = add_lag_and_rolling_features(out, target_col)
    out = add_exogenous_features(out)
    out = out.dropna().reset_index(drop=True)
    return out


def feature_columns(df: pd.DataFrame, target_col: str = "load_kw") -> list[str]:
    exclude = {target_col, "timestamp", "is_anomaly", "anomaly_type"}
    return [c for c in df.columns if c not in exclude]
