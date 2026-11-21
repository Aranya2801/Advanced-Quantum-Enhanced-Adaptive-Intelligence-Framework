"""Synthetic smart-building energy dataset generator.

WHY SYNTHETIC DATA
-------------------
This sandbox environment only has network access to package registries
(pypi/npm/github release assets) — it cannot reach general dataset hosts
(UCI, Kaggle, government open-data portals, etc.). Rather than silently
shipping a tiny bundled CSV or pretending to have downloaded a real
dataset, this module generates a *documented, seeded, reproducible*
synthetic building-energy time series that follows well-known real-world
load-shape properties (documented below), and injects labeled anomalies
so that anomaly-detection quality can actually be measured against
ground truth.

This is clearly disclosed as synthetic everywhere it is used (README,
DATA_SOURCES.md, MODEL_CARD.md, and in the dataframe's own metadata).
If you run this project with real network access, `docs/tutorials/`
explains how to swap in a real dataset (e.g. UCI "Individual household
electric power consumption") with zero pipeline code changes, since the
downstream schema (timestamp, load_kw, temperature_c, occupancy,
is_holiday) is deliberately generic.

MODELED PHENOMENA (grounded in published load-shape literature)
-----------------------------------------------------------------
- Diurnal (daily) seasonality: two peaks (morning ramp-up, evening peak)
  typical of commercial/mixed-use buildings.
- Weekly seasonality: lower weekend baseline.
- Temperature-driven HVAC load: convex relationship around a comfort
  band (18-22C), i.e. both heating and cooling increase load.
- Occupancy-modulated load during business hours.
- Slow seasonal (annual) trend via a sinusoid over day-of-year.
- Heteroscedastic Gaussian noise (variance scales with load level).
- Injected, labeled anomalies: spikes (equipment fault), drops (sensor
  or feeder outage), and stuck-sensor flatlines — each labeled in an
  `is_anomaly` / `anomaly_type` column for evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aqiaf.config.settings import SETTINGS
from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)


def _temperature_series(n_hours: int, rng: np.random.Generator) -> np.ndarray:
    hours = np.arange(n_hours)
    day_of_year = (hours // 24) % 365
    annual = 12 + 10 * np.sin(2 * np.pi * (day_of_year - 80) / 365)  # summer peak
    diurnal = 4 * np.sin(2 * np.pi * (hours % 24 - 9) / 24)
    noise = rng.normal(0, 1.5, n_hours)
    return annual + diurnal + noise


def _occupancy_series(n_hours: int) -> np.ndarray:
    hours = np.arange(n_hours)
    hour_of_day = hours % 24
    day_of_week = (hours // 24) % 7
    is_weekend = day_of_week >= 5
    business_hours = (hour_of_day >= 8) & (hour_of_day <= 18)
    occ = np.where(business_hours & ~is_weekend, 1.0, 0.15)
    # ramp in/out rather than a hard step
    ramp = 0.5 * (1 + np.sin(2 * np.pi * (hour_of_day - 13) / 24)) ** 2
    return np.clip(occ * (0.6 + 0.4 * ramp), 0.05, 1.0)


def _hvac_load(temp_c: np.ndarray) -> np.ndarray:
    comfort_low, comfort_high = 18.0, 22.0
    below = np.clip(comfort_low - temp_c, 0, None)
    above = np.clip(temp_c - comfort_high, 0, None)
    return 0.9 * below + 1.1 * above  # cooling slightly more expensive than heating


def generate(
    n_days: int | None = None,
    seed: int | None = None,
    start: pd.Timestamp | str = "2024-01-01 00:00:00",
    load_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Generate the dataset.

    `start` and `load_multiplier` exist so a *continuation* of the series can
    be produced with a genuine step change in load level (a regime shift, e.g.
    new tenant/equipment) for the drift -> retrain demonstration.
    """
    n_days = n_days or SETTINGS.n_days
    seed = seed if seed is not None else SETTINGS.random_seed
    rng = np.random.default_rng(seed)

    n_hours = n_days * 24
    start = pd.Timestamp(start)
    timestamps = pd.date_range(start, periods=n_hours, freq="h")

    temp = _temperature_series(n_hours, rng)
    occupancy = _occupancy_series(n_hours)
    hvac = _hvac_load(temp)

    day_of_week = timestamps.dayofweek.values
    is_holiday = np.isin(timestamps.dayofyear.values, [1, 359, 360, 185])  # a few fixed holidays/yr
    weekend_factor = np.where(day_of_week >= 5, 0.55, 1.0)
    holiday_factor = np.where(is_holiday, 0.4, 1.0)

    base_load = 18.0  # kW, always-on base (servers, refrigeration, lighting standby)
    occupancy_load = 22.0 * occupancy
    load = (base_load + occupancy_load + 6.0 * hvac) * weekend_factor * holiday_factor

    # slow annual growth trend (e.g. added equipment over time)
    growth = 1.0 + 0.05 * (np.arange(n_hours) / n_hours)
    load = load * growth * load_multiplier

    # heteroscedastic noise
    noise = rng.normal(0, 0.06 * load + 0.5)
    load = np.clip(load + noise, 1.0, None)

    is_anomaly = np.zeros(n_hours, dtype=bool)
    anomaly_type = np.array(["none"] * n_hours, dtype=object)

    n_spikes = max(1, n_days // 45)
    n_drops = max(1, n_days // 60)
    n_flatlines = max(1, n_days // 90)

    spike_idx = rng.choice(n_hours, size=n_spikes, replace=False)
    for i in spike_idx:
        dur = rng.integers(1, 4)
        end = min(n_hours, i + dur)
        load[i:end] *= rng.uniform(2.0, 3.2)
        is_anomaly[i:end] = True
        anomaly_type[i:end] = "spike_fault"

    drop_idx = rng.choice(n_hours, size=n_drops, replace=False)
    for i in drop_idx:
        dur = rng.integers(1, 3)
        end = min(n_hours, i + dur)
        load[i:end] *= rng.uniform(0.15, 0.4)
        is_anomaly[i:end] = True
        anomaly_type[i:end] = "drop_outage"

    flat_idx = rng.choice(n_hours, size=n_flatlines, replace=False)
    for i in flat_idx:
        dur = rng.integers(3, 8)
        end = min(n_hours, i + dur)
        stuck_val = load[i]
        load[i:end] = stuck_val
        is_anomaly[i:end] = True
        anomaly_type[i:end] = "stuck_sensor"

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "load_kw": load.round(3),
            "temperature_c": temp.round(2),
            "occupancy_ratio": occupancy.round(3),
            "is_holiday": is_holiday,
            "day_of_week": day_of_week,
            "is_anomaly": is_anomaly,
            "anomaly_type": anomaly_type,
        }
    )
    df.attrs["source"] = (
        "SYNTHETIC — generated by aqiaf.data.generate_synthetic, not real telemetry"
    )
    df.attrs["seed"] = seed
    logger.info(
        "Generated synthetic dataset: %d rows, %d labeled anomalies (%.2f%%)",
        len(df),
        int(is_anomaly.sum()),
        100 * is_anomaly.mean(),
    )
    return df


def generate_regime_shift_continuation(
    existing: pd.DataFrame, n_days: int, seed: int, load_multiplier: float = 1.4
) -> pd.DataFrame:
    """Continue `existing` chronologically with a step change in load level.

    load_multiplier=1.0 gives a no-shift control continuation (same process,
    different noise seed).
    """
    start = existing["timestamp"].iloc[-1] + pd.Timedelta(hours=1)
    return generate(n_days=n_days, seed=seed, start=start, load_multiplier=load_multiplier)


def save(df: pd.DataFrame, path=None) -> str:
    path = path or (SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("Saved dataset to %s", path)
    return str(path)


if __name__ == "__main__":
    data = generate()
    save(data)
