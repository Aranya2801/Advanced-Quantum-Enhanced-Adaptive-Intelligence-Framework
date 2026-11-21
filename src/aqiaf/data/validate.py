"""Data validation layer: schema checks, quality metrics, and drift detection.

Implements a lightweight validation approach (not a full Great Expectations
suite, though the same checks could be lifted into GE ExpectationSuites) so
that it runs fast and dependency-light in this sandbox, while still covering
the categories the spec calls for: schema, missingness, duplicates, outliers,
type/timestamp validity, and distributional drift (PSI / KS test).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)

EXPECTED_SCHEMA = {
    "timestamp": "datetime64[ns]",
    "load_kw": "float",
    "temperature_c": "float",
    "occupancy_ratio": "float",
    "is_holiday": "bool",
    "day_of_week": "int",
}


@dataclass
class ValidationReport:
    schema_ok: bool
    missing_pct: dict = field(default_factory=dict)
    n_duplicates: int = 0
    n_outliers: int = 0
    timestamp_monotonic: bool = True
    timestamp_gaps: int = 0
    quality_score: float = 0.0
    issues: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "schema_ok": self.schema_ok,
            "missing_pct": self.missing_pct,
            "n_duplicates": self.n_duplicates,
            "n_outliers": self.n_outliers,
            "timestamp_monotonic": self.timestamp_monotonic,
            "timestamp_gaps": self.timestamp_gaps,
            "quality_score": round(self.quality_score, 4),
            "issues": self.issues,
        }


def validate_schema(df: pd.DataFrame) -> tuple[bool, list]:
    issues = []
    for col, dtype in EXPECTED_SCHEMA.items():
        if col not in df.columns:
            issues.append(f"missing column: {col}")
            continue
        if dtype == "datetime64[ns]" and not np.issubdtype(df[col].dtype, np.datetime64):
            issues.append(f"column {col} is not datetime")
        elif dtype == "float" and not np.issubdtype(df[col].dtype, np.number):
            issues.append(f"column {col} is not numeric")
        elif dtype == "bool" and df[col].dtype != bool:
            issues.append(f"column {col} is not bool")
    return len(issues) == 0, issues


def validate_quality(df: pd.DataFrame) -> ValidationReport:
    schema_ok, schema_issues = validate_schema(df)

    missing_pct = {c: float(df[c].isna().mean()) for c in df.columns}
    n_duplicates = int(df.duplicated(subset=["timestamp"]).sum())

    ts = df["timestamp"].sort_values()
    monotonic = bool(ts.is_monotonic_increasing)
    expected_freq = pd.infer_freq(ts.iloc[:50]) or "h"
    full_range = pd.date_range(ts.min(), ts.max(), freq=expected_freq)
    gaps = len(full_range) - len(ts.unique())

    # outliers via IQR on load_kw
    q1, q3 = df["load_kw"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 3 * iqr, q3 + 3 * iqr
    n_outliers = int(((df["load_kw"] < lower) | (df["load_kw"] > upper)).sum())

    issues = list(schema_issues)
    if n_duplicates:
        issues.append(f"{n_duplicates} duplicate timestamps")
    if gaps > 0:
        issues.append(f"{gaps} timestamp gaps detected")
    if not monotonic:
        issues.append("timestamps not monotonic")

    completeness = 1 - np.mean(list(missing_pct.values()))
    duplication_penalty = min(0.2, n_duplicates / max(1, len(df)))
    gap_penalty = min(0.2, gaps / max(1, len(df)))
    quality_score = max(0.0, completeness - duplication_penalty - gap_penalty)

    report = ValidationReport(
        schema_ok=schema_ok,
        missing_pct=missing_pct,
        n_duplicates=n_duplicates,
        n_outliers=n_outliers,
        timestamp_monotonic=monotonic,
        timestamp_gaps=int(gaps),
        quality_score=quality_score,
        issues=issues,
    )
    logger.info("Data quality score: %.4f | issues: %s", quality_score, issues or "none")
    return report


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI between two 1-D numeric distributions (standard binning approach)."""
    breakpoints = np.quantile(expected, np.linspace(0, 1, bins + 1))
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    breakpoints = np.unique(breakpoints)

    e_counts, _ = np.histogram(expected, bins=breakpoints)
    a_counts, _ = np.histogram(actual, bins=breakpoints)
    e_pct = np.clip(e_counts / max(1, e_counts.sum()), 1e-4, None)
    a_pct = np.clip(a_counts / max(1, a_counts.sum()), 1e-4, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def detect_drift(reference: pd.Series, current: pd.Series) -> dict:
    """Combine PSI and a two-sample KS test for a numeric feature."""
    psi = population_stability_index(reference.to_numpy(), current.to_numpy())
    ks_stat, ks_p = stats.ks_2samp(reference.to_numpy(), current.to_numpy())
    if psi < 0.1:
        severity = "LOW"
    elif psi < 0.25:
        severity = "MODERATE"
    else:
        severity = "HIGH"
    return {
        "psi": round(psi, 4),
        "ks_statistic": round(float(ks_stat), 4),
        "ks_p_value": round(float(ks_p), 6),
        "drift_detected": bool(ks_p < 0.01 or psi >= 0.25),
        "severity": severity,
    }
