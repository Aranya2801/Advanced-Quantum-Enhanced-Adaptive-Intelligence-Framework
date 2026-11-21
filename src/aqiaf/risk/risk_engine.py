"""Unified risk score combining forecast uncertainty, anomaly severity,
data-quality/drift, and recent model reliability.

FORMULATION (documented, not a black box)
------------------------------------------
    risk = w1 * anomaly_component
         + w2 * uncertainty_component
         + w3 * drift_component
         + w4 * (1 - recent_reliability)

  - anomaly_component: ensemble anomaly score in [0, 1] for the current point
  - uncertainty_component: forecast prediction-interval width, normalized by
    the historical median load (wider interval => less certain => higher risk)
  - drift_component: max(PSI, KS-based severity) mapped to [0, 1]
  - recent_reliability: 1 - (recent walk-forward MAPE / a reference MAPE),
    clipped to [0, 1] — a model that has been consistently accurate recently
    lowers risk; one that's been drifting off raises it

Weights (w1..w4) default to (0.35, 0.25, 0.20, 0.20) and are configurable.
This is an explicit linear model chosen for interpretability — a
"black-box risk score" would defeat the purpose of a decision-support
system whose recommendations need to be explainable to a human operator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_WEIGHTS = {"anomaly": 0.35, "uncertainty": 0.25, "drift": 0.20, "reliability": 0.20}


@dataclass
class RiskResult:
    risk_score: float
    band: str
    components: dict


def _drift_to_unit(psi: float) -> float:
    return float(np.clip(psi / 0.5, 0, 1))  # PSI >= 0.5 treated as maximal drift risk


def compute_risk(
    anomaly_score: float,
    prediction_interval_width: float,
    median_load: float,
    drift_psi: float,
    recent_mape: float,
    reference_mape: float = 10.0,
    weights: dict | None = None,
) -> RiskResult:
    weights = weights or DEFAULT_WEIGHTS

    uncertainty_component = float(np.clip(prediction_interval_width / max(median_load, 1e-6), 0, 1))
    drift_component = _drift_to_unit(drift_psi)
    reliability = float(np.clip(1 - (recent_mape / reference_mape), 0, 1))

    components = {
        "anomaly_component": round(float(np.clip(anomaly_score, 0, 1)), 4),
        "uncertainty_component": round(uncertainty_component, 4),
        "drift_component": round(drift_component, 4),
        "reliability_penalty": round(1 - reliability, 4),
    }

    score = (
        weights["anomaly"] * components["anomaly_component"]
        + weights["uncertainty"] * components["uncertainty_component"]
        + weights["drift"] * components["drift_component"]
        + weights["reliability"] * components["reliability_penalty"]
    )
    score = float(np.clip(score, 0, 1))

    if score < 0.25:
        band = "LOW"
    elif score < 0.5:
        band = "MODERATE"
    elif score < 0.75:
        band = "HIGH"
    else:
        band = "CRITICAL"

    return RiskResult(risk_score=round(score, 4), band=band, components=components)
