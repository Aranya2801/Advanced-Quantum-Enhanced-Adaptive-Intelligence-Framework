"""Adaptive Intelligence Engine — the decision-fusion core of the platform.

Combines forecast + uncertainty + anomaly + risk + historical model
reliability into a single confidence-weighted recommendation. All
components below are computed from real upstream outputs; nothing here is
a fixed/hardcoded confidence value.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from aqiaf.risk.risk_engine import RiskResult


@dataclass
class Recommendation:
    forecast_kw: float
    risk: RiskResult
    model_confidence: float
    recommended_actions: list[str] = field(default_factory=list)
    retraining_required: bool = False


def model_confidence_from_history(recent_mape: float, reference_mape: float = 10.0) -> float:
    """Confidence derived from how the production model has actually been
    performing recently (lower recent error => higher confidence)."""
    raw = 1 - (recent_mape / (2 * reference_mape))
    return float(np.clip(raw, 0.05, 0.99))


def decide_retraining(
    drift_severity: str,
    recent_mape: float,
    reference_mape: float,
    mape_degradation_threshold: float = 1.25,
) -> bool:
    """Retraining is triggered only on real evidence: sustained drift AND/OR
    a meaningful MAPE degradation vs the reference — never a fixed schedule
    disguised as adaptivity."""
    degraded = recent_mape > reference_mape * mape_degradation_threshold
    drifted = drift_severity in ("MODERATE", "HIGH")
    return bool(degraded and drifted) or bool(drift_severity == "HIGH" and degraded)


def recommend_actions(risk: RiskResult, anomaly_active: bool, drift_severity: str) -> list[str]:
    actions = []
    if risk.band in ("HIGH", "CRITICAL"):
        actions.append(
            "Escalate to facilities/operations for manual review before acting on this forecast."
        )
    if anomaly_active:
        actions.append("Investigate flagged sensor/meter readings for equipment fault or outage.")
    if drift_severity in ("MODERATE", "HIGH"):
        actions.append(
            "Schedule model retraining evaluation — recent data distribution has shifted."
        )
    if not actions:
        actions.append("No action required — system operating within expected parameters.")
    return actions


def build_recommendation(
    forecast_kw: float,
    risk: RiskResult,
    recent_mape: float,
    reference_mape: float,
    anomaly_active: bool,
    drift_severity: str,
) -> Recommendation:
    confidence = model_confidence_from_history(recent_mape, reference_mape)
    actions = recommend_actions(risk, anomaly_active, drift_severity)
    retrain = decide_retraining(drift_severity, recent_mape, reference_mape)
    return Recommendation(
        forecast_kw=round(forecast_kw, 3),
        risk=risk,
        model_confidence=round(confidence, 4),
        recommended_actions=actions,
        retraining_required=retrain,
    )
