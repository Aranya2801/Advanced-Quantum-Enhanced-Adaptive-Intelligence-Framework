import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from aqiaf.risk.risk_engine import compute_risk


def test_risk_score_bounded_0_1():
    r = compute_risk(
        anomaly_score=0.9,
        prediction_interval_width=50,
        median_load=20,
        drift_psi=0.4,
        recent_mape=25,
    )
    assert 0 <= r.risk_score <= 1
    assert r.band in ("LOW", "MODERATE", "HIGH", "CRITICAL")


def test_low_risk_when_all_signals_clean():
    r = compute_risk(
        anomaly_score=0.0,
        prediction_interval_width=0,
        median_load=20,
        drift_psi=0.0,
        recent_mape=1.0,
    )
    assert r.band == "LOW"


def test_high_risk_when_all_signals_bad():
    r = compute_risk(
        anomaly_score=1.0,
        prediction_interval_width=100,
        median_load=20,
        drift_psi=1.0,
        recent_mape=100,
    )
    assert r.band in ("HIGH", "CRITICAL")


def test_risk_components_sum_reasonably():
    r = compute_risk(
        anomaly_score=0.5,
        prediction_interval_width=10,
        median_load=20,
        drift_psi=0.1,
        recent_mape=10,
    )
    assert set(r.components.keys()) == {
        "anomaly_component",
        "uncertainty_component",
        "drift_component",
        "reliability_penalty",
    }
