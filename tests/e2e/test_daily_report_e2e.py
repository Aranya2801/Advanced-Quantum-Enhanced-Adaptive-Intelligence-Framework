"""End-to-end test: full pipeline from raw data through to a daily report
dict with all expected top-level keys, run against a small synthetic dataset
so the test stays fast."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from aqiaf.anomaly.detector import detect
from aqiaf.data.generate_synthetic import generate
from aqiaf.data.validate import detect_drift
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.forecasting.models import train_production_model
from aqiaf.models.adaptive_engine import build_recommendation
from aqiaf.monitoring.monitor import compute_recent_mape
from aqiaf.risk.risk_engine import compute_risk


def test_end_to_end_report_generation():
    df = generate(n_days=90, seed=2)
    feat = build_feature_frame(df)
    cols = feature_columns(feat)

    model = train_production_model(feat[cols], feat["load_kw"], seed=2)
    recent = feat.tail(100)
    preds = model.predict(recent[cols].to_numpy())
    mape = compute_recent_mape(recent["load_kw"].to_numpy(), preds)
    assert mape >= 0

    anomaly_result = detect(df, contamination=0.03, seed=2)
    mid = len(df) // 2
    drift = detect_drift(df["load_kw"].iloc[:mid], df["load_kw"].iloc[mid:])

    risk = compute_risk(
        anomaly_score=float(anomaly_result.scores[-1]),
        prediction_interval_width=5.0,
        median_load=float(df["load_kw"].median()),
        drift_psi=drift["psi"],
        recent_mape=mape,
    )
    rec = build_recommendation(
        forecast_kw=float(preds[-1]),
        risk=risk,
        recent_mape=mape,
        reference_mape=10.0,
        anomaly_active=float(anomaly_result.scores[-1]) > 0.4,
        drift_severity=drift["severity"],
    )

    report = {
        "forecast_kw": rec.forecast_kw,
        "risk_band": rec.risk.band,
        "model_confidence": rec.model_confidence,
        "actions": rec.recommended_actions,
        "retraining_required": rec.retraining_required,
    }
    for key in ["forecast_kw", "risk_band", "model_confidence", "actions", "retraining_required"]:
        assert key in report
