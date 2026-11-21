"""Integration test: data -> preprocessing -> anomaly detector -> risk engine,
verifying the pieces compose correctly (not just pass individually)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from aqiaf.anomaly.detector import detect
from aqiaf.data.generate_synthetic import generate
from aqiaf.data.validate import validate_quality
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.models.adaptive_engine import build_recommendation
from aqiaf.risk.risk_engine import compute_risk


def test_full_data_to_recommendation_pipeline():
    df = generate(n_days=60, seed=1)
    quality = validate_quality(df)
    assert quality.schema_ok

    feat = build_feature_frame(df)
    cols = feature_columns(feat)
    assert len(cols) > 0
    assert feat[cols].isna().sum().sum() == 0

    anomaly_result = detect(df, contamination=0.03, seed=1)
    assert len(anomaly_result.scores) == len(df)

    risk = compute_risk(
        anomaly_score=float(anomaly_result.scores[-1]),
        prediction_interval_width=5.0,
        median_load=float(df["load_kw"].median()),
        drift_psi=0.05,
        recent_mape=8.0,
    )
    rec = build_recommendation(
        forecast_kw=float(df["load_kw"].iloc[-1]),
        risk=risk,
        recent_mape=8.0,
        reference_mape=10.0,
        anomaly_active=bool(anomaly_result.scores[-1] > 0.4),
        drift_severity="LOW",
    )
    assert rec.recommended_actions
    assert 0 <= rec.model_confidence <= 1
