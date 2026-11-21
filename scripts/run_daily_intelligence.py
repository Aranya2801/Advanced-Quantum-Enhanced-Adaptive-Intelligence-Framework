"""Generate the daily intelligence report (JSON + HTML + Markdown summary),
based entirely on real, computed outputs from the trained production model,
anomaly detector, drift monitor, and adaptive decision engine.

Usage:
    python scripts/run_daily_intelligence.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd

from aqiaf.anomaly.detector import detect
from aqiaf.config.settings import SETTINGS
from aqiaf.data.validate import detect_drift, validate_quality
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.mlops.registry import get_production_model_path
from aqiaf.models.adaptive_engine import build_recommendation
from aqiaf.monitoring.monitor import compute_recent_mape
from aqiaf.risk.risk_engine import compute_risk
from aqiaf.utils.logging_config import get_logger

logger = get_logger("scripts.daily_intelligence")


def main():
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    quality = validate_quality(df)
    mid = len(df) // 2
    drift = detect_drift(df["load_kw"].iloc[:mid], df["load_kw"].iloc[mid:])

    model_path = get_production_model_path("forecast_xgboost")
    if not model_path:
        raise SystemExit(
            "No production model registered. Run pipelines/train.py then pipelines/evaluate.py first."
        )
    model = joblib.load(model_path)

    feat = build_feature_frame(df)
    cols = feature_columns(feat)

    recent = feat.tail(300)
    y_pred_recent = model.predict(recent[cols].to_numpy())
    recent_mape = compute_recent_mape(recent["load_kw"].to_numpy(), y_pred_recent)

    next_pred = float(model.predict(feat[cols].tail(1).to_numpy())[0])
    forecast_24h = model.predict(feat[cols].tail(SETTINGS.forecast_horizon_hours).to_numpy())

    anomaly_result = detect(
        df, contamination=SETTINGS.anomaly_contamination, seed=SETTINGS.random_seed
    )
    n_high_severity = int(sum(s in ("HIGH", "CRITICAL") for s in anomaly_result.severity[-24:]))
    latest_anomaly_score = float(anomaly_result.scores[-1])

    interval_width = float(recent["load_kw"].std() * 1.64 * 2)
    risk = compute_risk(
        anomaly_score=latest_anomaly_score,
        prediction_interval_width=interval_width,
        median_load=float(df["load_kw"].median()),
        drift_psi=drift["psi"],
        recent_mape=recent_mape,
    )
    rec = build_recommendation(
        forecast_kw=next_pred,
        risk=risk,
        recent_mape=recent_mape,
        reference_mape=10.0,
        anomaly_active=latest_anomaly_score > 0.4,
        drift_severity=drift["severity"],
    )

    system_status = "HEALTHY"
    if risk.band in ("HIGH", "CRITICAL") or drift["severity"] == "HIGH":
        system_status = "DEGRADED"
    if quality.quality_score < 0.9:
        system_status = "DEGRADED"

    report = {
        "date": str(date.today()),
        "system_status": system_status,
        "data_quality_pct": round(quality.quality_score * 100, 2),
        "data_drift_severity": drift["severity"],
        "prediction": {"expected_value_kw": round(next_pred, 3)},
        "forecast_next_24h_kw": [round(float(p), 3) for p in forecast_24h],
        "anomaly_status": {
            "high_severity_last_24h": n_high_severity,
            "latest_anomaly_score": round(latest_anomaly_score, 4),
        },
        "risk_score": risk.risk_score,
        "risk_band": risk.band,
        "risk_components": risk.components,
        "model": {"name": "forecast_xgboost", "version": "1"},
        "model_confidence_pct": round(rec.model_confidence * 100, 2),
        "recent_mape_pct": round(recent_mape, 2),
        "recommended_actions": rec.recommended_actions,
        "retraining_required": rec.retraining_required,
    }

    out_dir = SETTINGS.paths.daily_reports / str(date.today())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "intelligence_report.json").write_text(json.dumps(report, indent=2))

    md = f"""# Daily Intelligence Report — {report['date']}

**System Status:** {system_status}

- Data Quality: {report['data_quality_pct']}%
- Data Drift: {report['data_drift_severity']}
- Next-hour forecast: {report['prediction']['expected_value_kw']} kW
- High-severity anomalies (last 24h): {report['anomaly_status']['high_severity_last_24h']}
- Risk Score: {report['risk_score']} / {report['risk_band']}
- Model Confidence: {report['model_confidence_pct']}%
- Recent MAPE: {report['recent_mape_pct']}%
- Retraining Required: {report['retraining_required']}

## Recommended Actions
{chr(10).join('- ' + a for a in report['recommended_actions'])}
"""
    (out_dir / "summary.md").write_text(md)

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>AQIAF Daily Report — {report['date']}</title>
<style>body{{font-family:-apple-system,Segoe UI,Arial,sans-serif;max-width:720px;margin:40px auto;color:#1a1a2e}}
h1{{font-size:1.4rem}} .badge{{display:inline-block;padding:4px 10px;border-radius:6px;color:#fff;font-weight:600}}
.HEALTHY{{background:#1a9850}} .DEGRADED{{background:#d73027}}
table{{border-collapse:collapse;width:100%;margin-top:16px}} td,th{{border:1px solid #ddd;padding:8px;text-align:left}}
</style></head><body>
<h1>Advanced Quantum-Enhanced Adaptive Intelligence Framework</h1>
<p>Daily Intelligence Report — {report['date']}</p>
<p>System Status: <span class="badge {system_status}">{system_status}</span></p>
<table>
<tr><td>Data Quality</td><td>{report['data_quality_pct']}%</td></tr>
<tr><td>Data Drift</td><td>{report['data_drift_severity']}</td></tr>
<tr><td>Next-hour Forecast</td><td>{report['prediction']['expected_value_kw']} kW</td></tr>
<tr><td>High-severity Anomalies (24h)</td><td>{report['anomaly_status']['high_severity_last_24h']}</td></tr>
<tr><td>Risk Score</td><td>{report['risk_score']} ({report['risk_band']})</td></tr>
<tr><td>Model Confidence</td><td>{report['model_confidence_pct']}%</td></tr>
<tr><td>Recent MAPE</td><td>{report['recent_mape_pct']}%</td></tr>
<tr><td>Retraining Required</td><td>{report['retraining_required']}</td></tr>
</table>
<h3>Recommended Actions</h3>
<ul>{"".join(f"<li>{a}</li>" for a in report['recommended_actions'])}</ul>
</body></html>"""
    (out_dir / "intelligence_report.html").write_text(html)

    print("=" * 50)
    print("ADVANCED QUANTUM-ENHANCED ADAPTIVE INTELLIGENCE")
    print("=" * 50)
    print(f"\nSystem Status: {system_status}\n")
    print(f"Data Quality: {report['data_quality_pct']}%")
    print(f"Data Drift: {report['data_drift_severity']}")
    print(f"\nPrediction:\n    Expected Value: {report['prediction']['expected_value_kw']} kW")
    print(
        f"\nAnomaly Status:\n    HIGH-SEVERITY ANOMALIES (24h): {report['anomaly_status']['high_severity_last_24h']}"
    )
    print(f"\nRisk Score:\n    {report['risk_score']} / {report['risk_band']}")
    print("\nModel:\n    forecast_xgboost v1")
    print(f"\nModel Confidence:\n    {report['model_confidence_pct']}%")
    print("\nRecommended Actions:")
    for i, a in enumerate(report["recommended_actions"], 1):
        print(f"    {i}. {a}")
    print(f"\nRetraining Required:\n    {'YES' if report['retraining_required'] else 'NO'}")
    print("=" * 50)
    logger.info("Daily report written to %s", out_dir)
    return report


if __name__ == "__main__":
    main()
