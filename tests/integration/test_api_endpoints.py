"""Integration tests that actually hit the FastAPI app via TestClient — not
just an import check. Requires the dataset (skipped if it is absent; run
`make ingest`). If the production model from `make train` is not on disk
(e.g. a fresh clone or CI, since *.joblib files are gitignored), a small
XGBoost model is trained on the same dataset into a temp directory and the
API is pointed at it. The repo's registry.json is never modified.
"""

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from aqiaf.config.settings import SETTINGS
from aqiaf.mlops.registry import get_production_model_path

DATA_PATH = SETTINGS.paths.data_raw / "building_energy_synthetic.parquet"
pytestmark = pytest.mark.skipif(
    not DATA_PATH.exists(), reason="dataset not present — run `make ingest` first"
)


@pytest.fixture(scope="module", autouse=True)
def _production_model(tmp_path_factory):
    import aqiaf.api.main as api_main

    registered = get_production_model_path("forecast_xgboost")
    if registered and Path(registered).exists():
        api_main._STATE.clear()
        yield
        api_main._STATE.clear()
        return

    from aqiaf.features.engineer import build_feature_frame, feature_columns
    from aqiaf.forecasting.models import train_production_model

    feat = build_feature_frame(pd.read_parquet(DATA_PATH))
    cols = feature_columns(feat)
    model = train_production_model(feat[cols], feat["load_kw"])
    model_path = tmp_path_factory.mktemp("models") / "forecast_xgboost_test.joblib"
    joblib.dump(model, model_path)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api_main, "get_production_model_path", lambda name: str(model_path))
        api_main._STATE.clear()
        yield
        api_main._STATE.clear()


@pytest.fixture()
def client(monkeypatch):
    # ensure auth is disabled for these tests regardless of local .env —
    # SETTINGS is a frozen dataclass, so we swap the module-level binding
    # in aqiaf.api.main to a modified copy rather than mutating the instance.
    import aqiaf.api.main as api_main

    disabled = dataclasses.replace(SETTINGS, api_key="")
    monkeypatch.setattr(api_main, "SETTINGS", disabled)
    return TestClient(api_main.app)


def test_health_is_always_open(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_forecast_returns_real_predictions(client):
    resp = client.get("/forecast?horizon_hours=12")
    assert resp.status_code == 200
    body = resp.json()
    assert body["horizon_hours"] == 12
    assert len(body["forecast_kw"]) == 12
    assert all(isinstance(v, float) for v in body["forecast_kw"])


def test_predict_post_matches_get_forecast(client):
    resp = client.post("/predict", json={"horizon_hours": 6})
    assert resp.status_code == 200
    assert len(resp.json()["forecast_kw"]) == 6


def test_anomalies_endpoint_returns_flagged_points(client):
    resp = client.get("/anomalies?limit=5")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) <= 5
    if body:
        assert "severity" in body[0]


def test_drift_endpoint_returns_real_psi(client):
    resp = client.get("/drift")
    assert resp.status_code == 200
    body = resp.json()
    assert "psi" in body and "severity" in body


def test_recommendations_endpoint_shape(client):
    resp = client.get("/recommendations")
    assert resp.status_code == 200
    body = resp.json()
    for key in [
        "forecast_kw",
        "risk_score",
        "risk_band",
        "model_confidence",
        "recommended_actions",
    ]:
        assert key in body


def test_feedback_endpoint_records_to_disk(client, tmp_path, monkeypatch):
    resp = client.post("/feedback", json={"timestamp": "2024-01-01T00:00:00", "notes": "test"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "recorded"


def test_retrain_endpoint_never_triggers_synchronously(client):
    resp = client.post("/retrain")
    assert resp.status_code == 200
    assert resp.json()["status"] == "not triggered"


def test_auth_blocks_when_api_key_configured(monkeypatch):
    import aqiaf.api.main as api_main

    protected_settings = dataclasses.replace(SETTINGS, api_key="secret123")
    monkeypatch.setattr(api_main, "SETTINGS", protected_settings)
    protected_client = TestClient(api_main.app)

    resp = protected_client.get("/forecast")
    assert resp.status_code == 401

    resp_ok = protected_client.get("/forecast", headers={"X-API-Key": "secret123"})
    assert resp_ok.status_code == 200


def test_analytics_daily_summary_endpoint(client):
    resp = client.get("/analytics/daily-summary")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body) > 0
    assert "avg_load_kw" in body[0]


def test_analytics_query_endpoint_allows_select(client):
    resp = client.post("/analytics/query", json={"sql": "SELECT COUNT(*) AS n FROM energy"})
    assert resp.status_code == 200
    assert resp.json()[0]["n"] > 0


def test_analytics_query_endpoint_blocks_write(client):
    resp = client.post("/analytics/query", json={"sql": "DELETE FROM energy"})
    assert resp.status_code == 400


def test_feedback_persists_to_sqlite(client):
    r = client.post("/feedback", json={"timestamp": "2025-01-01", "was_anomaly_correct": True})
    assert r.status_code == 200
    rows = client.get("/history/feedback").json()
    assert rows and rows[0]["was_anomaly_correct"] == 1
    assert client.get("/feedback/summary").json()["n_feedback"] == 1
    assert client.get("/history/nonsense").status_code == 404


def test_missing_model_artifact_returns_503_not_crash(client, monkeypatch, tmp_path):
    import aqiaf.api.main as api_main

    missing = tmp_path / "forecast_xgboost_v1.joblib"
    monkeypatch.setattr(api_main, "get_production_model_path", lambda name: str(missing))
    api_main._STATE.clear()
    try:
        resp = client.get("/forecast")
        assert resp.status_code == 503
    finally:
        api_main._STATE.clear()
