import sqlite3

import pytest

from aqiaf.storage import db


def test_migrations_are_idempotent_and_versioned():
    with db.connect() as c:
        v1 = [r[0] for r in c.execute("SELECT version FROM schema_migrations ORDER BY 1")]
    with db.connect() as c:
        v2 = [r[0] for r in c.execute("SELECT version FROM schema_migrations ORDER BY 1")]
    assert v1 == v2 == [1, 2]


def test_roundtrip_predictions_anomalies_events():
    assert db.log_predictions(["2025-01-01 00:00", "2025-01-01 01:00"], [10.5, 11.0]) == 2
    db.log_anomalies(["2025-01-01 00:00"], [0.9])
    db.log_model_event("m", "1", "registered", {"mae": 1.2})
    db.log_system_event("startup", detail={"ok": True})
    assert [r["forecast_kw"] for r in db.recent("predictions")] == [11.0, 10.5]
    assert db.recent("anomalies")[0]["score"] == 0.9
    assert '"mae": 1.2' in db.recent("model_events")[0]["metrics_json"]
    assert db.recent("system_events")[0]["event"] == "startup"


def test_feedback_summary_rates():
    db.log_feedback("t1", was_anomaly_correct=True, was_forecast_useful=False)
    db.log_feedback("t2", was_anomaly_correct=False)
    s = db.feedback_summary()
    assert s["n_feedback"] == 2
    assert s["anomaly_precision_reported"] == 0.5
    assert s["forecast_usefulness_rate"] == 0.0


def test_recent_rejects_unknown_table():
    with pytest.raises(ValueError):
        db.recent("sqlite_master; DROP TABLE predictions")


def test_upgrade_from_v1_database(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY)")
    conn.executescript(db.MIGRATIONS[0][1])
    conn.execute("INSERT INTO schema_migrations VALUES (1)")
    conn.commit()
    conn.close()
    db.set_db_path(path)
    with db.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0] == 2
