"""Persistent SQLite storage (spec section 20) with simple versioned migrations.

Tables: predictions, anomalies, feedback, model_events, system_events.
Uses the stdlib `sqlite3` module (no extra dependency). The location comes
from DATABASE_URL (sqlite:///path); `set_db_path()` overrides it (tests).
Migrations are an ordered list; applied versions are recorded in
`schema_migrations`, so `init_db()` is idempotent and upgrades in place.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from aqiaf.config.settings import SETTINGS

_OVERRIDE: Path | None = None

MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            target_timestamp TEXT NOT NULL,
            forecast_kw REAL NOT NULL,
            model_name TEXT,
            model_version TEXT
        );
        CREATE TABLE anomalies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            score REAL NOT NULL,
            source TEXT
        );
        CREATE TABLE feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            was_anomaly_correct INTEGER,
            was_forecast_useful INTEGER,
            notes TEXT
        );
        CREATE TABLE model_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            model_name TEXT NOT NULL,
            version TEXT NOT NULL,
            event TEXT NOT NULL,
            metrics_json TEXT
        );
        CREATE TABLE system_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            level TEXT NOT NULL,
            event TEXT NOT NULL,
            detail_json TEXT
        );
        """,
    ),
    (
        2,
        "CREATE INDEX idx_predictions_target ON predictions(target_timestamp);"
        "CREATE INDEX idx_feedback_ts ON feedback(timestamp);",
    ),
]


def set_db_path(path: Path | str | None) -> None:
    global _OVERRIDE
    _OVERRIDE = Path(path) if path else None


def db_path() -> Path:
    if _OVERRIDE is not None:
        return _OVERRIDE
    url = SETTINGS.database_url
    return Path(url.removeprefix("sqlite:///"))


def _now() -> str:
    return datetime.now(UTC).isoformat()


@contextmanager
def connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        init_db(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(conn: sqlite3.Connection) -> int:
    conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY)")
    applied = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
    for version, sql in MIGRATIONS:
        if version not in applied:
            conn.executescript(sql)
            conn.execute("INSERT INTO schema_migrations(version) VALUES (?)", (version,))
    conn.commit()
    return max(v for v, _ in MIGRATIONS)


def log_predictions(timestamps, forecasts, model_name="forecast_xgboost", model_version=None):
    rows = [
        (_now(), str(t), float(f), model_name, model_version)
        for t, f in zip(timestamps, forecasts, strict=True)
    ]
    with connect() as c:
        c.executemany(
            "INSERT INTO predictions(created_at,target_timestamp,forecast_kw,model_name,model_version)"
            " VALUES (?,?,?,?,?)",
            rows,
        )
    return len(rows)


def log_anomalies(timestamps, scores, source="ensemble"):
    rows = [(_now(), str(t), float(s), source) for t, s in zip(timestamps, scores, strict=True)]
    with connect() as c:
        c.executemany(
            "INSERT INTO anomalies(created_at,timestamp,score,source) VALUES (?,?,?,?)", rows
        )
    return len(rows)


def log_feedback(timestamp, was_anomaly_correct=None, was_forecast_useful=None, notes=None):
    def b(v):
        return None if v is None else int(v)

    with connect() as c:
        c.execute(
            "INSERT INTO feedback(created_at,timestamp,was_anomaly_correct,was_forecast_useful,notes)"
            " VALUES (?,?,?,?,?)",
            (_now(), timestamp, b(was_anomaly_correct), b(was_forecast_useful), notes),
        )


def log_model_event(model_name, version, event, metrics=None):
    with connect() as c:
        c.execute(
            "INSERT INTO model_events(created_at,model_name,version,event,metrics_json) VALUES (?,?,?,?,?)",
            (_now(), model_name, version, event, json.dumps(metrics or {}, default=str)),
        )


def log_system_event(event, level="INFO", detail=None):
    with connect() as c:
        c.execute(
            "INSERT INTO system_events(created_at,level,event,detail_json) VALUES (?,?,?,?)",
            (_now(), level, event, json.dumps(detail or {}, default=str)),
        )


def recent(table: str, limit: int = 50) -> list[dict]:
    if table not in {"predictions", "anomalies", "feedback", "model_events", "system_events"}:
        raise ValueError(f"unknown table {table}")
    with connect() as c:
        rows = c.execute(
            f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()  # noqa: S608
    return [dict(r) for r in rows]


def feedback_summary() -> dict:
    with connect() as c:
        r = c.execute(
            "SELECT COUNT(*) n, SUM(was_anomaly_correct) ok_anom,"
            " SUM(CASE WHEN was_anomaly_correct IS NOT NULL THEN 1 ELSE 0 END) n_anom,"
            " SUM(was_forecast_useful) ok_fc,"
            " SUM(CASE WHEN was_forecast_useful IS NOT NULL THEN 1 ELSE 0 END) n_fc FROM feedback"
        ).fetchone()
    return {
        "n_feedback": r["n"],
        "anomaly_precision_reported": (r["ok_anom"] / r["n_anom"]) if r["n_anom"] else None,
        "forecast_usefulness_rate": (r["ok_fc"] / r["n_fc"]) if r["n_fc"] else None,
    }
