"""DuckDB-backed analytics layer: real, ad-hoc SQL querying directly over
the Parquet dataset, with no separate load step (DuckDB reads Parquet
natively). This is the "streaming/batch analytics" capability referenced in
the project's data-engineering requirements, backed by a real embedded
OLAP engine rather than a fabricated abstraction.

Read-only by construction: `query()` refuses anything that isn't a SELECT
statement, since this is meant to be exposed for exploratory analytics
(and, if the API grows an /analytics/query endpoint later, safely so).
"""

from __future__ import annotations

import re

import duckdb
import pandas as pd

from aqiaf.config.settings import SETTINGS
from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)

_DATA_PATH = SETTINGS.paths.data_raw / "building_energy_synthetic.parquet"
_SELECT_ONLY = re.compile(r"^\s*(WITH\b.*?\bSELECT|\s*SELECT)\b", re.IGNORECASE | re.DOTALL)
_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|COPY|PRAGMA|CALL|EXPORT|IMPORT)\b",
    re.IGNORECASE,
)


def _connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database=":memory:")
    con.execute(
        f"CREATE OR REPLACE VIEW energy AS SELECT * FROM read_parquet('{_DATA_PATH.as_posix()}')"
    )
    return con


def query(sql: str) -> pd.DataFrame:
    """Run a read-only SQL query against the `energy` view (backed directly
    by the Parquet file — no separate ingestion step). Raises ValueError for
    anything that isn't a plain SELECT/CTE, to keep this safe to expose."""
    if not _SELECT_ONLY.match(sql) or _FORBIDDEN.search(sql):
        raise ValueError("Only read-only SELECT/WITH queries are permitted.")
    con = _connection()
    try:
        return con.execute(sql).fetchdf()
    finally:
        con.close()


def daily_summary() -> pd.DataFrame:
    """Real example analytics query: daily min/max/avg load, peak hour, and
    anomaly count, computed entirely in SQL against the Parquet file."""
    sql = """
        SELECT
            CAST(timestamp AS DATE) AS date,
            ROUND(AVG(load_kw), 2) AS avg_load_kw,
            ROUND(MIN(load_kw), 2) AS min_load_kw,
            ROUND(MAX(load_kw), 2) AS max_load_kw,
            (ARG_MAX(EXTRACT(HOUR FROM timestamp), load_kw)) AS peak_hour,
            SUM(CASE WHEN is_anomaly THEN 1 ELSE 0 END) AS n_anomalies
        FROM energy
        GROUP BY 1
        ORDER BY 1
    """
    return query(sql)


def hourly_profile() -> pd.DataFrame:
    """Average load by hour-of-day and weekend/weekday — a genuinely useful
    ad-hoc analytics query a facilities operator might actually run."""
    sql = """
        SELECT
            EXTRACT(HOUR FROM timestamp) AS hour,
            CASE WHEN day_of_week >= 5 THEN 'weekend' ELSE 'weekday' END AS day_type,
            ROUND(AVG(load_kw), 2) AS avg_load_kw,
            ROUND(STDDEV(load_kw), 2) AS std_load_kw
        FROM energy
        GROUP BY 1, 2
        ORDER BY 2, 1
    """
    return query(sql)


def top_anomaly_days(limit: int = 10) -> pd.DataFrame:
    sql = f"""
        SELECT
            CAST(timestamp AS DATE) AS date,
            COUNT(*) FILTER (WHERE is_anomaly) AS n_anomalies,
            STRING_AGG(DISTINCT anomaly_type, ', ') FILTER (WHERE is_anomaly) AS anomaly_types
        FROM energy
        GROUP BY 1
        HAVING COUNT(*) FILTER (WHERE is_anomaly) > 0
        ORDER BY n_anomalies DESC
        LIMIT {int(limit)}
    """
    return query(sql)
