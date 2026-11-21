import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pytest

from aqiaf.config.settings import SETTINGS

DATA_PATH = SETTINGS.paths.data_raw / "building_energy_synthetic.parquet"
pytestmark = pytest.mark.skipif(
    not DATA_PATH.exists(), reason="dataset not present — run `make ingest` first"
)


def test_daily_summary_has_expected_columns():
    from aqiaf.data.analytics import daily_summary

    df = daily_summary()
    assert {
        "date",
        "avg_load_kw",
        "min_load_kw",
        "max_load_kw",
        "peak_hour",
        "n_anomalies",
    }.issubset(df.columns)
    assert len(df) > 0


def test_hourly_profile_covers_24_hours_per_day_type():
    from aqiaf.data.analytics import hourly_profile

    df = hourly_profile()
    assert set(df["hour"].unique()) == set(range(24))
    assert set(df["day_type"].unique()) <= {"weekday", "weekend"}


def test_top_anomaly_days_respects_limit():
    from aqiaf.data.analytics import top_anomaly_days

    df = top_anomaly_days(limit=3)
    assert len(df) <= 3
    if len(df) > 1:
        assert (df["n_anomalies"].diff().dropna() <= 0).all()  # descending order


def test_query_rejects_non_select_statements():
    from aqiaf.data.analytics import query

    for bad_sql in ["DROP TABLE energy", "DELETE FROM energy", "INSERT INTO energy VALUES (1)"]:
        with pytest.raises(ValueError):
            query(bad_sql)


def test_query_allows_plain_select():
    from aqiaf.data.analytics import query

    df = query("SELECT COUNT(*) AS n FROM energy")
    assert df["n"].iloc[0] > 0


def test_query_allows_cte():
    from aqiaf.data.analytics import query

    df = query("WITH t AS (SELECT load_kw FROM energy) SELECT AVG(load_kw) AS avg_load FROM t")
    assert df["avg_load"].iloc[0] > 0
