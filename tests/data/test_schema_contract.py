"""Data contract test: the raw dataset schema must match what every
downstream module (features, anomaly, forecasting) assumes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from aqiaf.data.generate_synthetic import generate
from aqiaf.data.validate import EXPECTED_SCHEMA, validate_schema


def test_generated_data_matches_expected_schema():
    df = generate(n_days=10, seed=3)
    ok, issues = validate_schema(df)
    assert ok, issues


def test_generated_data_has_required_columns_for_downstream_modules():
    df = generate(n_days=10, seed=3)
    required = set(EXPECTED_SCHEMA) | {"is_anomaly", "anomaly_type"}
    assert required.issubset(set(df.columns))
