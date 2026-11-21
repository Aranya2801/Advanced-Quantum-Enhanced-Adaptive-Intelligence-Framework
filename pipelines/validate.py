"""Pipeline step 2: validate raw data quality and save a validation report."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from aqiaf.config.settings import SETTINGS
from aqiaf.data.validate import validate_quality
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.validate")


def main():
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    report = validate_quality(df)
    out_path = SETTINGS.paths.experiments / "validation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.to_dict(), indent=2))
    logger.info("Validation report written to %s", out_path)
    if not report.schema_ok:
        raise SystemExit("Schema validation failed — halting pipeline.")
    return report


if __name__ == "__main__":
    main()
