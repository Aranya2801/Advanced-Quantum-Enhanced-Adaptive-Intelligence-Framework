"""Pipeline step 1: ingest (generate + persist) the raw dataset."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqiaf.data.generate_synthetic import generate, save
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.ingest")


def main():
    logger.info("Starting ingestion")
    df = generate()
    path = save(df)
    logger.info("Ingestion complete: %s (%d rows)", path, len(df))
    return path


if __name__ == "__main__":
    main()
