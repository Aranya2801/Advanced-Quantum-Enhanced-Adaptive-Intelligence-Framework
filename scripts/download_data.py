"""Thin wrapper: generates (does not "download", since it's synthetic —
see DATA_SOURCES.md) the raw dataset. Kept as a separate script per the
requested project layout, delegating to the real implementation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from ingest import main

if __name__ == "__main__":
    main()
