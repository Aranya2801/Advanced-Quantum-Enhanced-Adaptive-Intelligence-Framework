"""Thin wrapper around pipelines/evaluate.py — kept as a top-level script
per the requested project layout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from evaluate import main

if __name__ == "__main__":
    main()
