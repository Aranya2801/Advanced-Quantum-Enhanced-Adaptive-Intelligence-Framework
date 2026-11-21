"""Alias for scripts/run_daily_intelligence.py (kept for naming parity with
the requested project layout — both generate the same daily report)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_daily_intelligence import main

if __name__ == "__main__":
    main()
