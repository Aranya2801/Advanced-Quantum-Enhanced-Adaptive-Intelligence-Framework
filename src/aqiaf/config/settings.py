"""Central configuration. Values are overridable via environment variables.

No secrets are hardcoded here — see .env.example for the variables this
project actually uses.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT
    data_raw: Path = ROOT / "data" / "raw"
    data_interim: Path = ROOT / "data" / "interim"
    data_processed: Path = ROOT / "data" / "processed"
    models: Path = ROOT / "reports" / "experiments" / "models"
    figures: Path = ROOT / "reports" / "figures"
    experiments: Path = ROOT / "reports" / "experiments"
    daily_reports: Path = ROOT / "reports" / "daily"
    mlruns: Path = ROOT / "mlruns"


@dataclass(frozen=True)
class Settings:
    random_seed: int = int(os.getenv("AQIAF_SEED", "42"))
    n_days: int = int(os.getenv("AQIAF_N_DAYS", "540"))  # ~18 months hourly data
    freq_minutes: int = int(os.getenv("AQIAF_FREQ_MIN", "60"))
    forecast_horizon_hours: int = int(os.getenv("AQIAF_HORIZON", "24"))
    anomaly_contamination: float = float(os.getenv("AQIAF_CONTAMINATION", "0.03"))
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlruns.db'}")
    quantum_backend: str = os.getenv("QUANTUM_BACKEND", "default.qubit")  # local simulator
    quantum_n_qubits: int = int(os.getenv("QUANTUM_N_QUBITS", "4"))
    database_url: str = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'aqiaf.db'}")
    api_key: str = os.getenv("API_KEY", "")  # empty = auth disabled (local/dev mode)
    api_rate_limit: str = os.getenv("API_RATE_LIMIT", "60/minute")
    paths: Paths = field(default_factory=Paths)


SETTINGS = Settings()
