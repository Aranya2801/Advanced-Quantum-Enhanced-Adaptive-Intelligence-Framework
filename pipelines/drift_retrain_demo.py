"""End-to-end drift -> retrain -> gated-promotion demonstration.

Two scenarios are run against the real trained production model, using an
ISOLATED registry sandbox (the project registry is never modified):

  1. regime_shift : 60-day continuation with load x1.4 (genuine step change)
  2. control      : 60-day continuation, same process, no shift

Protocol per scenario: days 0-13 of the continuation = monitoring window
(drift + MAPE evidence); candidate is trained on history + monitoring window
ONLY; days 14-59 = untouched holdout on which production and candidate are
compared. promote() is the gate; its decision is reported as-is, including
when the result is unfavourable. Output: reports/experiments/drift_retrain_demo.json
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd

from aqiaf.config.settings import SETTINGS
from aqiaf.data.generate_synthetic import generate_regime_shift_continuation
from aqiaf.data.validate import detect_drift
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.forecasting.models import train_production_model
from aqiaf.mlops import registry
from aqiaf.mlops.registry import get_production_model_path, promote, register_model
from aqiaf.models.adaptive_engine import decide_retraining
from aqiaf.monitoring.monitor import compute_recent_mape

MONITOR_H = 14 * 24


def _mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def run_scenario(name, df, prod_model, multiplier, seed, sandbox):
    cont = generate_regime_shift_continuation(df, 60, seed, load_multiplier=multiplier)
    full = pd.concat([df, cont], ignore_index=True)
    feat = build_feature_frame(full)
    cols = feature_columns(feat)
    t0 = cont["timestamp"].iloc[0]
    t_mon_end = t0 + pd.Timedelta(hours=MONITOR_H)

    hist = feat[feat["timestamp"] < t0]
    mon = feat[(feat["timestamp"] >= t0) & (feat["timestamp"] < t_mon_end)]
    hold = feat[feat["timestamp"] >= t_mon_end]

    ref_tail = hist.tail(MONITOR_H)
    ref_mape = compute_recent_mape(
        ref_tail["load_kw"].to_numpy(), prod_model.predict(ref_tail[cols].to_numpy())
    )
    mon_mape = compute_recent_mape(
        mon["load_kw"].to_numpy(), prod_model.predict(mon[cols].to_numpy())
    )
    drift = detect_drift(ref_tail["load_kw"], mon["load_kw"])
    trigger = decide_retraining(drift["severity"], mon_mape, reference_mape=ref_mape)

    result = {
        "scenario": name,
        "load_multiplier": multiplier,
        "reference_mape_pct": round(ref_mape, 3),
        "monitor_mape_pct": round(mon_mape, 3),
        "drift_psi": round(drift["psi"], 4),
        "drift_severity": drift["severity"],
        "retrain_triggered": trigger,
    }
    prod_hold = _mae(hold["load_kw"], prod_model.predict(hold[cols].to_numpy()))
    result["production_holdout_mae"] = round(prod_hold, 3)
    if not trigger:
        result["outcome"] = "no retrain (no sufficient evidence) - production kept"
        return result

    train = pd.concat([hist, mon])
    cand = train_production_model(train[cols], train["load_kw"], seed=SETTINGS.random_seed)
    cand_hold = _mae(hold["load_kw"], cand.predict(hold[cols].to_numpy()))
    result["candidate_holdout_mae"] = round(cand_hold, 3)

    # isolated registry: both models carry same-window holdout metrics
    registry.SETTINGS = SimpleNamespace(paths=SimpleNamespace(models=sandbox / name))
    registry.REGISTRY_PATH = sandbox / name / "registry.json"
    register_model(prod_model, "demo", "1", {"mae": prod_hold}, stage="production")
    register_model(cand, "demo", "2", {"mae": cand_hold}, stage="development")
    promoted = promote("demo", "2", "production", comparison_metric="mae")
    result["promoted"] = bool(promoted)
    result["outcome"] = (
        "candidate promoted (beat production on untouched holdout)"
        if promoted
        else "candidate BLOCKED by registry gate (did not beat production)"
    )
    return result


def main():
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    prod_path = get_production_model_path("forecast_xgboost")
    prod_model = joblib.load(prod_path)
    sandbox = SETTINGS.paths.experiments / "drift_demo_registry"
    results = [
        run_scenario("regime_shift", df, prod_model, 1.4, 1001, sandbox),
        run_scenario("control_no_shift", df, prod_model, 1.0, 1002, sandbox),
    ]
    out = SETTINGS.paths.experiments / "drift_retrain_demo.json"
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
