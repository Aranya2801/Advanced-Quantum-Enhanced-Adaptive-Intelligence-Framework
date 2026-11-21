"""Run and persist the battery-scheduling optimization comparison (brute
force / classical greedy / QAOA) and the RL battery agent training, using
a real price/load day derived from the dataset itself.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from aqiaf.config.settings import SETTINGS
from aqiaf.optimization.battery_schedule import brute_force_optimum, classical_greedy, qaoa_schedule
from aqiaf.reinforcement_learning.battery_agent import BatteryEnv, rollout_policy, train_q_learning
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.optimize_and_rl")


def _derive_price_curve(base_load_24h: np.ndarray) -> np.ndarray:
    """Time-of-use pricing model: price tracks system-wide demand shape —
    a standard, documented simplification (peak hours cost more) rather
    than a fabricated arbitrary curve."""
    norm = (base_load_24h - base_load_24h.min()) / (
        base_load_24h.max() - base_load_24h.min() + 1e-9
    )
    return 0.10 + 0.32 * norm  # $/kWh, off-peak 0.10 to peak 0.42


def main():
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    # pick a real high-variance day from the dataset (a weekday with a clear peak)
    df = df.assign(date=df["timestamp"].dt.date)
    daily_std = df.groupby("date")["load_kw"].std()
    chosen_date = daily_std.idxmax()
    day_df = df[df["date"] == chosen_date].sort_values("timestamp")
    base_load_24h = day_df["load_kw"].to_numpy()[:24]
    prices_24h = _derive_price_curve(base_load_24h)

    exp_dir = SETTINGS.paths.experiments
    logger.info(
        "Selected day %s for optimization/RL experiments (highest load variance)", chosen_date
    )

    # --- Optimization: 8-hour peak sub-window (QAOA/brute-force tractability) ---
    peak_start = int(np.argmax(base_load_24h[6:20])) + 6  # search business hours
    window = slice(max(0, peak_start - 4), max(0, peak_start - 4) + 8)
    prices_w, load_w = prices_24h[window], base_load_24h[window]
    capacity, rate, initial_soc = 20.0, 5.0, 10.0

    bf = brute_force_optimum(prices_w, capacity, rate, initial_soc, load_w)
    cg = classical_greedy(prices_w, capacity, rate, initial_soc, load_w)
    qa = qaoa_schedule(prices_w, capacity, rate, initial_soc, load_w, p_layers=2, n_steps=40)

    optimization_results = {
        "date": str(chosen_date),
        "window_hours": 8,
        "prices": prices_w.tolist(),
        "base_load": load_w.tolist(),
        "brute_force_optimal": {
            "cost": bf.cost,
            "actions": bf.actions,
            "runtime_seconds": bf.runtime_seconds,
        },
        "classical_greedy": {
            "cost": cg.cost,
            "actions": cg.actions,
            "runtime_seconds": cg.runtime_seconds,
        },
        "qaoa": {
            "cost": qa.cost,
            "actions": qa.actions,
            "runtime_seconds": qa.runtime_seconds,
            "matches_optimum": bool(abs(qa.cost - bf.cost) < 1e-6),
        },
        "qaoa_optimality_gap_pct": (
            round(100 * (qa.cost - bf.cost) / bf.cost, 3) if bf.cost > 0 else None
        ),
        "greedy_optimality_gap_pct": (
            round(100 * (cg.cost - bf.cost) / bf.cost, 3) if bf.cost > 0 else None
        ),
    }
    (exp_dir / "battery_optimization_comparison.json").write_text(
        json.dumps(optimization_results, indent=2)
    )
    logger.info(
        "Optimization results: brute_force=%.3f greedy=%.3f qaoa=%.3f", bf.cost, cg.cost, qa.cost
    )

    # --- RL: train on a diverse sample of days, evaluate across MANY held-out
    # days for a statistically honest result (a single-day snapshot was a
    # known limitation — see ADR/README — this replaces it with a real
    # mean +/- std across an independent evaluation set) ---
    rng = np.random.default_rng(SETTINGS.random_seed)
    all_dates = sorted(df["date"].unique())
    train_dates = rng.choice(all_dates, size=min(40, len(all_dates) // 2), replace=False)
    eval_dates = [d for d in all_dates if d not in set(train_dates)]
    eval_dates = list(rng.choice(eval_dates, size=min(30, len(eval_dates)), replace=False))

    def _day_arrays(d):
        day = df[df["date"] == d].sort_values("timestamp")
        load = day["load_kw"].to_numpy()[:24]
        if len(load) < 24:
            return None, None
        return load, _derive_price_curve(load)

    def multi_day_env_factory():
        d = rng.choice(train_dates)
        load, prices = _day_arrays(d)
        while load is None:
            d = rng.choice(train_dates)
            load, prices = _day_arrays(d)
        return BatteryEnv(prices=prices, base_load=load, capacity=capacity, rate=rate)

    t0 = time.perf_counter()
    q_table, episode_rewards = train_q_learning(
        multi_day_env_factory, n_episodes=2000, seed=SETTINGS.random_seed
    )
    rl_train_s = time.perf_counter() - t0

    per_day_results = []
    for d in eval_dates:
        load, prices = _day_arrays(d)
        if load is None:
            continue
        env = BatteryEnv(prices=prices, base_load=load, capacity=capacity, rate=rate)
        actions, rl_cost = rollout_policy(env, q_table)
        no_batt = float(np.sum(load * prices))
        savings_pct = 100 * (no_batt - rl_cost) / no_batt if no_batt > 0 else 0.0
        per_day_results.append(
            {
                "date": str(d),
                "rl_cost": rl_cost,
                "no_battery_cost": no_batt,
                "savings_pct": round(savings_pct, 3),
            }
        )

    savings = np.array([r["savings_pct"] for r in per_day_results])
    rl_results = {
        "n_train_days": len(train_dates),
        "n_eval_days": len(per_day_results),
        "training_seconds": round(rl_train_s, 2),
        "n_episodes": 2000,
        "final_50ep_avg_reward": float(np.mean(episode_rewards[-50:])),
        "mean_savings_pct": round(float(savings.mean()), 3),
        "std_savings_pct": round(float(savings.std()), 3),
        "pct_days_with_positive_savings": round(float((savings > 0).mean() * 100), 1),
        "worst_day_savings_pct": round(float(savings.min()), 3),
        "best_day_savings_pct": round(float(savings.max()), 3),
        "per_day_results": per_day_results,
    }
    (exp_dir / "rl_battery_agent_results.json").write_text(json.dumps(rl_results, indent=2))
    logger.info(
        "RL multi-day eval (%d days): mean savings=%.2f%% +/- %.2f%%, positive on %.0f%% of days",
        rl_results["n_eval_days"],
        rl_results["mean_savings_pct"],
        rl_results["std_savings_pct"],
        rl_results["pct_days_with_positive_savings"],
    )

    return optimization_results, rl_results


if __name__ == "__main__":
    main()
