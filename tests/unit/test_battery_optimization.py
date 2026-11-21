import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np

from aqiaf.optimization.battery_schedule import brute_force_optimum, classical_greedy


def test_brute_force_finds_optimum_at_least_as_good_as_greedy():
    prices = np.array([0.10, 0.10, 0.35, 0.40, 0.15])
    base_load = np.array([20.0, 18.0, 55.0, 60.0, 25.0])
    bf = brute_force_optimum(prices, capacity=20.0, rate=5.0, initial_soc=10.0, base_load=base_load)
    cg = classical_greedy(prices, capacity=20.0, rate=5.0, initial_soc=10.0, base_load=base_load)
    assert bf.cost <= cg.cost + 1e-9
    assert bf.is_optimal is True


def test_brute_force_actions_are_feasible_length():
    prices = np.array([0.10, 0.20, 0.30])
    base_load = np.array([10.0, 20.0, 15.0])
    bf = brute_force_optimum(prices, capacity=10.0, rate=3.0, initial_soc=5.0, base_load=base_load)
    assert len(bf.actions) == 3
    assert all(a in ("charge", "discharge") for a in bf.actions)
