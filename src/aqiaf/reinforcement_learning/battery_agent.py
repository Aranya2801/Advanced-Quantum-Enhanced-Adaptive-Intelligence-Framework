"""Tabular Q-learning agent for battery charge/discharge control.

Environment definition (documented explicitly, as required):
  STATE      : (hour_of_day, discretized_state_of_charge, discretized_price_bucket)
  ACTION     : {charge, discharge, hold}
  REWARD     : negative of grid electricity cost incurred that hour
               (so the agent learns to minimize cost == maximize reward)
  TRANSITION : deterministic battery physics (see BatteryEnv.step) driven by
               an exogenous, precomputed 24h price/load episode
  POLICY     : epsilon-greedy over a tabular Q-table, decaying epsilon

This is a genuinely small, simulated environment — appropriate for RL
because the action space is discrete/small and the "system" (single
battery) has clean, known dynamics. It is intentionally NOT used for the
full building-load forecasting task, where RL would not be the
methodologically appropriate tool.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)

ACTIONS = ["charge", "discharge", "hold"]
N_SOC_BUCKETS = 5
N_PRICE_BUCKETS = 4


@dataclass
class BatteryEnv:
    prices: np.ndarray  # length-24 $/kWh
    base_load: np.ndarray  # length-24 kW
    capacity: float = 20.0
    rate: float = 5.0

    def __post_init__(self):
        self.price_edges = np.quantile(self.prices, np.linspace(0, 1, N_PRICE_BUCKETS + 1)[1:-1])
        self.reset()

    def reset(self):
        self.hour = 0
        self.soc = self.capacity / 2
        return self._state()

    def _soc_bucket(self) -> int:
        return int(np.clip(self.soc / self.capacity * N_SOC_BUCKETS, 0, N_SOC_BUCKETS - 1))

    def _price_bucket(self) -> int:
        return int(np.searchsorted(self.price_edges, self.prices[self.hour]))

    def _state(self):
        return (self.hour, self._soc_bucket(), self._price_bucket())

    def step(self, action: str):
        price = self.prices[self.hour]
        load = self.base_load[self.hour]

        if action == "charge":
            delta = min(self.rate, self.capacity - self.soc)
            self.soc += delta
            grid_draw = load + delta
        elif action == "discharge":
            delta = min(self.rate, self.soc)
            self.soc -= delta
            grid_draw = max(load - delta, 0)
        else:
            grid_draw = load

        cost = grid_draw * price
        reward = -cost
        self.hour += 1
        done = self.hour >= len(self.prices)
        next_state = self._state() if not done else None
        return next_state, reward, done, {"cost": cost}


def train_q_learning(
    env_factory, n_episodes: int = 800, alpha: float = 0.15, gamma: float = 0.95, seed: int = 42
) -> tuple[dict, list[float]]:
    rng = np.random.default_rng(seed)
    q_table: dict = {}
    epsilon = 1.0
    episode_rewards = []

    def get_q(state):
        if state not in q_table:
            q_table[state] = np.zeros(len(ACTIONS))
        return q_table[state]

    for _ep in range(n_episodes):
        env = env_factory()
        state = env.reset()
        total_reward = 0.0
        done = False
        while not done:
            if rng.random() < epsilon:
                action_idx = rng.integers(len(ACTIONS))
            else:
                action_idx = int(np.argmax(get_q(state)))
            action = ACTIONS[action_idx]
            next_state, reward, done, _ = env.step(action)
            total_reward += reward

            q_current = get_q(state)
            q_next_max = 0.0 if done else np.max(get_q(next_state))
            q_current[action_idx] += alpha * (reward + gamma * q_next_max - q_current[action_idx])

            state = next_state
        epsilon = max(0.05, epsilon * 0.995)
        episode_rewards.append(total_reward)

    logger.info(
        "Q-learning trained: %d episodes, final 50-ep avg reward=%.3f",
        n_episodes,
        float(np.mean(episode_rewards[-50:])),
    )
    return q_table, episode_rewards


def rollout_policy(env: BatteryEnv, q_table: dict) -> tuple[list[str], float]:
    state = env.reset()
    actions_taken, total_cost = [], 0.0
    done = False
    while not done:
        q = q_table.get(state, np.zeros(len(ACTIONS)))
        action_idx = int(np.argmax(q))
        action = ACTIONS[action_idx]
        state, reward, done, info = env.step(action)
        actions_taken.append(action)
        total_cost += info["cost"]
    return actions_taken, total_cost
