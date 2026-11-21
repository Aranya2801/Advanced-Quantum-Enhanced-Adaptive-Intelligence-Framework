# Research Note: Classical vs Quantum-Enhanced Methods in AQIAF

## Abstract

This note documents two quantum-enhanced components built into AQIAF — a
Variational Quantum Classifier (VQC) for anomaly classification, and a QAOA
solver for battery-scheduling optimization — and reports honest, measured
comparisons against classical baselines run in the same session on the same
data. Both experiments run entirely on PennyLane's local `default.qubit`
statevector simulator; no quantum hardware was used, and no claim of quantum
advantage is made anywhere in this repository.

## Research Questions

1. Can a small variational quantum classifier match or beat classical
   baselines (SVM, logistic regression) at anomaly classification on a
   PCA-reduced feature set, and at what computational cost?
2. Can QAOA find better (or equally good) battery-schedule solutions than a
   fast classical heuristic, and how does its wall-clock cost compare to
   both the heuristic and to brute-force enumeration?

## Experiment 1 — VQC vs classical anomaly classification

**Setup**: 4 features (24h load deviation, temperature, occupancy, ensemble
anomaly score) → StandardScaler → PCA to 4 dimensions (= `SETTINGS.quantum_n_qubits`)
→ min-max squash to [0,1] for angle encoding. Circuit: RY angle encoding per
qubit, 2 entangling layers (RY rotation + CNOT ring), PauliZ(0) expectation,
trained with Adam over 25 epochs on a 400-point training subsample (kept
small — a full VQC forward pass is far more expensive per sample than a
classical model's, and this is measured directly below, not hidden).
Compared against an RBF-kernel SVM and logistic regression on the identical
PCA-reduced features, so the comparison isolates the quantum feature
map/circuit rather than giving the quantum model extra information or the
classical models extra capacity.

**Results** (single run, seed=42, `default.qubit` simulator):

| Model | Accuracy | F1 | ROC-AUC | Train time (s) | Predict time (s) | Params |
|---|---|---|---|---|---|---|
| SVM (RBF) | 0.995 | 0.000 | **0.893** | 5.90 | 0.366 | 3,359 (support vectors) |
| Logistic Regression | 0.883 | 0.054 | 0.836 | 0.03 | 0.001 | 5 |
| **VQC (4 qubits, 2 layers)** | 0.991 | **0.182** | 0.839 | **147.43** | 17.99 | 8 |

**Finding**: the VQC does **not** beat the classical SVM on ROC-AUC (0.839 vs
0.893), and is roughly **25x slower to train and ~50x slower to predict** on
this local simulator, despite using far fewer trainable parameters (8 vs
3,359 effective support-vector parameters). It does beat both classical
baselines on F1 at the default 0.5 cutoff, which is worth noting rather than
discarding — but given the wide gap in wall-clock cost and the comparable
ROC-AUC, **this experiment does not support using the VQC in production**
for this task. The result is reported as a negative/mixed finding, which the
project's own guidelines (and good research practice) require documenting
honestly rather than omitting.

**Why the slowdown**: `default.qubit` simulates each circuit evaluation by
propagating a full statevector; with autograd-based parameter-shift or
backprop differentiation, every training step requires multiple circuit
evaluations. At 4 qubits this is still small (16-dimensional statevector),
so the cost here is dominated by Python-level per-sample looping
(`_predict_proba_trainable` iterates the training batch in Python), not
fundamental simulation cost — a batched/vectorized circuit execution would
likely narrow this gap substantially, and is recorded as future work below.

## Experiment 2 — QAOA vs classical battery scheduling

**Setup**: an 8-hour sub-window of the building's highest-variance real day
(selected automatically by `pipelines/optimize_and_rl.py`, not hand-picked)
around its peak-price hours. Time-of-use prices derived from normalized load
shape ($0.10–$0.42/kWh). Three solvers compared on the identical window:
brute-force enumeration (true optimum, 2^8 = 256 combinations), a classical
greedy heuristic (discharge on the most expensive hours first), and QAOA
(2 layers, Adam optimizer, 40 steps, decoded by evaluating the top-16 most
probable measured bitstrings for feasibility).

**Results** (day 2025-03-14, seed=42):

| Method | Cost ($) | Optimality gap | Runtime (s) |
|---|---|---|---|
| Brute-force (true optimum) | 282.60 | — | 0.0026 |
| Classical greedy heuristic | 287.47 | +1.72% | 0.0002 |
| **QAOA (4-8 qubits, `default.qubit`)** | **282.60** | **0.00%** | 1.04 |

**Finding**: QAOA **found the true optimum**, beating the classical greedy
heuristic by 1.72% on cost — a genuinely positive result for solution
*quality*. However, it took **~400x longer than brute-force enumeration and
~5,000x longer than the greedy heuristic** in wall-clock simulator time, on
a problem small enough that brute force is trivially exact and fast. This is
the expected, honest shape of a quantum-optimization result on toy-scale
classical hardware: no advantage exists yet at this size, but the *quality*
of the QAOA solution — matching brute force rather than approximating it
poorly — is a meaningful signal that the cost-Hamiltonian formulation is
sound and worth scaling to problem sizes where brute force stops being
tractable (e.g., a full 24h multi-battery, multi-constraint schedule, which
would need >20 qubits and is out of scope for local simulation).

## Reinforcement learning cross-check (not quantum, included for honesty)

An earlier version of this experiment trained and evaluated the Q-learning
battery agent on a single day, which risked reporting a cherry-picked or
unrepresentative result. This was replaced with a proper **train/eval split
across days**: the agent trains on 40 randomly sampled days (2000 episodes)
and is evaluated on 30 independent held-out days it never trained on.

**Results across 30 held-out days**:

| Metric | Value |
|---|---|
| Mean cost savings vs no-battery baseline | **+0.10%** |
| Std across days | ±0.90% |
| Days with positive savings | 57% |
| Best day | see `reports/experiments/rl_battery_agent_results.json` |
| Worst day | see `reports/experiments/rl_battery_agent_results.json` |

**Finding**: averaged across a proper held-out sample, the tabular Q-learning
agent achieves a small, noisy, close-to-zero mean improvement — essentially a
coin-flip on any given day (57% of days positive), not a reliable win. This
is a more honest and more useful finding than the single-day result from an
earlier iteration of this experiment (which happened to show a small loss on
the one day tested) — neither over- nor under-states what the agent actually
does. Likely causes of the weak result: the tabular state discretization (5
SOC buckets x 4 price buckets x 24 hours) is coarse relative to the
continuous underlying dynamics, and daily episodes mean the agent gets one
learning signal per simulated day rather than dense feedback. Future work:
finer discretization or a function-approximation agent (e.g., DQN).

## Overall Conclusion

Quantum-enhanced methods did **not** demonstrate a runtime or generalization
advantage over classical methods at the problem sizes this sandbox can
simulate. QAOA did demonstrate **solution-quality parity with the true
optimum** on a small combinatorial problem, which is a legitimate (if modest)
positive signal for the cost-Hamiltonian design, not for quantum computing's
practical utility at this scale. These are exactly the kind of measured,
occasionally-negative results the project's engineering philosophy calls for
over decorative "quantum-washing."

## Future Research Directions

1. Batch/vectorize the VQC forward pass to isolate simulation cost from
   Python-loop overhead, and re-run the timing comparison.
2. Scale the QAOA formulation to a problem size where brute-force enumeration
   is no longer tractable, to test whether the optimality-parity result holds.
3. Add a real LSTM/GRU/Transformer forecasting baseline once a PyTorch/TF
   installation is available (blocked by sandbox disk quota in this run).
4. Re-run the RL battery agent across many days and report mean ± std
   savings, rather than a single-day snapshot. **Done** in this revision —
   see the updated Reinforcement Learning section above (30-day held-out
   evaluation, mean +0.10% ± 0.90%).
5. Evaluate a quantum kernel method (fidelity-based kernel + classical SVM)
   as an alternative to the variational approach, which sidesteps the
   parameter-shift training cost entirely.
6. Revisit hyperparameter tuning with a larger search budget (more than 25
   candidates) and nested cross-validation — the single-holdout comparison
   run in this revision found CV-tuned XGBoost hyperparameters performed
   7.66% worse than hand-set defaults, which may reflect search-budget
   limitations as much as a genuine finding that tuning doesn't help here.
7. Replace the Gaussian-residual prediction interval used by the API/daily
   report with the measured quantile-regression interval (currently
   available but not wired in by default — see MODEL_CARD.md), after
   deciding whether its more conservative (over-)coverage is preferable to
   the Gaussian approximation's speed advantage for a given deployment.
