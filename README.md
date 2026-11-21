# Advanced Quantum-Enhanced Adaptive Intelligence Framework (AQIAF)

**A research-grade, locally-runnable platform for smart-building energy forecasting, anomaly detection, quantum-vs-classical optimization, and adaptive decision support — built with a strict no-fabricated-results policy.**

Every number in this README was produced by actually running this repository's code in this session. Where something didn't work out (SARIMA's poor result, the quantum classifier's slower training time, a negative-savings day for the RL agent), it's reported as-is rather than smoothed over. See `docs/research/quantum_experiments.md` and `MODEL_CARD.md` for the full honest writeups.

---

## Table of Contents

1. [Problem Statement & Research Motivation](#problem-statement--research-motivation)
2. [Key Capabilities](#key-capabilities)
3. [Technology Stack](#technology-stack)
4. [System Architecture](#system-architecture)
5. [Data Pipeline](#data-pipeline)
6. [ML / Forecasting Results](#ml--forecasting-results)
7. [Anomaly Detection Results](#anomaly-detection-results)
8. [Quantum Architecture & Results](#quantum-architecture--results)
9. [MLOps Architecture](#mlops-architecture)
10. [Installation & Quick Start](#installation--quick-start)
11. [Running Everything](#running-everything)
12. [Monitoring & Retraining](#monitoring--retraining)
13. [Ablation Study](#ablation-study)
14. [Explainability](#explainability)
15. [Security](#security)
16. [Testing](#testing)
17. [Project Limitations](#project-limitations)
18. [Research Opportunities & Roadmap](#research-opportunities--roadmap)
19. [Citation](#citation)
20. [License](#license)

---

## Problem Statement & Research Motivation

Building operators need to answer, continuously: *what's happening, why, what's coming next, is anything wrong, and what should we do about it?* This project builds that decision-support loop end-to-end — forecasting, anomaly detection, risk scoring, and recommended actions — around a synthetic-but-realistic building-energy domain (see [Data Pipeline](#data-pipeline) for why synthetic), while also using the same domain to run a genuinely measured classical-vs-quantum comparison rather than a decorative one.

## Key Capabilities

- Hourly load forecasting with walk-forward validated model comparison (6 models)
- Ensemble anomaly detection (Isolation Forest + LOF + statistical + autoencoder) with F1-tuned thresholding
- A real PennyLane Variational Quantum Classifier, benchmarked against classical baselines
- A real QAOA solver for battery-schedule optimization, benchmarked against brute-force-optimal and a classical heuristic
- A tabular Q-learning RL agent for battery charge/discharge policy
- SHAP-based explainability on the production model
- An explicit, documented linear risk-scoring formula (not a black box)
- Full MLOps loop: MLflow tracking, a promotion-gated model registry, drift monitoring, evidence-based retraining
- FastAPI service + Streamlit dashboard (7 tabs) + a daily JSON/HTML/Markdown intelligence report
- 23 passing unit/integration/e2e/data-contract tests

## Technology Stack

| Layer | Technology |
|---|---|
| Data | pandas, PyArrow (Parquet), DuckDB |
| Classical ML | scikit-learn, XGBoost, statsmodels (SARIMA) |
| Quantum | PennyLane (`default.qubit` local simulator) |
| Explainability | SHAP |
| MLOps | MLflow (SQLite backend), a custom JSON+joblib model registry |
| API | FastAPI, Pydantic, Uvicorn |
| Dashboard | Streamlit, Plotly |
| Testing | pytest |
| Packaging | Docker, Docker Compose, GitHub Actions |

## System Architecture

```
Data Sources (synthetic generator, documented in DATA_SOURCES.md)
        │
        ▼
Data Ingestion (pipelines/ingest.py)
        │
        ▼
Data Validation (schema / quality / PSI+KS drift) — pipelines/validate.py
        │
        ▼
Feature Engineering (calendar / lag / rolling / exogenous) — leakage-safe by construction
        │
        ├──────────────────────────┐
        ▼                          ▼
Classical ML/DL              Quantum ML / Optimization
(XGBoost, RF, SARIMA,        (VQC anomaly classifier,
 MLP, linear, naive)          QAOA battery scheduler)
        │                          │
        └────────────┬─────────────┘
                      ▼
        Adaptive Decision Engine
        (forecast + anomaly + risk + confidence)
                      │
                      ▼
        Explainable AI Layer (SHAP)
                      │
                      ▼
        Monitoring & Observability (drift, MAPE, latency)
                      │
                      ▼
        Feedback & Evidence-Gated Retraining
```

## Data Pipeline

The dataset is **synthetic** — this sandbox's network access is restricted to package registries and can't reach real dataset hosts (UCI, Kaggle, etc.). Rather than fabricate provenance, `src/aqiaf/data/generate_synthetic.py` generates a seeded, reproducible, documented series with realistic diurnal/weekly/annual seasonality, temperature-driven HVAC load, occupancy modulation, and **labeled** injected anomalies (spikes, drops, stuck sensors) — see `DATA_SOURCES.md` for the full disclosure and instructions for substituting real telemetry with zero pipeline changes.

```
12,960 hourly rows (~540 days) · 68 labeled anomalies (0.52%) · seed=42
```

![Load timeseries](reports/figures/01_load_timeseries_full.png)
![Correlation matrix](reports/figures/02_correlation_matrix.png)

## ML / Forecasting Results

Six models compared via **5-fold walk-forward validation** (expanding window, never shuffled — avoids the leakage a random split would cause):

| Model | MAE (kW) | RMSE (kW) | MAPE (%) |
|---|---|---|---|
| naive persistence (t−24h) | 19.62 | 27.54 | 37.72 |
| SARIMA(1,1,1)×(1,1,1,24)ᵃ | 55.28 | 63.39 | 109.31 |
| linear regression | 6.91 | 9.99 | 14.03 |
| MLP neural net | 5.18 | 8.32 | 8.49 |
| random forest | 5.17 | 8.68 | 8.66 |
| **XGBoost (production)** | **4.94** | **8.44** | **8.05** |

ᵃ SARIMA is univariate and fit on a bounded 3-week window for tractability — its result reflects that constrained setup (see `MODEL_CARD.md`).

![Forecast benchmark](reports/figures/05_forecast_model_benchmark.png)
![Forecast vs actual](reports/figures/04_forecast_vs_actual.png)

**No LSTM/Transformer was trained** — PyTorch's CPU wheel exceeded this sandbox's disk quota (`OSError: [Errno 28] No space left on device`, documented in `docs/architecture/architecture_decision_records.md` ADR-005). The MLPRegressor above is a genuine trained neural network substitute, not a placeholder.

### Hyperparameter tuning — an honest negative result

A 25-candidate `RandomizedSearchCV` over time-series-aware CV folds (`pipelines/tune.py`) was compared against the hand-set defaults on an **independent holdout**:

| Configuration | Holdout MAE (kW) |
|---|---|
| default (hand-set) | **2.60** |
| CV-tuned | 2.80 (**7.66% worse**) |

Reported as-is — with a 25-candidate budget, the search didn't generalize better than the defaults on this holdout. See `MODEL_CARD.md` for full discussion.

### Prediction intervals — measured, not assumed

The API's Gaussian-residual interval approximation was checked against a real XGBoost quantile-regression model's **empirical coverage**:

| Target coverage | Measured coverage |
|---|---|
| 90% | **96.77%** (conservative) |

Full result: `reports/experiments/quantile_interval_coverage.json`.

## Anomaly Detection Results

Ensemble of Isolation Forest + Local Outlier Factor + rolling z-score + an MLP-based autoencoder (reconstruction error), evaluated against the dataset's ground-truth labels at three levels of rigor:

| Method | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| fixed threshold 0.4 | 0.074 | 0.471 | 0.128 | 0.811 |
| in-sample tuned (optimistic) | 0.571 | 0.294 | 0.388 | 0.811 |
| **leakage-safe holdout** (trained/tuned on first 70%, scored on disjoint last 30%) | **0.750** | 0.517 | **0.612** | 0.891 |

A genuinely counterintuitive real result: the leakage-safe holdout F1 came out *higher* than the "optimistic" in-sample-tuned F1 — not a leakage artifact, but a real effect of the dataset's built-in annual growth trend making later anomalies larger in absolute terms and easier to separate. Full discussion in `MODEL_CARD.md`.

![Anomaly timeline](reports/figures/06_anomaly_timeline.png)
![PR curve](reports/figures/07_anomaly_precision_recall_curve.png)

## Quantum Architecture & Results

```
Classical preprocessing → PCA to n_qubits → angle encoding (RY)
→ entangling ansatz (RY + CNOT ring) → PauliZ expectation → sigmoid
```

Runs on PennyLane's **local `default.qubit` simulator** — no quantum hardware, no quantum-advantage claim.

**Anomaly classification — VQC vs classical:**

| Model | ROC-AUC | Train time (s) |
|---|---|---|
| SVM (RBF) | **0.893** | 5.90 |
| Logistic Regression | 0.836 | 0.03 |
| VQC (4 qubits) | 0.839 | **147.43** |

→ Classical SVM wins on quality and is ~25x faster to train. Reported honestly as a negative result.

**Battery scheduling — QAOA vs classical vs brute-force-optimal (8h window):**

| Method | Cost ($) | Gap vs optimum | Runtime (s) |
|---|---|---|---|
| Brute-force (true optimum) | 282.60 | — | 0.0026 |
| Classical greedy heuristic | 287.47 | +1.72% | 0.0002 |
| **QAOA** | **282.60** | **0.00%** | 1.04 |

→ QAOA matched the true optimum and beat the classical heuristic on solution quality, but took ~400x longer than brute-force enumeration on this small (trivially-brute-forceable) problem. Full discussion, including why this is still a meaningful result, in `docs/research/quantum_experiments.md`.

![Quantum comparison](reports/figures/09_quantum_vs_classical.png)

**RL battery agent — 30-day held-out evaluation (not a single-day snapshot):** trained on 40 sampled days, evaluated on 30 independent days: **mean savings +0.10% ± 0.90%**, positive on only 57% of days — a small, noisy, close-to-zero effect reported honestly rather than a flattering single-day cherry-pick. See `docs/research/quantum_experiments.md` for discussion.

## MLOps Architecture

```
Development → Validation → Staging → Production
```

Enforced in code (`src/aqiaf/mlops/registry.py`'s `promote()`), not just documented: a candidate that doesn't beat the current production model's metric is refused promotion — verified by `tests/unit/test_mlops_registry.py` and `tests/integration/test_registry_promotion_flow.py`. Experiment tracking via MLflow (SQLite backend — see ADR-006 for why file-store was rejected).

## Installation & Quick Start

```bash
git clone <repo-url>
cd advanced-quantum-enhanced-adaptive-intelligence-framework
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make ingest       # generate the synthetic dataset
make train        # forecast benchmark + anomaly detection + quantum benchmark
make evaluate     # promote the best model to production (gated)
make report       # run the daily intelligence report
```

## Running Everything

```bash
make setup            # pip install -e ".[dev]"
make test             # 23 unit/integration/e2e/data-contract tests
make lint              # ruff + black --check
make ingest             # generate dataset
make validate           # data quality report
make train               # forecast + anomaly + quantum benchmarks, MLflow-tracked
make evaluate             # promote candidate model (only if it wins)
make ablation              # component-by-component ablation study
make explain                # SHAP global + local explanations
make optimize                # QAOA/greedy/brute-force + RL battery experiments
make figures                  # regenerate all reports/figures/*.png
make monitor                   # drift + latency + MAPE snapshot
make report                     # daily intelligence report (JSON/HTML/MD)
make dashboard                   # streamlit run app/dashboard.py
make api                          # uvicorn aqiaf.api.main:app --port 8000
docker compose up                  # containerized API + dashboard
```

Or run the whole thing: `make pipeline-all`.

## Persistent Storage

Predictions, anomalies, user feedback, model events and system events are stored in
SQLite (`data/aqiaf.db`, override with `DATABASE_URL`) with versioned migrations
(`aqiaf.storage.db`). Query via `GET /history/{table}` and `GET /feedback/summary`.

## Monitoring & Retraining

A measured end-to-end drift -> retrain -> gated-promotion experiment (with a no-shift
control and its caveats) is in MODEL_CARD.md; reproduce with
`python pipelines/drift_retrain_demo.py`.


`pipelines/monitor.py` computes real drift (PSI/KS), recent MAPE, and inference latency. Retraining (`pipelines/retrain.py`) is **evidence-gated**: it only trains and attempts to promote a new candidate if drift severity is at least MODERATE *and* recent MAPE has degraded materially versus a reference — never on a fixed schedule, and never auto-promoted over a better existing production model (`aqiaf.models.adaptive_engine.decide_retraining`, enforced by the registry's `promote()`).

## Ablation Study

Real, measured contribution of each pipeline stage (same walk-forward folds throughout):

| Stage | Features | MAE (kW) | MAPE (%) |
|---|---|---|---|
| 1. Calendar features only (linear) | 13 | 16.87 | 30.08 |
| 2. + lag/rolling/exogenous features (linear) | 41 | 7.08 | 14.21 |
| 3. + ensemble (random forest) | 41 | 5.11 | 8.54 |
| 4. + gradient boosting (XGBoost) | 41 | **4.98** | **8.12** |
| 5. + neural net (MLP) | 41 | 5.66 | 9.25 |

More complexity did **not** monotonically help — the MLP is worse than XGBoost here, reported as-is rather than omitted. Full detail: `reports/experiments/ablation_study.json`, `reports/figures/10_ablation_study.png`.

## Explainability

SHAP `TreeExplainer` on the production XGBoost model. Top global drivers (real, computed): `load_kw_rollmean_3`, `load_kw_lag_1`, `temperature_c`, `heating_degree`, `day_of_week` — all physically sensible for a load-forecasting task. See `reports/figures/11_shap_global_importance.png` and `pipelines/explain.py`.

## Security

Real, working API-key authentication and rate limiting (not just documented intentions):

- Set `API_KEY` in `.env` → every route except `/health` requires a matching `X-API-Key` header (401 otherwise). Unset by default (local/offline use).
- `/predict` and `/analyze` are rate-limited via `slowapi` (default `60/minute`, per client IP).
- `/analytics/query` accepts ad-hoc SQL but rejects anything that isn't a plain `SELECT`/`WITH` statement.

All three are verified by real tests (`tests/integration/test_api_endpoints.py`, `tests/unit/test_analytics.py`), not just asserted in prose. See `SECURITY.md` for what's still needed before exposing this beyond localhost (TLS termination, secrets-manager key rotation).

## Data Analytics Layer

A real DuckDB-backed SQL layer queries the Parquet dataset directly (no separate load step) — `aqiaf.data.analytics`, exposed via `/analytics/daily-summary`, `/analytics/hourly-profile`, `/analytics/top-anomaly-days`, and a guarded ad-hoc `/analytics/query` endpoint.

## Testing

```
52 passed — tests/unit (34), tests/integration (3 files, incl. 10 real FastAPI TestClient calls), tests/e2e (1), tests/data (1)
```

Covers: leakage-safety of lag/rolling features, schema/quality/drift validation, anomaly detection against ground truth (including the leakage-safe holdout path), risk-score bounds, the registry's promotion-gating logic, real API endpoint behavior (including a genuine 401→200 auth check), and the DuckDB analytics guard against non-SELECT statements.

## Project Limitations

Stated plainly, not buried:

- **Dataset is synthetic** (sandbox network restriction) — see `DATA_SOURCES.md`.
- **No LSTM/GRU/Transformer** — PyTorch could not be installed (disk quota) — see ADR-005.
- **Anomaly precision is modest** even after threshold tuning (0.57 best measured) — the ensemble is intentionally sensitive given a 0.52% base anomaly rate.
- **RL agent achieved only a small, noisy effect** on a proper 30-day held-out evaluation (+0.10% ± 0.90% savings, positive on 57% of days) — reported as a real, close-to-zero finding rather than a flattering single-day result; see `docs/research/quantum_experiments.md`.
- **Hyperparameter tuning underperformed hand-set defaults** by 7.66% on an independent holdout with a 25-candidate search budget — reported rather than omitted; see `MODEL_CARD.md`.
- **No quantum advantage observed** at any scale this sandbox could simulate — by design, this project never claims otherwise.

## Research Opportunities & Roadmap

See `docs/research/quantum_experiments.md`'s "Future Research Directions" — vectorizing the VQC forward pass, scaling QAOA past brute-force-tractable sizes, adding a real LSTM/Transformer once PyTorch is available, multi-day RL evaluation, and a quantum-kernel-based alternative to the variational classifier.

## Citation

See `CITATION.cff`.

## License

Apache License 2.0 — see `LICENSE`. Dataset license: see `DATA_SOURCES.md` (synthetic, generated by this project, same Apache 2.0 license). No third-party datasets are currently bundled.
