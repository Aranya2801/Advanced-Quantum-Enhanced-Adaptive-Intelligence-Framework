# Architecture Decision Records (ADRs)

## ADR-001: Domain — smart-building energy intelligence

**Decision**: build the platform around building-level electrical load
forecasting, anomaly detection, and battery-schedule optimization.

**Why**: this domain naturally exercises every capability the project
requires — time-series forecasting, anomaly detection with labelable ground
truth, a small combinatorial optimization problem suited to QAOA, a clean
discrete-action RL environment (battery charge/discharge), and an
explainable, risk-scored decision layer — without requiring exotic or
hard-to-source data.

**Alternatives considered**: financial time series (rejected — anomaly
"ground truth" is ambiguous/contested; risk of appearing to give trading
advice), IoT sensor networks (rejected — less natural optimization/RL tie-in
than energy scheduling), retail demand forecasting (rejected — weaker
narrative link to a physical optimization problem like battery scheduling).

## ADR-002: Synthetic dataset instead of a bundled/downloaded real dataset

**Decision**: generate a documented, seeded synthetic dataset rather than
bundle a real one or fabricate a "real" data source.

**Why**: this sandbox's network access is restricted to package registries
and cannot reach general dataset hosts. The alternative to synthetic data
here was either (a) silently using a tiny embedded CSV and implying it was
representative, or (b) fabricating dataset provenance — both violate the
project's own "no fake results" requirement. A documented synthetic
generator with injected, labeled anomalies is strictly more honest and, as a
side benefit, gives exact ground truth for anomaly-detection evaluation that
most real datasets lack.

**Consequence**: all metrics in this repository describe model behavior on
synthetic data. See MODEL_CARD.md's "out of scope" section.

## ADR-003: XGBoost as the production forecasting model

**Decision**: register XGBoost (not SARIMA, not the MLP, not random forest)
as the production model.

**Why**: measured walk-forward MAE (4.94 kW) and MAPE (8.05%) were the best
of all six models benchmarked, by a small but consistent margin over random
forest (5.17 kW) and the MLP (5.18 kW) — see MODEL_CARD.md. Training time
(1.7s) is also far cheaper than random forest (24s) for comparable accuracy,
which matters for the retraining pipeline's iteration speed.

**Alternatives considered**: random forest (close second, slower to train);
MLP neural net (competitive but slightly worse and requires feature scaling,
adding a pipeline dependency); SARIMA (rejected for production — univariate,
and its 3-week fitting window made it the worst performer here); an
LSTM/Transformer (not evaluated — see ADR-005).

## ADR-004: Local file/SQLite-backed MLOps stack instead of hosted services

**Decision**: MLflow with a local SQLite backend, a JSON+joblib model
registry, and SQLite for application data — no hosted tracking server,
managed database, or cloud object store required to run the full loop.

**Why**: the project's offline-first requirement (Section 36 of the original
brief) — a new developer should be able to clone, install, and run the
entire pipeline without provisioning any paid service or external account.
MLflow's default file-store backend was tried first and rejected (see
ADR-006) in favor of a local SQLite URI, which MLflow itself now recommends.

**Alternatives considered**: a hosted MLflow tracking server (rejected —
breaks offline-first); a real model registry service like SageMaker Model
Registry (rejected for the same reason, though the registry module's
interface — register/promote/get_production — is intentionally small enough
to swap for one later without touching calling code).

## ADR-005: No LSTM/Transformer forecasting model

**Decision**: use a scikit-learn MLPRegressor as the "neural network"
comparator instead of a recurrent or attention-based sequence model.

**Why**: PyTorch's CPU wheel could not be installed in this sandbox — the
install failed with `OSError: [Errno 28] No space left on device` on first
attempt, and after clearing ~700MB of pip cache there still wasn't
comfortable headroom to install and run torch on top of the rest of this
project's dependencies (xgboost, mlflow, streamlit, shap, pennylane, scipy,
statsmodels). Substituting a feed-forward MLP kept the "advanced model"
requirement honestly satisfiable (a real neural network, really trained and
evaluated) instead of either skipping the requirement or faking a result.
This is recorded as a limitation, not smoothed over — see MODEL_CARD.md and
the ablation study, where the MLP is in fact the *worst* of the tree/neural
models on this dataset, an outcome that would very plausibly also hold for a
small LSTM without substantially more data and tuning budget than this
session allows.

**Consequence / future work**: documented in
`docs/research/quantum_experiments.md`'s Future Research section.

## ADR-006: MLflow SQLite backend instead of the default file store

**Decision**: `MLFLOW_TRACKING_URI` defaults to `sqlite:///mlruns.db`.

**Why**: MLflow's plain file-store backend (`file:./mlruns`) raised
`MlflowException: The filesystem tracking backend ... is in maintenance
mode` on the installed MLflow version, refusing to write further data unless
explicitly overridden. Rather than set the escape-hatch environment variable
to keep using a backend MLflow itself is deprecating, this project switched
to the SQLite backend MLflow recommends, which also has the side benefit of
being a single portable file.

## ADR-007: Linear, interpretable risk-scoring formula instead of a learned risk model

**Decision**: `risk = w1*anomaly + w2*uncertainty + w3*drift + w4*(1-reliability)`,
a fixed-weight linear combination (see `src/aqiaf/risk/risk_engine.py`).

**Why**: this is a decision-support system whose output needs to be
explainable to a human operator making real operational calls (e.g.,
"should we send someone to check on this equipment?"). A learned risk model
(e.g., a second-stage classifier trained on operator feedback) would likely
fit historical operator judgment better, but would reintroduce the same
explainability problem the project is trying to solve at the forecast/anomaly
layer. The linear formulation is deliberately legible: every component and
weight is inspectable and can be tuned without retraining a model.

**Alternatives considered**: a learned meta-model over the same features
(rejected for now — no real operator feedback loop exists yet to train
one on; the `/feedback` API endpoint exists specifically to start collecting
that data for a future version of this decision).
