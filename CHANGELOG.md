# Changelog

All notable changes to this project are documented here.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/).

## [0.2.0] — Realism & robustness

### Added
- Regime-shift continuation of the synthetic series (`generate_regime_shift_continuation`)
  and `pipelines/drift_retrain_demo.py`: an end-to-end drift -> retrain ->
  gated-promotion experiment with a no-shift control (results in MODEL_CARD.md).
- Persistent SQLite storage (`aqiaf.storage.db`): predictions, anomalies,
  feedback, model events, system events; versioned migrations; new API routes
  `/history/{table}` and `/feedback/summary`. `/feedback` now persists to SQLite.
- Tests: storage/migrations (5), generator regime shift, feedback persistence (52 total).

### Fixed
- Model registry stored absolute artifact paths, so a moved/cloned repo could not
  load its production model (API tests failed after relocating the project).
  Manifests now store file names relative to the models directory.

## [0.1.0] — Initial release

### Added
- Synthetic building-energy dataset generator with labeled anomalies
  (`aqiaf.data.generate_synthetic`).
- Data validation layer: schema checks, quality scoring, PSI/KS drift
  detection (`aqiaf.data.validate`).
- Feature engineering: calendar, lag, rolling-statistics, exogenous
  temperature features, leakage-safe by construction (`aqiaf.features.engineer`).
- Forecasting benchmark: naive persistence, linear regression, random
  forest, XGBoost, SARIMA, MLP neural net, evaluated via walk-forward
  validation (`aqiaf.forecasting.models`).
- Ensemble anomaly detector: Isolation Forest + LOF + statistical z-score +
  MLP-autoencoder reconstruction error, with F1-optimal threshold tuning
  (`aqiaf.anomaly.detector`).
- Quantum components: a PennyLane Variational Quantum Classifier for
  anomaly classification, and a QAOA solver for battery-schedule
  optimization, each benchmarked honestly against classical baselines
  (`aqiaf.quantum.vqc`, `aqiaf.optimization.battery_schedule`).
- Tabular Q-learning battery-scheduling RL agent (`aqiaf.reinforcement_learning.battery_agent`).
- SHAP-based explainability for the production forecasting model
  (`aqiaf.explainability.shap_explain`).
- Documented, linear risk-scoring formula and an adaptive decision/
  recommendation engine (`aqiaf.risk.risk_engine`, `aqiaf.models.adaptive_engine`).
- MLOps: MLflow experiment tracking (SQLite backend), a local model
  registry with development → validation → staging → production promotion
  gates that block worse candidates, and monitoring snapshots
  (`aqiaf.mlops.*`, `aqiaf.monitoring.monitor`).
- FastAPI service exposing health, forecast, anomaly, drift, risk, and
  recommendation endpoints (`aqiaf.api.main`).
- Streamlit dashboard with 7 tabs (Executive Overview, Forecasting,
  Anomaly Center, Model Intelligence, Quantum Lab, MLOps, Decision Center).
- Daily intelligence report generator (JSON/HTML/Markdown outputs).
- Ablation study demonstrating each pipeline stage's real, measured
  contribution to forecast accuracy.
- 23 unit/integration/e2e/data-contract tests, all passing.
- Full documentation set: README, DATA_SOURCES, MODEL_CARD, RESPONSIBLE_AI,
  SECURITY, ADRs, and a quantum-vs-classical research note.

### Known limitations
- Dataset is synthetic (sandbox network restriction — see DATA_SOURCES.md).
- No LSTM/GRU/Transformer model (PyTorch could not be installed — see ADR-005).
- Anomaly detector precision is modest even after threshold tuning (0.57 at
  best measured operating point) — reported honestly in MODEL_CARD.md.
