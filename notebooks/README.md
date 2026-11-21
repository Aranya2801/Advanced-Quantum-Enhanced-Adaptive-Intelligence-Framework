# Notebooks

These notebooks are thin, reproducible wrappers around the pipeline modules
in `src/aqiaf/` and `pipelines/` — the modules are the source of truth (and
what's tested); the notebooks exist for interactive exploration.

- `01_exploratory_data_analysis.ipynb` — load the dataset, inspect
  distributions/seasonality (mirrors `scripts/generate_figures.py` figures 1–3)
- `02_feature_engineering.ipynb` — walk through `aqiaf.features.engineer`
- `03_model_benchmarking.ipynb` — run `aqiaf.forecasting.models.run_benchmark`
  interactively
- `04_anomaly_detection.ipynb` — run `aqiaf.anomaly.detector.detect` and
  inspect flagged points
- `05_time_series_analysis.ipynb` — seasonality/stationarity diagnostics
- `06_quantum_experiments.ipynb` — run `aqiaf.quantum.vqc` and
  `aqiaf.optimization.battery_schedule` interactively
- `07_explainability.ipynb` — SHAP walkthrough via `aqiaf.explainability.shap_explain`

Given this project's "no fabricated results" policy, these notebooks are
intentionally NOT included pre-executed with baked-in output cells in this
zip (a stale, un-rerun notebook output is itself a form of fabricated
result). Run them locally with `jupyter lab` after `make setup && make ingest`
to get real, current output.
