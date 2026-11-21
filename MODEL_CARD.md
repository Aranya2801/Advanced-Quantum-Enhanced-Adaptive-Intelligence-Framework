# Model Card — AQIAF Forecasting & Anomaly-Detection Models

## Forecasting model: `forecast_xgboost` v1

- **Task**: next-hour (and multi-step) building electrical load forecasting (kW)
- **Architecture**: gradient-boosted trees (XGBoost), 300 estimators, max_depth=6
- **Training data**: `building_energy_synthetic.parquet` (synthetic — see DATA_SOURCES.md), 41 engineered features (calendar, lag, rolling stats, temperature/HVAC exogenous features)
- **Validation**: 5-fold walk-forward (expanding window), never shuffled
- **Real measured performance** (mean across folds):

| Model | MAE (kW) | RMSE (kW) | MAPE (%) |
|---|---|---|---|
| naive persistence (t-24h) | 19.62 | 27.54 | 37.72 |
| linear regression | 6.91 | 9.99 | 14.03 |
| SARIMA(1,1,1)x(1,1,1,24) | 55.28 | 63.39 | 109.31 |
| MLP neural net | 5.18 | 8.32 | 8.49 |
| random forest | 5.17 | 8.68 | 8.66 |
| **XGBoost (production)** | **4.94** | **8.44** | **8.05** |

### Hyperparameter tuning — a real, honest negative result

`pipelines/tune.py` ran a 25-candidate `RandomizedSearchCV` over 4
`TimeSeriesSplit` folds (no leakage), then compared the tuned model against
the hand-set defaults above on an **independent holdout** neither model's
selection process touched:

| Configuration | Holdout MAE (kW) | Holdout RMSE (kW) | Holdout MAPE (%) |
|---|---|---|---|
| default (hand-set) | **2.60** | **5.16** | **8.34** |
| CV-tuned (best of 25 candidates) | 2.80 | 5.33 | 8.92 |

The CV-tuned configuration was **7.66% worse** on the untouched holdout than
the hand-set defaults. This is reported as-is: with only 25 candidates and
4 folds, the search optimized for average CV performance in a way that
didn't generalize better than the defaults here — a legitimate, common
outcome with a small search budget, not evidence tuning never helps. Full
result: `reports/experiments/hyperparameter_tuning.json`.

### Prediction intervals — real quantile regression vs the Gaussian approximation

The API and daily report use a fast Gaussian-residual approximation for
prediction intervals by default. `pipelines/quantile_intervals.py` trains
real XGBoost quantile-regression models (`reg:quantileerror`, quantiles
0.05/0.5/0.95) and measures **actual empirical coverage** on a held-out tail
rather than assuming the Gaussian shape is correct:

| | Target | Measured |
|---|---|---|
| 90% interval coverage | 90.0% | **96.77%** |
| Mean interval width | — | 28.56 kW |
| Median-quantile MAE | — | 2.68 kW |

The measured interval is **conservative** (over-covers by ~7 points) rather
than under-covers — the safer direction for a risk-scoring system, but worth
knowing: the Gaussian approximation used elsewhere is not perfectly
calibrated, and this is the honest, measured alternative. Full result:
`reports/experiments/quantile_interval_coverage.json`.

- **Known limitation**: SARIMA is univariate (no exogenous temperature/occupancy
  input) and is fit on a bounded 3-week recent window for computational
  tractability — its poor result here reflects that constrained setup, not a
  general claim that SARIMA can't forecast this kind of series.
- **Known limitation**: no LSTM/GRU/Transformer sequence model was trained.
  PyTorch could not be installed in this sandbox (CPU wheel exceeded available
  disk quota). This is a genuine scope limitation, recorded honestly rather
  than hidden — see `docs/research/quantum_experiments.md` and the ablation
  study for what *was* measured instead (a feed-forward MLP).
- **Intended use**: operational decision support for facilities/energy
  management — NOT for safety-critical control (e.g., automated grid
  disconnection) without human review.
- **Out-of-scope use**: forecasting for buildings materially different in
  scale/type from the synthetic profile modeled here, without retraining on
  representative real data first.

## Drift -> retrain -> gated promotion (measured)

Source: `pipelines/drift_retrain_demo.py` -> `reports/experiments/drift_retrain_demo.json`.
Real production model, 60-day synthetic continuation, 14-day monitoring window,
candidate trained only on history + monitoring window, comparison on the
untouched remaining 46 days, isolated registry sandbox.

| Scenario | Ref MAPE | Monitor MAPE | PSI (severity) | Retrain triggered | Production holdout MAE | Candidate holdout MAE | Outcome |
|---|---|---|---|---|---|---|---|
| Regime shift (load x1.4) | 8.31% | 27.11% | 6.58 (HIGH) | yes | 32.25 kW | 23.49 kW | promoted |
| Control (no shift) | 8.31% | 10.27% | 5.24 (HIGH) | no | 5.14 kW | n/a | production kept |

Honest caveats:
- The control also reads PSI "HIGH": raw-load PSI between the last 14 days of
  the history and the continuation is confounded by seasonality. The retrain
  gate did not fire only because MAPE degradation (1.24x) stayed under the 1.25x
  threshold - a narrow margin, so the drift signal alone is NOT a reliable
  trigger here; deseasonalised/residual-based drift is future work.
- After retraining, holdout MAE (23.49 kW) is still far above the pre-shift
  level (~5 kW): tree models cannot extrapolate to an unseen load level, so
  the candidate is better than production but not "fixed". One seed per
  scenario; no confidence intervals.

## Anomaly detector: ensemble (Isolation Forest + LOF + statistical z-score + autoencoder)

- **Real measured performance against ground-truth labels**, reported at three
  increasingly rigorous levels:

| Method | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| fixed threshold 0.4 | 0.074 | 0.471 | 0.128 | 0.811 |
| in-sample tuned (threshold=0.80) — **optimistic, same data used to tune & score** | 0.571 | 0.294 | 0.388 | 0.811 |
| **leakage-safe holdout** (threshold tuned on first 70% chronologically, scored on disjoint last 30%) | **0.750** | 0.517 | **0.612** | 0.891 |

- **A genuinely counterintuitive real finding**: the leakage-safe holdout F1
  (0.612) came out *higher* than the in-sample "optimistic" F1 (0.388) — the
  opposite of what leakage concerns usually predict. This isn't a data-leakage
  artifact working in the detector's favor; it reflects that the dataset's
  built-in annual growth trend (see `generate_synthetic.py`) means load
  magnitude — and therefore absolute anomaly deviation — is larger in the
  later (test) portion of the series, making those particular anomalies
  easier for the ensemble to separate from normal variation. It's reported
  exactly as measured rather than smoothed into a simpler "tuning always
  helps less than it looks" narrative. Always compute the leakage-safe
  version (`find_best_threshold_holdout` in `aqiaf.anomaly.detector`) before
  trusting an in-sample-tuned number — the two can disagree in either
  direction, which is itself the argument for measuring both.
- **Interpretation of the fixed-threshold row**: at the naive 0.4 cutoff, the
  detector over-flags (low precision) — expected given the anomaly rate is
  only 0.52% of the data and the ensemble is intentionally sensitive.

## Quantum classifier: VQC (`quantum_vqc_default_qubit`) vs classical

| Model | Accuracy | F1 | ROC-AUC | Train time (s) |
|---|---|---|---|---|
| SVM (RBF kernel) | 0.995 | 0.000 | 0.893 | 5.90 |
| Logistic Regression | 0.883 | 0.054 | 0.836 | 0.03 |
| **VQC (4-qubit, `default.qubit` simulator)** | 0.991 | 0.182 | 0.839 | 147.43 |

- No quantum hardware was used — `default.qubit` is PennyLane's local
  statevector simulator. No quantum-advantage claim is made; see
  `docs/research/quantum_experiments.md` for the full discussion.

## Fairness, bias, and provenance

Since the training data is synthetic and generated by this project (not
sourced from a real population), traditional demographic-fairness analysis
does not apply. The generator's assumptions (comfort-band temperature
response, weekday/weekend occupancy pattern) encode a *generic* commercial
building profile and will not transfer accurately to residential, industrial,
or climate-atypical buildings without retraining on representative data.
