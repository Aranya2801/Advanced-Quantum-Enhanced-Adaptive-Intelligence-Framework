"""Anomaly detection engine combining statistical, Isolation Forest, Local
Outlier Factor, and a neural-network autoencoder reconstruction-error signal
into a single ensemble anomaly score, with data-driven threshold selection.

AUTOENCODER NOTE: implemented as a scikit-learn MLPRegressor trained to
reconstruct its own (scaled) input — i.e. y_train = X_train. This is a
genuine autoencoder (bottleneck hidden layer, reconstruction-error scoring)
built without PyTorch/TensorFlow, since neither could be installed in this
sandbox (see forecasting/models.py for the disk-space note). Reconstruction
error on held-out data is the anomaly signal, exactly as a deep autoencoder
would be used, just with a shallower/simpler architecture.

THRESHOLD SELECTION: rather than a fixed 0.4 cutoff, `find_best_threshold`
sweeps the precision-recall curve against ground truth and reports the
F1-maximizing threshold — used by pipelines/train.py to log a tuned operating
point instead of an arbitrary one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)

ANOMALY_FEATURES = [
    "load_kw",
    "temperature_c",
    "occupancy_ratio",
]


@dataclass
class AnomalyResult:
    scores: np.ndarray  # ensemble score in [0, 1], higher = more anomalous
    statistical_flag: np.ndarray
    iforest_flag: np.ndarray
    lof_flag: np.ndarray
    autoencoder_error: np.ndarray
    severity: np.ndarray  # LOW / MEDIUM / HIGH / CRITICAL


def _statistical_zscore(series: pd.Series, window: int = 168, z_thresh: float = 3.5) -> np.ndarray:
    roll_mean = series.rolling(window, min_periods=24).mean()
    roll_std = series.rolling(window, min_periods=24).std().replace(0, np.nan)
    z = (series - roll_mean).abs() / roll_std
    return (z.fillna(0) > z_thresh).to_numpy()


def _autoencoder_reconstruction_error(X: np.ndarray, seed: int = 42) -> np.ndarray:
    """Train a bottleneck MLP autoencoder (n_features -> 4 -> n_features) on a
    random 70% subsample (treated as 'mostly normal' training data, standard
    autoencoder-anomaly-detection practice), then score reconstruction error
    on the full dataset."""
    train_idx, _ = train_test_split(np.arange(len(X)), train_size=0.7, random_state=seed)
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(8, 4, 8),
        activation="tanh",
        solver="adam",
        alpha=1e-4,
        max_iter=300,
        early_stopping=True,
        random_state=seed,
    )
    autoencoder.fit(X[train_idx], X[train_idx])
    reconstructed = autoencoder.predict(X)
    error = np.mean((X - reconstructed) ** 2, axis=1)
    return error


def detect(
    df: pd.DataFrame, contamination: float = 0.03, seed: int = 42, use_autoencoder: bool = True
) -> AnomalyResult:
    features = df[ANOMALY_FEATURES].copy()
    features["load_dev_24h"] = df["load_kw"] - df["load_kw"].rolling(24, min_periods=1).mean()
    X = StandardScaler().fit_transform(features.fillna(0))

    iforest = IsolationForest(contamination=contamination, random_state=seed, n_estimators=200)
    iforest_pred = iforest.fit_predict(X)
    iforest_score = -iforest.score_samples(X)
    iforest_flag = iforest_pred == -1

    lof = LocalOutlierFactor(n_neighbors=35, contamination=contamination)
    lof_pred = lof.fit_predict(X)
    lof_score = -lof.negative_outlier_factor_
    lof_flag = lof_pred == -1

    stat_flag = _statistical_zscore(df["load_kw"])

    if use_autoencoder:
        ae_error = _autoencoder_reconstruction_error(X, seed=seed)
    else:
        ae_error = np.zeros(len(X))

    def _norm(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        lo, hi = np.percentile(s, [1, 99])
        return np.clip((s - lo) / max(1e-9, hi - lo), 0, 1)

    if use_autoencoder:
        ensemble = (
            0.28 * _norm(iforest_score)
            + 0.27 * _norm(lof_score)
            + 0.20 * stat_flag.astype(float)
            + 0.25 * _norm(ae_error)
        )
    else:
        ensemble = (
            0.35 * _norm(iforest_score) + 0.35 * _norm(lof_score) + 0.30 * stat_flag.astype(float)
        )

    severity = np.select(
        [ensemble >= 0.85, ensemble >= 0.65, ensemble >= 0.4],
        ["CRITICAL", "HIGH", "MEDIUM"],
        default="LOW",
    )

    logger.info(
        "Anomaly ensemble flagged %d/%d points (%.2f%%) as MEDIUM+ (autoencoder=%s)",
        int((ensemble >= 0.4).sum()),
        len(df),
        100 * (ensemble >= 0.4).mean(),
        use_autoencoder,
    )

    return AnomalyResult(
        scores=ensemble,
        statistical_flag=stat_flag,
        iforest_flag=iforest_flag,
        lof_flag=lof_flag,
        autoencoder_error=ae_error,
        severity=severity,
    )


def find_best_threshold(scores: np.ndarray, y_true: pd.Series) -> dict:
    """Sweep thresholds and report the F1-maximizing operating point, plus
    the full precision/recall curve data (for plotting).

    NOTE ON LEAKAGE: this function itself is a pure threshold sweep against
    whatever (scores, y_true) it's given — it doesn't leak anything on its
    own. The leakage risk is at the CALL SITE: tuning the threshold and then
    reporting its F1 on the SAME data it was tuned on overstates performance.
    `find_best_threshold_holdout` below fixes this by tuning on one chronological
    split and evaluating on a disjoint one; prefer it over calling this
    function directly on your full evaluation set.
    """
    from sklearn.metrics import precision_recall_curve

    y_true_arr = y_true.astype(int).to_numpy()
    precisions, recalls, thresholds = precision_recall_curve(y_true_arr, scores)
    f1s = np.where(
        (precisions + recalls) > 0,
        2 * precisions * recalls / (precisions + recalls + 1e-12),
        0,
    )
    best_idx = int(np.argmax(f1s[:-1])) if len(thresholds) > 0 else 0
    best_threshold = float(thresholds[best_idx]) if len(thresholds) > 0 else 0.5
    return {
        "best_threshold": round(best_threshold, 4),
        "best_f1": round(float(f1s[best_idx]), 4),
        "best_precision": round(float(precisions[best_idx]), 4),
        "best_recall": round(float(recalls[best_idx]), 4),
        "precisions": precisions.tolist(),
        "recalls": recalls.tolist(),
    }


def find_best_threshold_holdout(
    scores: np.ndarray, y_true: pd.Series, train_frac: float = 0.7
) -> dict:
    """Leakage-safe threshold selection: tune the F1-optimal threshold on a
    chronological TRAIN split, then evaluate that fixed threshold on a
    disjoint chronological TEST split (never seen during tuning). This is
    the rigorous version — reporting F1 from `find_best_threshold` on the
    same data it was tuned on would overstate real-world performance,
    since it implicitly fits to that data's specific noise/anomaly pattern.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    n = len(scores)
    split = int(n * train_frac)
    scores_train, scores_test = scores[:split], scores[split:]
    y_train, y_test = y_true.iloc[:split], y_true.iloc[split:]

    tuned_on_train = find_best_threshold(scores_train, y_train)
    threshold = tuned_on_train["best_threshold"]

    y_test_arr = y_test.astype(int).to_numpy()
    y_pred_test = (scores_test >= threshold).astype(int)

    test_metrics = {
        "threshold_selected_on_train": threshold,
        "test_precision": round(
            float(precision_score(y_test_arr, y_pred_test, zero_division=0)), 4
        ),
        "test_recall": round(float(recall_score(y_test_arr, y_pred_test, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_test_arr, y_pred_test, zero_division=0)), 4),
        "n_train": split,
        "n_test": n - split,
        "n_test_anomalies": int(y_test_arr.sum()),
    }
    try:
        test_metrics["test_roc_auc"] = round(float(roc_auc_score(y_test_arr, scores_test)), 4)
    except ValueError:
        test_metrics["test_roc_auc"] = None
    return test_metrics


def evaluate_against_ground_truth(
    result: AnomalyResult, y_true: pd.Series, threshold: float = 0.4
) -> dict:
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    y_pred = (result.scores >= threshold).astype(int)
    y_true_arr = y_true.astype(int).to_numpy()
    metrics = {
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true_arr, result.scores))
    except ValueError:
        metrics["roc_auc"] = None
    return metrics
