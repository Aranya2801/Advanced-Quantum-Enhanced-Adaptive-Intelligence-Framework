"""Generate publication-quality figures into reports/figures/, using real
computed data and results (no mocked plots)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from aqiaf.anomaly.detector import detect
from aqiaf.config.settings import SETTINGS
from aqiaf.data.validate import detect_drift
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.mlops.registry import get_production_model_path
from aqiaf.utils.logging_config import get_logger

logger = get_logger("scripts.generate_figures")
FIG_DIR = SETTINGS.paths.figures
FIG_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)


def main():
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")

    # 1. Time series overview
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(df["timestamp"], df["load_kw"], lw=0.5)
    ax.set_title("Building load — full series")
    ax.set_ylabel("kW")
    save(fig, "01_load_timeseries_full")

    # 2. Correlation matrix
    num_cols = ["load_kw", "temperature_c", "occupancy_ratio", "day_of_week"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num_cols)))
    ax.set_xticklabels(num_cols, rotation=45, ha="right")
    ax.set_yticks(range(len(num_cols)))
    ax.set_yticklabels(num_cols)
    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    ax.set_title("Feature correlation matrix")
    save(fig, "02_correlation_matrix")

    # 3. Feature distributions
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, col in zip(axes, ["load_kw", "temperature_c", "occupancy_ratio"], strict=False):
        ax.hist(df[col], bins=50)
        ax.set_title(col)
    fig.suptitle("Feature distributions")
    save(fig, "03_feature_distributions")

    # 4. Forecast vs actual (production model, last 7 days)
    model_path = get_production_model_path("forecast_xgboost")
    if model_path:
        model = joblib.load(model_path)
        feat = build_feature_frame(df)
        cols = feature_columns(feat)
        tail = feat.tail(24 * 7)
        preds = model.predict(tail[cols].to_numpy())
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(tail["timestamp"], tail["load_kw"], label="actual")
        ax.plot(tail["timestamp"], preds, label="predicted", ls="--")
        ax.legend()
        ax.set_title("XGBoost forecast vs actual — last 7 days")
        save(fig, "04_forecast_vs_actual")

    # 5. Forecast benchmark comparison
    bench_path = SETTINGS.paths.experiments / "forecast_benchmark.json"
    if bench_path.exists():
        bench = pd.DataFrame(json.loads(bench_path.read_text()))
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        for ax, metric in zip(axes, ["mae", "rmse", "mape"], strict=False):
            b = bench.sort_values(metric)
            ax.barh(b["model"], b[metric])
            ax.set_title(metric.upper())
        fig.suptitle("Forecasting model benchmark (walk-forward validation)")
        save(fig, "05_forecast_model_benchmark")

    # 6. Anomaly timeline
    result = detect(df, contamination=SETTINGS.anomaly_contamination)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    colors = {"LOW": "#cccccc", "MEDIUM": "#fdae61", "HIGH": "#f46d43", "CRITICAL": "#d73027"}
    tail_n = 3000
    tail_df = df.tail(tail_n).copy()
    tail_sev = result.severity[-tail_n:]
    for sev, c in colors.items():
        mask = tail_sev == sev
        ax.scatter(tail_df["timestamp"][mask], tail_df["load_kw"][mask], s=6, color=c, label=sev)
    ax.legend(markerscale=2)
    ax.set_title("Anomaly severity — last 3000 hours")
    save(fig, "06_anomaly_timeline")

    # 7. Precision-Recall curve for anomaly detector
    pr_path = SETTINGS.paths.experiments / "anomaly_pr_curve.json"
    if pr_path.exists():
        pr = json.loads(pr_path.read_text())
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(pr["recalls"], pr["precisions"])
        ax.scatter(
            [pr["best_recall"]],
            [pr["best_precision"]],
            color="red",
            zorder=5,
            label=f"best F1={pr['best_f1']:.2f} @ t={pr['best_threshold']:.2f}",
        )
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Anomaly detector — precision/recall curve")
        ax.legend()
        save(fig, "07_anomaly_precision_recall_curve")

    # 8. Drift visualization
    mid = len(df) // 2
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(
        df["load_kw"].iloc[:mid], bins=40, alpha=0.5, label="reference (first half)", density=True
    )
    ax.hist(
        df["load_kw"].iloc[mid:], bins=40, alpha=0.5, label="current (second half)", density=True
    )
    d = detect_drift(df["load_kw"].iloc[:mid], df["load_kw"].iloc[mid:])
    ax.set_title(f"Data drift — PSI={d['psi']:.3f} ({d['severity']})")
    ax.legend()
    save(fig, "08_drift_visualization")

    # 9. Quantum vs classical comparison
    q_path = SETTINGS.paths.experiments / "quantum_benchmark.json"
    if q_path.exists():
        qdf = pd.DataFrame(json.loads(q_path.read_text()))
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
        axes[0].bar(qdf["model"], qdf["roc_auc"])
        axes[0].set_title("ROC-AUC")
        axes[0].tick_params(axis="x", rotation=30)
        axes[1].bar(qdf["model"], qdf["train_seconds"])
        axes[1].set_yscale("log")
        axes[1].set_title("Training time (s, log scale)")
        axes[1].tick_params(axis="x", rotation=30)
        fig.suptitle("Classical vs Quantum anomaly classifier")
        save(fig, "09_quantum_vs_classical")

    # 10. Ablation study
    abl_path = SETTINGS.paths.experiments / "ablation_study.json"
    if abl_path.exists():
        abl = pd.DataFrame(json.loads(abl_path.read_text()))
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(abl["stage"], abl["mae"], marker="o")
        ax.set_xticklabels(abl["stage"], rotation=30, ha="right")
        ax.set_title("Ablation study — MAE by pipeline stage (lower is better)")
        ax.set_ylabel("MAE (kW)")
        save(fig, "10_ablation_study")

    logger.info("All figures generated in %s", FIG_DIR)


if __name__ == "__main__":
    main()
