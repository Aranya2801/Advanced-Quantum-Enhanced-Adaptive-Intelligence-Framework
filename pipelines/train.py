"""Pipeline step 3: train + benchmark forecasting models, anomaly detector,
and quantum vs classical anomaly classifier; log everything to MLflow.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow
import pandas as pd

from aqiaf.anomaly.detector import (
    detect,
    evaluate_against_ground_truth,
    find_best_threshold,
    find_best_threshold_holdout,
)
from aqiaf.config.settings import SETTINGS
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.forecasting.models import run_benchmark, train_production_model
from aqiaf.mlops.registry import register_model
from aqiaf.mlops.tracking import tracked_run
from aqiaf.quantum.vqc import prepare_features, run_quantum_vs_classical_benchmark
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.train")


def main():
    df = pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")
    feat = build_feature_frame(df)
    cols = feature_columns(feat)
    X, y = feat[cols], feat["load_kw"]

    exp_dir = SETTINGS.paths.experiments
    exp_dir.mkdir(parents=True, exist_ok=True)

    # --- Forecasting benchmark ---
    with tracked_run("forecasting", "walk_forward_benchmark", {"n_folds": 5}):
        bench = run_benchmark(X, y, n_folds=5, seed=SETTINGS.random_seed)
        summary = bench.groupby("model")[["mae", "rmse", "mape"]].mean().reset_index()
        for _, row in summary.iterrows():
            mlflow.log_metric(f"{row['model']}_mae", row["mae"])
            mlflow.log_metric(f"{row['model']}_rmse", row["rmse"])
            mlflow.log_metric(f"{row['model']}_mape", row["mape"])
        bench.to_csv(exp_dir / "forecast_benchmark_folds.csv", index=False)
        summary.to_json(exp_dir / "forecast_benchmark.json", orient="records", indent=2)
        logger.info("Forecast benchmark:\n%s", summary.to_string())

    # --- Train + register production forecasting model ---
    production_model = train_production_model(X, y, seed=SETTINGS.random_seed)
    best_row = summary.loc[summary["mae"].idxmin()]
    register_model(
        production_model,
        name="forecast_xgboost",
        version="1",
        metrics={
            "mae": float(best_row["mae"]),
            "rmse": float(best_row["rmse"]),
            "mape": float(best_row["mape"]),
        },
        stage="development",
    )

    # --- Anomaly detection ---
    with tracked_run(
        "anomaly_detection", "ensemble_detector", {"contamination": SETTINGS.anomaly_contamination}
    ):
        anomaly_result = detect(
            df, contamination=SETTINGS.anomaly_contamination, seed=SETTINGS.random_seed
        )
        anomaly_metrics = evaluate_against_ground_truth(anomaly_result, df["is_anomaly"])

        # In-sample threshold tuning (optimistic — tuned and evaluated on the
        # same data) reported alongside a leakage-safe train/test-split
        # version, so the gap between them is visible rather than hidden.
        threshold_info = find_best_threshold(anomaly_result.scores, df["is_anomaly"])
        tuned_metrics = evaluate_against_ground_truth(
            anomaly_result, df["is_anomaly"], threshold=threshold_info["best_threshold"]
        )
        holdout_metrics = find_best_threshold_holdout(
            anomaly_result.scores, df["is_anomaly"], train_frac=0.7
        )

        for k, v in anomaly_metrics.items():
            if v is not None:
                mlflow.log_metric(f"anomaly_default_{k}", v)
        for k, v in tuned_metrics.items():
            if v is not None:
                mlflow.log_metric(f"anomaly_insample_tuned_{k}", v)
        for k, v in holdout_metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(f"anomaly_holdout_{k}", v)

        (exp_dir / "anomaly_metrics.json").write_text(
            json.dumps(
                {
                    "default_threshold_0.4": anomaly_metrics,
                    "in_sample_tuned_threshold_OPTIMISTIC": {
                        **tuned_metrics,
                        "threshold": threshold_info["best_threshold"],
                        "warning": "tuned and evaluated on the same data — see holdout_threshold for the honest version",
                    },
                    "holdout_threshold_LEAKAGE_SAFE": holdout_metrics,
                },
                indent=2,
            )
        )
        (exp_dir / "anomaly_pr_curve.json").write_text(json.dumps(threshold_info, indent=2))
        logger.info("Anomaly metrics (default threshold=0.4): %s", anomaly_metrics)
        logger.info(
            "Anomaly metrics (IN-SAMPLE tuned threshold=%.3f, optimistic): %s",
            threshold_info["best_threshold"],
            tuned_metrics,
        )
        logger.info("Anomaly metrics (leakage-safe holdout): %s", holdout_metrics)

    # --- Quantum vs classical anomaly classification ---
    with tracked_run("quantum_ml", "vqc_vs_classical", {"n_qubits": SETTINGS.quantum_n_qubits}):
        Xq, yq = prepare_features(df, anomaly_result.scores)
        qbench = run_quantum_vs_classical_benchmark(Xq, yq, seed=SETTINGS.random_seed)
        qbench.to_json(exp_dir / "quantum_benchmark.json", orient="records", indent=2)
        for _, row in qbench.iterrows():
            mlflow.log_metric(f"{row['model']}_accuracy", row["accuracy"])
            mlflow.log_metric(f"{row['model']}_f1", row["f1"])
            mlflow.log_metric(f"{row['model']}_train_seconds", row["train_seconds"])
        logger.info("Quantum benchmark:\n%s", qbench.to_string())

    logger.info("Training pipeline complete. Artifacts written to %s", exp_dir)


if __name__ == "__main__":
    main()
