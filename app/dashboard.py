"""AQIAF Streamlit Dashboard.

Run:  streamlit run app/dashboard.py

Every number shown is read from real artifacts on disk (data/raw parquet,
reports/experiments/*.json produced by pipelines/train.py, and the
registered production model) — nothing is hardcoded into the UI.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from aqiaf.anomaly.detector import detect
from aqiaf.config.settings import SETTINGS
from aqiaf.data.validate import detect_drift, validate_quality
from aqiaf.features.engineer import build_feature_frame, feature_columns
from aqiaf.mlops.registry import _load_manifest, get_production_model_path
from aqiaf.models.adaptive_engine import build_recommendation
from aqiaf.monitoring.monitor import compute_recent_mape
from aqiaf.risk.risk_engine import compute_risk

st.set_page_config(page_title="AQIAF — Adaptive Intelligence", layout="wide")

EXP = SETTINGS.paths.experiments


@st.cache_data
def load_data():
    return pd.read_parquet(SETTINGS.paths.data_raw / "building_energy_synthetic.parquet")


@st.cache_resource
def load_model():
    path = get_production_model_path("forecast_xgboost")
    return joblib.load(path) if path else None


def load_json(name):
    p = EXP / name
    return json.loads(p.read_text()) if p.exists() else None


df = load_data()
model = load_model()

st.title("Advanced Quantum-Enhanced Adaptive Intelligence Framework")
st.caption(
    "Smart-building energy forecasting, anomaly detection, quantum-vs-classical optimization, and adaptive decisioning. Dataset is synthetic and documented — see DATA_SOURCES.md."
)

tabs = st.tabs(
    [
        "Executive Overview",
        "Forecasting",
        "Anomaly Center",
        "Model Intelligence",
        "Quantum Lab",
        "MLOps",
        "Decision Center",
    ]
)

# ---------- Executive Overview ----------
with tabs[0]:
    quality = validate_quality(df)
    mid = len(df) // 2
    drift = detect_drift(df["load_kw"].iloc[:mid], df["load_kw"].iloc[mid:])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data Quality", f"{quality.quality_score*100:.1f}%")
    c2.metric("Data Drift", drift["severity"])
    c3.metric("Rows Monitored", f"{len(df):,}")
    c4.metric("Labeled Anomalies", int(df["is_anomaly"].sum()))

    fig = px.line(df.tail(24 * 14), x="timestamp", y="load_kw", title="Load — last 14 days")
    st.plotly_chart(fig, use_container_width=True)

# ---------- Forecasting ----------
with tabs[1]:
    st.subheader("Model Benchmark (walk-forward validation, 5 folds)")
    bench = load_json("forecast_benchmark.json")
    if bench:
        bdf = pd.DataFrame(bench)
        st.dataframe(bdf, use_container_width=True)
        fig = px.bar(
            bdf, x="model", y="mae", title="Mean Absolute Error by model (lower is better)"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run `python pipelines/train.py` to generate benchmark results.")

    if model is not None:
        feat = build_feature_frame(df)
        cols = feature_columns(feat)
        horizon = st.slider("Forecast horizon (hours)", 6, 72, 24)
        tail = feat.tail(horizon)
        preds = model.predict(tail[cols].to_numpy())
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tail["timestamp"], y=tail["load_kw"], name="actual"))
        fig.add_trace(go.Scatter(x=tail["timestamp"], y=preds, name="predicted"))
        fig.update_layout(title="Forecast vs actual (most recent window)")
        st.plotly_chart(fig, use_container_width=True)

# ---------- Anomaly Center ----------
with tabs[2]:
    result = detect(df, contamination=SETTINGS.anomaly_contamination)
    out = df.copy()
    out["anomaly_score"] = result.scores
    out["severity"] = result.severity

    metrics = load_json("anomaly_metrics.json")
    if metrics:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision", f"{metrics['precision']:.3f}")
        c2.metric("Recall", f"{metrics['recall']:.3f}")
        c3.metric("F1", f"{metrics['f1']:.3f}")
        c4.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}" if metrics["roc_auc"] else "n/a")
        st.caption("Evaluated against synthetic ground-truth anomaly labels.")

    fig = px.scatter(
        out.tail(2000),
        x="timestamp",
        y="load_kw",
        color="severity",
        title="Anomaly severity — last 2000 hours",
        color_discrete_map={
            "LOW": "#cccccc",
            "MEDIUM": "#fdae61",
            "HIGH": "#f46d43",
            "CRITICAL": "#d73027",
        },
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top flagged points")
    flagged = out[out["severity"].isin(["HIGH", "CRITICAL"])].sort_values(
        "anomaly_score", ascending=False
    )
    st.dataframe(
        flagged[["timestamp", "load_kw", "anomaly_score", "severity", "anomaly_type"]].head(20)
    )

# ---------- Model Intelligence ----------
with tabs[3]:
    manifest = _load_manifest()
    st.subheader("Model Registry")
    if manifest["models"]:
        st.dataframe(
            pd.DataFrame(manifest["models"])[
                ["name", "version", "stage", "metrics", "registered_at"]
            ]
        )
    else:
        st.info("No models registered yet — run pipelines/train.py then pipelines/evaluate.py.")

    snap = load_json("monitoring_snapshot.json")
    if snap:
        c1, c2, c3 = st.columns(3)
        c1.metric("Recent MAPE", f"{snap['recent_mape']:.2f}%")
        c2.metric("Inference latency (median)", f"{snap['prediction_latency_ms']:.2f} ms")
        c3.metric("PSI (drift)", f"{snap['drift']['psi']:.3f}")

# ---------- Quantum Lab ----------
with tabs[4]:
    st.subheader("Classical vs Quantum — anomaly classification")
    st.caption(
        "Runs on PennyLane's local `default.qubit` simulator — no quantum hardware involved, "
        "no quantum-advantage claim made. See docs/research/quantum_experiments.md for full discussion."
    )
    qbench = load_json("quantum_benchmark.json")
    if qbench:
        qdf = pd.DataFrame(qbench)
        st.dataframe(qdf, use_container_width=True)
        fig = px.bar(
            qdf,
            x="model",
            y=["accuracy", "f1", "roc_auc"],
            barmode="group",
            title="Quality metrics: classical vs quantum",
        )
        st.plotly_chart(fig, use_container_width=True)
        fig2 = px.bar(
            qdf,
            x="model",
            y="train_seconds",
            title="Training time (seconds) — log scale",
            log_y=True,
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Run `python pipelines/train.py` to generate the quantum benchmark.")

# ---------- MLOps ----------
with tabs[5]:
    st.subheader("MLOps Lifecycle")
    st.markdown(
        "`Development → Validation → Staging → Production`, gated by "
        "`aqiaf.mlops.registry.promote()` which refuses to promote a "
        "candidate that doesn't beat the current production model."
    )
    if manifest["models"]:
        st.json(manifest["models"][-1])
    val_report = load_json("validation_report.json")
    if val_report:
        st.subheader("Latest Data Validation Report")
        st.json(val_report)

# ---------- Decision Center ----------
with tabs[6]:
    if model is not None:
        feat = build_feature_frame(df)
        cols = feature_columns(feat)
        result = detect(df, contamination=SETTINGS.anomaly_contamination)
        recent = feat.tail(300)
        y_pred = model.predict(recent[cols].to_numpy())
        recent_mape = compute_recent_mape(recent["load_kw"].to_numpy(), y_pred)
        mid = len(df) // 2
        d = detect_drift(df["load_kw"].iloc[:mid], df["load_kw"].iloc[mid:])
        latest_pred = float(model.predict(feat[cols].tail(1).to_numpy())[0])
        interval_width = float(recent["load_kw"].std() * 1.64 * 2)

        risk = compute_risk(
            anomaly_score=float(result.scores[-1]),
            prediction_interval_width=interval_width,
            median_load=float(df["load_kw"].median()),
            drift_psi=d["psi"],
            recent_mape=recent_mape,
        )
        rec = build_recommendation(
            forecast_kw=latest_pred,
            risk=risk,
            recent_mape=recent_mape,
            reference_mape=10.0,
            anomaly_active=float(result.scores[-1]) > 0.4,
            drift_severity=d["severity"],
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Next-hour forecast", f"{rec.forecast_kw} kW")
        c2.metric("Risk", f"{rec.risk.risk_score} ({rec.risk.band})")
        c3.metric("Model confidence", f"{rec.model_confidence*100:.1f}%")

        st.subheader("Risk decomposition")
        st.bar_chart(pd.Series(rec.risk.components))

        st.subheader("Recommended actions")
        for a in rec.recommended_actions:
            st.write("• " + a)
    else:
        st.info("Train and promote a production model to see decision-center output.")
