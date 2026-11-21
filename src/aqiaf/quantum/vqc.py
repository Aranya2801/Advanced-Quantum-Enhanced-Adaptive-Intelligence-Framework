"""Quantum-enhanced anomaly classification: a Variational Quantum Classifier
(VQC) built with PennyLane, benchmarked honestly against classical baselines.

WHERE QUANTUM IS USED AND WHY
------------------------------
Task: binary classification of "is this reading anomalous?" using a small,
PCA-reduced feature vector (load deviation, temperature, occupancy, rolling
z-score) — a natural fit for a few-qubit variational circuit, and small
enough to simulate locally without needing real quantum hardware.

Pipeline:
  classical scaling -> PCA to n_qubits dims -> angle encoding (RY rotations)
  -> layered entangling ansatz (RY + CNOT ring) -> Pauli-Z expectation on
  qubit 0 -> sigmoid -> probability of anomaly.

Classical comparator: an RBF-kernel SVM and a shallow MLP-equivalent
(Logistic Regression on the same PCA-reduced features), so the comparison
isolates the effect of the quantum feature map/circuit rather than giving
the quantum model an unfair information advantage or the classical model an
unfair capacity advantage.

HONESTY NOTE: this runs on `default.qubit`, PennyLane's local statevector
simulator — there is no quantum hardware involved, and no claim of "quantum
advantage" is made. Runtime, not just accuracy, is compared, and the
simulator's runtime is expected to scale far worse than classical models at
this problem size; that is reported, not hidden. See
docs/research/quantum_experiments.md for full discussion.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from aqiaf.config.settings import SETTINGS
from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)

N_QUBITS = SETTINGS.quantum_n_qubits
N_LAYERS = 2

dev = qml.device(SETTINGS.quantum_backend, wires=N_QUBITS)


def _ansatz(weights, x):
    for i in range(N_QUBITS):
        qml.RY(np.pi * x[i], wires=i)
    for layer in range(N_LAYERS):
        for i in range(N_QUBITS):
            qml.RY(weights[layer, i], wires=i)
        for i in range(N_QUBITS):
            qml.CNOT(wires=[i, (i + 1) % N_QUBITS])


@qml.qnode(dev)
def circuit(weights, x):
    _ansatz(weights, x)
    return qml.expval(qml.PauliZ(0))


def _predict_proba_trainable(weights, X):
    """Differentiable forward pass — used only inside the training loss."""
    raw = pnp.stack([circuit(weights, x) for x in X])  # in [-1, 1]
    return (raw + 1) / 2


def _predict_proba(weights, X):
    """Non-differentiable inference — plain numpy, used for eval/prediction."""
    raw = np.array([circuit(weights, x) for x in X])
    return (raw + 1) / 2


def _bce_loss(weights, X, y):
    p = _predict_proba_trainable(weights, X)
    p = pnp.clip(p, 1e-6, 1 - 1e-6)
    return -pnp.mean(y * pnp.log(p) + (1 - y) * pnp.log(1 - p))


def prepare_features(df: pd.DataFrame, anomaly_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    features = pd.DataFrame(
        {
            "load_dev_24h": df["load_kw"] - df["load_kw"].rolling(24, min_periods=1).mean(),
            "temperature_c": df["temperature_c"],
            "occupancy_ratio": df["occupancy_ratio"],
            "anomaly_score": anomaly_scores,
        }
    ).fillna(0)
    y = df["is_anomaly"].astype(int).to_numpy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)
    pca = PCA(n_components=N_QUBITS, random_state=SETTINGS.random_seed)
    X_reduced = pca.fit_transform(X_scaled)
    # squash to [0,1] for angle encoding
    X_reduced = (X_reduced - X_reduced.min(axis=0)) / (
        X_reduced.max(axis=0) - X_reduced.min(axis=0) + 1e-9
    )
    return X_reduced, y


@dataclass
class QuantumBenchmarkResult:
    model: str
    accuracy: float
    f1: float
    roc_auc: float
    train_seconds: float
    predict_seconds: float
    n_params: int


def train_vqc(X_train, y_train, n_epochs: int = 25, lr: float = 0.3, seed: int = 42):
    rng = np.random.default_rng(seed)
    weights = pnp.array(rng.normal(0, 0.3, size=(N_LAYERS, N_QUBITS)), requires_grad=True)
    opt = qml.AdamOptimizer(stepsize=lr)

    # subsample to keep simulator runtime tractable (VQC forward pass is
    # inherently much slower than a classical model — this is measured, not hidden)
    if len(X_train) > 400:
        idx = rng.choice(len(X_train), 400, replace=False)
        Xb, yb = X_train[idx], y_train[idx]
    else:
        Xb, yb = X_train, y_train

    for epoch in range(n_epochs):
        weights, loss = opt.step_and_cost(lambda w: _bce_loss(w, Xb, yb), weights)
        if epoch % 5 == 0:
            logger.info("VQC epoch %d loss=%.4f", epoch, loss)
    return weights


def run_quantum_vs_classical_benchmark(
    X: np.ndarray, y: np.ndarray, seed: int = 42
) -> pd.DataFrame:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )

    results = []

    # --- Classical baseline 1: SVM (RBF kernel) ---
    t0 = time.perf_counter()
    svm = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed)
    svm.fit(X_train, y_train)
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    svm_proba = svm.predict_proba(X_test)[:, 1]
    pred_s = time.perf_counter() - t0
    results.append(
        QuantumBenchmarkResult(
            "classical_svm_rbf",
            accuracy_score(y_test, svm_proba > 0.5),
            f1_score(y_test, svm_proba > 0.5, zero_division=0),
            roc_auc_score(y_test, svm_proba) if len(set(y_test)) > 1 else float("nan"),
            train_s,
            pred_s,
            n_params=len(svm.support_),
        )
    )

    # --- Classical baseline 2: Logistic Regression ---
    t0 = time.perf_counter()
    logreg = LogisticRegression(class_weight="balanced", max_iter=500)
    logreg.fit(X_train, y_train)
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    lr_proba = logreg.predict_proba(X_test)[:, 1]
    pred_s = time.perf_counter() - t0
    results.append(
        QuantumBenchmarkResult(
            "classical_logistic_regression",
            accuracy_score(y_test, lr_proba > 0.5),
            f1_score(y_test, lr_proba > 0.5, zero_division=0),
            roc_auc_score(y_test, lr_proba) if len(set(y_test)) > 1 else float("nan"),
            train_s,
            pred_s,
            n_params=X.shape[1] + 1,
        )
    )

    # --- Quantum: Variational Quantum Classifier ---
    t0 = time.perf_counter()
    weights = train_vqc(X_train, y_train, seed=seed)
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    vqc_proba = _predict_proba(weights, X_test)
    pred_s = time.perf_counter() - t0
    results.append(
        QuantumBenchmarkResult(
            "quantum_vqc_default_qubit",
            accuracy_score(y_test, vqc_proba > 0.5),
            f1_score(y_test, vqc_proba > 0.5, zero_division=0),
            roc_auc_score(y_test, vqc_proba) if len(set(y_test)) > 1 else float("nan"),
            train_s,
            pred_s,
            n_params=N_LAYERS * N_QUBITS,
        )
    )

    return pd.DataFrame([asdict(r) for r in results])
