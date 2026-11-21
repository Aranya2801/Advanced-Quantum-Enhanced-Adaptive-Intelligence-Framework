"""Integration test: train a tiny model, register it, promote through stages,
and verify a worse candidate gets blocked at the production gate."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LinearRegression


def test_registry_flow(monkeypatch, tmp_path):
    import aqiaf.mlops.registry as registry

    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "registry.json")
    monkeypatch.setattr(
        registry, "SETTINGS", SimpleNamespace(paths=SimpleNamespace(models=tmp_path))
    )

    X = np.random.default_rng(0).random((50, 3))
    y = X.sum(axis=1)
    model = LinearRegression().fit(X, y)

    registry.register_model(
        model, name="toy", version="1", metrics={"mae": 1.0}, stage="development"
    )
    assert registry.promote("toy", "1", "validation", require_improvement_over_production=False)
    assert registry.promote("toy", "1", "staging", require_improvement_over_production=False)
    assert registry.promote("toy", "1", "production")
    assert registry.get_production_model_path("toy") is not None

    registry.register_model(
        model, name="toy", version="2", metrics={"mae": 2.0}, stage="development"
    )
    blocked = registry.promote("toy", "2", "production")
    assert blocked is False
