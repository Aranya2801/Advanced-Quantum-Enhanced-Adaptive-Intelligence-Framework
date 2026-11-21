import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def _fake_settings(tmp_path):
    return SimpleNamespace(paths=SimpleNamespace(models=tmp_path))


def test_promotion_blocked_if_candidate_worse(monkeypatch, tmp_path):
    import aqiaf.mlops.registry as registry

    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "registry.json")
    monkeypatch.setattr(registry, "SETTINGS", _fake_settings(tmp_path))

    registry.register_model(
        "dummy-model-1", name="m", version="1", metrics={"mae": 5.0}, stage="production"
    )
    registry.register_model(
        "dummy-model-2", name="m", version="2", metrics={"mae": 8.0}, stage="development"
    )

    promoted = registry.promote("m", "2", "production", comparison_metric="mae")
    assert promoted is False


def test_promotion_allowed_if_candidate_better(monkeypatch, tmp_path):
    import aqiaf.mlops.registry as registry

    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "registry2.json")
    monkeypatch.setattr(registry, "SETTINGS", _fake_settings(tmp_path))

    registry.register_model(
        "dummy-model-1", name="m", version="1", metrics={"mae": 5.0}, stage="production"
    )
    registry.register_model(
        "dummy-model-2", name="m", version="2", metrics={"mae": 3.0}, stage="development"
    )

    promoted = registry.promote("m", "2", "production", comparison_metric="mae")
    assert promoted is True
