"""Lightweight local model registry: Development -> Validation -> Staging ->
Production, backed by a JSON manifest + joblib artifacts on disk (no
external model-registry server required for the offline-first local mode).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import joblib

from aqiaf.config.settings import SETTINGS
from aqiaf.utils.logging_config import get_logger

logger = get_logger(__name__)

STAGES = ["development", "validation", "staging", "production"]
REGISTRY_PATH = SETTINGS.paths.models / "registry.json"


def _load_manifest() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return {"models": []}


def _save_manifest(manifest: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(manifest, indent=2, default=str))


def resolve_artifact_path(stored: str) -> str:
    """Resolve a manifest artifact path against the current models dir.

    Manifests store file names only, so a repo can be moved/cloned. Legacy
    absolute paths are reduced to their basename for the same reason.
    """
    return str(SETTINGS.paths.models / Path(stored).name)


def register_model(
    model, name: str, version: str, metrics: dict, stage: str = "development"
) -> str:
    assert stage in STAGES, f"invalid stage {stage}"
    SETTINGS.paths.models.mkdir(parents=True, exist_ok=True)
    artifact_path = SETTINGS.paths.models / f"{name}_v{version}.joblib"
    joblib.dump(model, artifact_path)

    manifest = _load_manifest()
    manifest["models"].append(
        {
            "name": name,
            "version": version,
            "stage": stage,
            "metrics": metrics,
            "artifact_path": artifact_path.name,  # relative to the models dir (portable)
            "registered_at": datetime.now(UTC).isoformat(),
        }
    )
    _save_manifest(manifest)
    logger.info("Registered model %s v%s at stage=%s", name, version, stage)
    return str(artifact_path)


def promote(
    name: str,
    version: str,
    target_stage: str,
    comparison_metric: str = "mae",
    require_improvement_over_production: bool = True,
) -> bool:
    """Promote only if the candidate beats the current production model on
    `comparison_metric` (lower is better) — 'never automatically deploy a
    worse model' is enforced here, not just documented."""
    assert target_stage in STAGES
    manifest = _load_manifest()
    candidate = next(
        (m for m in manifest["models"] if m["name"] == name and m["version"] == version), None
    )
    if candidate is None:
        raise ValueError(f"model {name} v{version} not found in registry")

    if target_stage == "production" and require_improvement_over_production:
        current_prod = next(
            (m for m in manifest["models"] if m["name"] == name and m["stage"] == "production"),
            None,
        )
        if current_prod is not None:
            cand_metric = candidate["metrics"].get(comparison_metric)
            prod_metric = current_prod["metrics"].get(comparison_metric)
            if cand_metric is not None and prod_metric is not None and cand_metric >= prod_metric:
                logger.info(
                    "Promotion BLOCKED: candidate %s=%.4f does not beat production %s=%.4f",
                    comparison_metric,
                    cand_metric,
                    comparison_metric,
                    prod_metric,
                )
                return False
            current_prod["stage"] = "archived"

    candidate["stage"] = target_stage
    _save_manifest(manifest)
    logger.info("Promoted %s v%s to %s", name, version, target_stage)
    return True


def get_production_model_path(name: str) -> str | None:
    manifest = _load_manifest()
    prod = next(
        (m for m in manifest["models"] if m["name"] == name and m["stage"] == "production"), None
    )
    return resolve_artifact_path(prod["artifact_path"]) if prod else None
