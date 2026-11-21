"""Pipeline step 5 (explicit alias): show current registry state. Actual
registration happens inside pipelines/train.py at model-fit time — this
step exists as a standalone auditable stage per the requested architecture."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqiaf.mlops.registry import _load_manifest
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.register")


def main():
    manifest = _load_manifest()
    logger.info("Registry contains %d model version(s)", len(manifest["models"]))
    for m in manifest["models"]:
        logger.info(" - %s v%s [%s] metrics=%s", m["name"], m["version"], m["stage"], m["metrics"])
    return manifest


if __name__ == "__main__":
    main()
