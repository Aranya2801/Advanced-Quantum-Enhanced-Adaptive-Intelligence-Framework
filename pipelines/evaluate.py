"""Pipeline step 4: evaluate the registered candidate and decide promotion."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqiaf.mlops.registry import _load_manifest, promote
from aqiaf.utils.logging_config import get_logger

logger = get_logger("pipeline.evaluate")


def main():
    manifest = _load_manifest()
    candidates = [m for m in manifest["models"] if m["stage"] == "development"]
    if not candidates:
        logger.info("No development-stage candidates to evaluate.")
        return
    candidate = candidates[-1]
    logger.info(
        "Evaluating candidate %s v%s: %s",
        candidate["name"],
        candidate["version"],
        candidate["metrics"],
    )

    ok = promote(
        candidate["name"],
        candidate["version"],
        "validation",
        require_improvement_over_production=False,
    )
    if ok:
        promote(
            candidate["name"],
            candidate["version"],
            "staging",
            require_improvement_over_production=False,
        )
        promoted_to_prod = promote(candidate["name"], candidate["version"], "production")
        logger.info("Promoted to production: %s", promoted_to_prod)


if __name__ == "__main__":
    main()
