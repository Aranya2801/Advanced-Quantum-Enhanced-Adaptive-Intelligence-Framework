"""Local environment bootstrap: generates the dataset and confirms the
package is importable. Run after `pip install -e .`."""

import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    print("Checking aqiaf is importable...")
    subprocess.run(
        [sys.executable, "-c", "import aqiaf; print('aqiaf', aqiaf.__version__)"],
        check=True,
        cwd=root,
        env={"PYTHONPATH": str(root / "src")},
    )
    print("Generating dataset (data/raw/building_energy_synthetic.parquet)...")
    subprocess.run(
        [sys.executable, "pipelines/ingest.py"],
        check=True,
        cwd=root,
        env={"PYTHONPATH": str(root / "src")},
    )
    print(
        "Setup complete. Next: `make train && make evaluate` then `make dashboard` or `make api`."
    )


if __name__ == "__main__":
    main()
