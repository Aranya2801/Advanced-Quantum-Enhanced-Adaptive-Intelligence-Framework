# Contributing to AQIAF

Thanks for considering a contribution.

## Setup
```bash
git clone <repo-url>
cd advanced-quantum-enhanced-adaptive-intelligence-framework
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Development workflow
1. Create a branch from `main`.
2. Make your change with tests (`tests/unit`, `tests/integration`, or
   `tests/e2e` as appropriate — see the existing suite for patterns).
3. Run `make lint test` locally before opening a PR.
4. Keep PRs focused — one logical change per PR is much easier to review.

## Code style
- Python 3.11+, type hints on public functions, docstrings on modules and
  non-trivial functions.
- Ruff + Black for formatting/linting (`make lint` runs both).
- No hardcoded secrets, ever — use `src/aqiaf/config/settings.py` and
  `.env.example`.

## Adding a model or pipeline stage
Follow the existing module layout: business logic in `src/aqiaf/<domain>/`,
orchestration in `pipelines/<stage>.py`. Every new model should be
benchmarked against at least a naive baseline, and every new metric should
be a real computed value written to `reports/experiments/` — this project
has a strict "no fabricated results" policy (see the root README's
"Engineering Philosophy" section).

## Reporting bugs / requesting features
Open a GitHub issue with steps to reproduce (for bugs) or the use case (for
features).
