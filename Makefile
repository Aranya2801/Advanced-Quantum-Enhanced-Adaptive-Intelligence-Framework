.PHONY: setup test lint train evaluate dashboard api report ablation explain optimize clean drift-demo

PY := python3
export PYTHONPATH := src

setup:
	pip install -e ".[dev]"

lint:
	ruff check src tests pipelines scripts app
	black --check src tests pipelines scripts app

format:
	ruff check --fix src tests pipelines scripts app
	black src tests pipelines scripts app

test:
	pytest tests/ -v

ingest:
	$(PY) pipelines/ingest.py

validate:
	$(PY) pipelines/validate.py

train:
	$(PY) pipelines/train.py

evaluate:
	$(PY) pipelines/evaluate.py

monitor:
	$(PY) pipelines/monitor.py

retrain:
	$(PY) pipelines/retrain.py

ablation:
	$(PY) pipelines/ablation.py

explain:
	$(PY) pipelines/explain.py

optimize:
	$(PY) pipelines/optimize_and_rl.py

tune:
	$(PY) pipelines/tune.py

quantile-intervals:
	$(PY) pipelines/quantile_intervals.py

figures:
	$(PY) scripts/generate_figures.py

report:
	$(PY) scripts/run_daily_intelligence.py

dashboard:
	streamlit run app/dashboard.py

api:
	uvicorn aqiaf.api.main:app --reload --port 8000 --app-dir src

pipeline-all: ingest validate train evaluate monitor ablation explain optimize tune quantile-intervals figures report

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache

drift-demo:
	python pipelines/drift_retrain_demo.py
