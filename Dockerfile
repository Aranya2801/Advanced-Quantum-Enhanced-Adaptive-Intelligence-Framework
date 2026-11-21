FROM python:3.11-slim AS base

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir -e .

COPY pipelines/ ./pipelines/
COPY scripts/ ./scripts/
COPY app/ ./app/
COPY configs/ ./configs/

RUN useradd --create-home --shell /bin/bash aqiaf \
    && chown -R aqiaf:aqiaf /app
USER aqiaf

ENV PYTHONPATH=/app/src
EXPOSE 8000 8501

CMD ["uvicorn", "aqiaf.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
