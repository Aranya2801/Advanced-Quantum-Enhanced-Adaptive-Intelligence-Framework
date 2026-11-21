# Cloud deployment notes (not provisioned/tested in this session)

This project runs fully offline-first (SQLite MLflow backend, local model
registry, local dataset — see DATA_SOURCES.md and ADR-004). It does not
require any paid cloud service to run end-to-end.

If/when moving to AWS/Azure/GCP:
- **Container hosting**: ECS/Cloud Run/AKS running the root `Dockerfile` image.
- **Object storage**: swap `SETTINGS.paths.*` local paths for S3/GCS/Blob
  paths — `aqiaf.config.settings.Paths` is the single place those would change.
- **Managed database**: swap `DATABASE_URL` for RDS/Cloud SQL — no code
  outside `settings.py` references the connection string directly.
- **MLflow**: point `MLFLOW_TRACKING_URI` at a hosted MLflow tracking server
  (Databricks-hosted MLflow, or a self-hosted one on the same cluster).
- **Monitoring**: `aqiaf.monitoring.monitor` snapshots are currently written
  to local JSON; in production these would post to a real observability
  stack (CloudWatch/Prometheus) instead of/in addition to local files.

None of this is provisioned or tested in this repository — documenting the
path is honest; claiming it works without having run it would not be.
