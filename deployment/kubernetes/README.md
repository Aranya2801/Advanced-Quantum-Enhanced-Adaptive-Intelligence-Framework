# Kubernetes deployment (not deployed/tested in this session)

This project is local-first (see Section 36 of the original spec / README).
The Docker image built from the root `Dockerfile` is a normal stateless
container and can be deployed to Kubernetes with a standard Deployment +
Service manifest exposing port 8000 (API) and/or 8501 (dashboard). No
manifests are included here because none have actually been applied/tested
against a real cluster in this project, and this repository's policy is not
to ship untested infrastructure config as if it were verified — see the
root README's "Engineering Philosophy". A minimal starting Deployment would
mount a PersistentVolumeClaim for `/app/data` and `/app/reports` (replacing
the local bind mounts in `docker-compose.yml`), and swap `MLFLOW_TRACKING_URI`
for a hosted MLflow server per ADR-004/006.
