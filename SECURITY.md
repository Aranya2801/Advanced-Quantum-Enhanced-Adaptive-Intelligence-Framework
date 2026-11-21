# Security Policy

## Secrets management
No secrets are hardcoded anywhere in this repository. All external
configuration (API keys, database URLs, quantum backend credentials) is read
from environment variables via `src/aqiaf/config/settings.py`, with
`.env.example` documenting every variable this project actually uses.
Copy it to `.env` and fill in real values locally; `.env` is gitignored.

## Reporting a vulnerability
This is a research/portfolio project without a dedicated security team.
If you find a vulnerability, please open a GitHub issue with the `security`
label rather than a public pull request containing exploit details, so
maintainers can assess before wider disclosure.

## Dependency scanning
`pyproject.toml` pins direct dependencies without upper-bound version locks
beyond what's needed for compatibility; run `pip list --outdated` or a tool
like `pip-audit` periodically. The CI workflow (`.github/workflows/security.yml`)
runs a dependency audit on every push.

## API security posture

**Authentication (implemented, not just documented)**: set `API_KEY` in
`.env` and every route except `/health` requires a matching `X-API-Key`
header (`aqiaf.api.main.require_api_key`), returning 401 otherwise. If
`API_KEY` is unset, auth is disabled — the intentional default for
local/offline use. Verified by `tests/integration/test_api_endpoints.py::test_auth_blocks_when_api_key_configured`.

**Rate limiting (implemented, not just documented)**: `/predict` and
`/analyze` — the two most compute-expensive routes — are rate-limited via
`slowapi` at a configurable rate (`API_RATE_LIMIT`, default `60/minute`),
keyed by client IP.

**Read-only SQL analytics guard**: `/analytics/query` accepts ad-hoc SQL but
`aqiaf.data.analytics.query()` rejects anything that isn't a plain
`SELECT`/`WITH` statement (regex-based statement-type check, not full SQL
parsing — sufficient for this project's local-analytics use case, but treat
it as a guard against accidental mutation, not a hardened security boundary
against an adversarial query if this endpoint is ever exposed publicly).
Verified by `tests/unit/test_analytics.py::test_query_rejects_non_select_statements`.

Still recommended before exposing this beyond localhost:
- Put it behind a reverse proxy with TLS termination (this project doesn't
  terminate TLS itself).
- Rotate the API key via a secrets manager rather than a static `.env` value
  in any real deployment.
- The `/retrain` endpoint intentionally does NOT trigger training
  synchronously (see its docstring) specifically to avoid an authenticated-
  but-unreviewed request being able to affect the model registry.

## Docker
The provided `Dockerfile` runs the API as a non-root user and does not bake
in any credentials — see the Dockerfile itself for the `useradd` step.

## Logging
`src/aqiaf/utils/logging_config.py`'s structured logger logs operational
messages (row counts, metric values, timings) only — never request bodies,
environment variable values, or credentials.
