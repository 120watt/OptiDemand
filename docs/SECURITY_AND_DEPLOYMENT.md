# Security, Trust Model & Local Deployment Guide

## Current Local Trust Model
OptiDemand defaults to a **single-user loopback development posture**:
- FastAPI binds to `127.0.0.1:8000`; Vite preview binds to `127.0.0.1:5173`; preserved research lab binds to `127.0.0.1:8768`.
- `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=true` assigns loopback requests to owner `local` (`OPTIDEMAND_ALLOW_OWNER_HEADER_IN_DEV=true` allows multi-owner local testing).
- **Do NOT expose the default development configuration to the public internet.**

## Implemented Defensive Controls
- **Fail-closed auth outside dev/test:** Setting `OPTIDEMAND_ENVIRONMENT=production` requires `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=false` and configured `OPTIDEMAND_API_KEY` or `OPTIDEMAND_API_KEYS_JSON` (`hmac.compare_digest`). Conflicting `X-Owner-Id` returns `403`.
- **Upload & request limits:** Streaming byte cap (`50 MB` default, `413` on overflow), row cap (`500,000`), column cap (`64`), dense panel cell cap (`5,000,000`), extension & content checks.
- **No arbitrary pickle loading:** LightGBM boosters persist as native text `*.lgb.txt`; arrays load strictly with `allow_pickle=False`; tabular data uses Parquet; metadata uses JSON with SHA-256 verification.
- **Path traversal prevention:** IDs match `^[a-zA-Z0-9_-]{1,64}$`; all storage paths validate `Path.resolve().relative_to(base_dir)`.
- **Formula-injection protection:** CSV export cells neutralize leading `=`, `+`, `-`, `@`, tab, and CR characters via `neutralize_csv_cell`.
- **Fail-closed optimization exports:** Actionable CSV returns `409 optimization_infeasible` unless HiGHS feasibility and independent post-solver verification pass; diagnostic exports carry explicit `DIAGNOSTIC_NOT_ACTIONABLE` labelling.
- **Strict request validation:** Pydantic schemas enforce `extra="forbid"` and `allow_inf_nan=False`.
- **Frontend dependencies:** `npm audit --omit=dev` reports **`0` production vulnerabilities** (2 dev-only advisories under `jsdom` -> `parse5`).

## Requirements Before Public Multi-User Deployment
1. Set `OPTIDEMAND_ENVIRONMENT=production`, `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=false`, strong per-tenant API keys or OAuth/OIDC reverse proxy, and explicit `OPTIDEMAND_CORS_ORIGINS`.
2. Switch `OPTIDEMAND_DATABASE_URL` to PostgreSQL (`optidemand[api,postgres]`) behind TLS.
3. Run behind a hardened reverse proxy (TLS termination, rate limiting, request timeouts, log rotation, backup schedule).
4. Replace browser-local `SavedScenarios` with server-persisted tenant-scoped scenario tables if cross-device sharing is required.
5. Note on Docker: Docker CLI is present on the developer machine, though no container image or Compose deployment was built or tested in this session.
