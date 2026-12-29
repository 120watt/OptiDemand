# Security, Trust Model & Local Deployment Guide

## Current Local Trust Model
OptiDemand defaults to a **single-user loopback development posture**:
- FastAPI binds to `127.0.0.1:8000`; Vite preview binds to `127.0.0.1:5173`; preserved research lab binds to `127.0.0.1:8768`.
- `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=true` assigns loopback requests to owner `local` (`OPTIDEMAND_ALLOW_OWNER_HEADER_IN_DEV=true` allows multi-owner local testing).
- **Do NOT expose the default development configuration to the public internet.**

## Implemented Defensive Controls
- **Fail-closed auth outside dev/test:** Setting `OPTIDEMAND_ENVIRONMENT=production` requires `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=false`, `OPTIDEMAND_ALLOW_OWNER_HEADER_IN_DEV=false`, and configured `OPTIDEMAND_API_KEY` or `OPTIDEMAND_API_KEYS_JSON` (`hmac.compare_digest`). Conflicting `X-Owner-Id` returns `403`.
- **Upload & request limits:** Streaming upload byte cap (`50 MiB` default, `413` on overflow), request body cap (`55 MiB` default), row cap (`500,000`), column cap (`64`), dense panel cell cap (`5,000,000` — note: expanded `rows × H` training matrices are separately bounded in RC2 Codex A).
- **No arbitrary pickle loading:** LightGBM boosters persist as native text `*.lgb.txt`; arrays load strictly with `allow_pickle=False`; tabular data uses Parquet; metadata uses JSON with SHA-256 verification. *(Note: RC2 Codex A extends SHA-256 manifest verification to companion prediction/validation arrays and canonical Parquet on forecast reads.)*
- **Path traversal prevention:** IDs match `^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$` and reject Windows reserved names (`CON`, `PRN`, `AUX`, `NUL`, `COM1..9`, `LPT1..9`); all storage paths validate `Path.resolve().relative_to(base_dir)`.
- **Formula-injection protection:** CSV export cells neutralize leading `=`, `+`, `-`, `@`, tab, and CR characters via `neutralize_csv_cell`.
- **Fail-closed optimization exports:** Standalone actionable optimization CSV returns `409 optimization_infeasible` unless HiGHS feasibility and independent post-solver verification pass; diagnostic exports carry explicit `DIAGNOSTIC_NOT_ACTIONABLE` labelling. *(RC2 Codex B centralizes export gating across nested `full_workflow` results as well.)*
- **Strict request validation:** Pydantic schemas enforce `extra="forbid"` and `allow_inf_nan=False`.
- **Frontend dependencies (snapshot dated `2026-12-29`):** `npm audit --omit=dev` reported **`0` production vulnerabilities** (2 dev-only advisories under `jsdom` -> `parse5`). Re-run periodically as advisories change.

## Requirements Before Public Multi-User Deployment
1. Set `OPTIDEMAND_ENVIRONMENT=production`, `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=false`, `OPTIDEMAND_ALLOW_OWNER_HEADER_IN_DEV=false`, strong per-tenant API keys or OAuth/OIDC reverse proxy, and explicit `OPTIDEMAND_CORS_ORIGINS`.
2. Switch `OPTIDEMAND_DATABASE_URL` to PostgreSQL (`optidemand[api,postgres]`) behind TLS.
3. Run behind a hardened reverse proxy (TLS termination, rate limiting, request timeouts, log rotation, backup schedule).
4. Replace browser-local `SavedScenarios` with server-persisted tenant-scoped scenario tables if cross-device sharing is required.
5. Note on Docker (snapshot dated `2026-12-29`): Docker CLI is present on the developer machine, though no container image or Compose deployment was built or tested in this session.
