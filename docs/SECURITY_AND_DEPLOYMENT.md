# Security, Trust Model & Deployment Guide

## v1.1.0 candidate · trusted local exception

[CVE-2026-92786](https://advisories.gitlab.com/pypi/lightgbm/CVE-2026-92786/) affects LightGBM through 4.7.0. No patched release was identified on 2026-12-30. Crafted text model structures can cause out-of-bounds writes during SHAP computation, risking crashes or code execution. CSV trust alone is insufficient. Use only boosters trained here, keep the database and model volume private, and never copy in third-party model files. Manifest checks detect mismatched files but cannot protect against an attacker replacing both trusted metadata and files.

Only the opt-in local-boost extra and Windows local overlay add 4.7.0 to the app. Keep that profile on loopback. The research extra remains separate. Standard app and GHCR builds exclude LightGBM. No audit ignores were added. Recheck upstream before updating the pin.

The previous handoff recorded 6 critical and 14 high findings for the Alpine frontend and reported Debian Perl and setuptools findings without a backend count. Candidate images move Python to Debian Trixie, install available OS updates, remove runtime pip and base setuptools, and upgrade Alpine packages including musl and BusyBox when fixes are available. Perl may remain a Debian dependency. BusyBox provides the web health check. These changes need fresh image scans. Local Docker access and Scout authentication were unavailable, so no reduction is claimed. After building, run `docker scout cves local://optidemand-api:local-boost` and `docker scout cves local://optidemand-web:local-boost` and repeat for the default API image.

## Current Status & Security Remediation (`2026-12-30`, v1.0.0)
- **Production `.[app]` GBDT engine migrated to `xgboost-cpu>=3.2,<4.0` (`3.5.0`, zero known CVEs):**
  - Authoritative verification of `CVE-2026-92786` / `GHSA-fhjh-xqqj-cjf5` (`CVSS 4.0 8.5 HIGH`, `CWE-787` out-of-bounds write in `leaf_depth_` during SHAP parsing of crafted text models) confirmed:
    1. **Affected versions:** LightGBM `<= 4.7.0` (`last_affected: 4.7.0`); downgrading does not remediate.
    2. **Patched official release:** None (`v4.7.0` from `2026-07-18` is latest on PyPI and GitHub; PR `#7532` `WIP: release v4.8.0` is still open).
    3. **Verified upstream patch:** Issue `#7357` is open; PR `#7366` is unmerged (`CHANGES_REQUESTED`); PR `#7587` is unmerged and covers OpenMP exception handling rather than `Tree::ValidateStructure`.
    4. **Remediation chosen:** Moved `lightgbm` out of `.[app]` (retained solely in optional `.[ml]` for reproducing historical offline M5 research benchmarks) and implemented `xgb_tweedie` (`XGBoost Tweedie p=1.2`, native `.xgb.json`, exact TreeSHAP via `pred_contribs=True`, `6.3 MB` CPU-only wheel, zero CUDA, zero CVEs).
    5. **Historical M5 research integrity:** Preserved immutable M5 benchmark figures remain truthfully attributed to `LightGBM` (`lgbm_store_direct_3bucket`).
- **Frontend dependencies:** Added `"overrides": { "parse5": "^8.1.1" }` in `frontend/package.json` resolving dev-only `GHSA-wp8c-jm64-5g84`; both `npm audit --omit=dev` and full `npm audit` report **`0` vulnerabilities**.
- **GitHub Actions:** Upgraded all workflows to native Node 24 majors (`actions/checkout@v7`, `actions/setup-python@v7`, `actions/setup-node@v7`, `actions/upload-artifact@v7`, `actions/download-artifact@v8`, `docker/login-action@v4`).
- **Mandatory security gates preserved intact:** Neither `pip-audit` nor `npm audit` is suppressed or weakened in `ci.yml` or `release.yml`.

## Current Trust Model
OptiDemand defaults to a **single-user local/loopback posture**:
- **Native Windows:** FastAPI `127.0.0.1:8000`, Vite preview `127.0.0.1:5173`, preserved Inventory Lab `127.0.0.1:8768`.
- **Docker Compose (`compose.yaml`):** Nginx (`web`) binds **only** to `127.0.0.1:8080`; FastAPI (`api`) stays internal on the private `optidemand_internal` bridge network.
- **Do NOT expose OptiDemand as a public multi-tenant SaaS** without external TLS termination, identity/OIDC or per-tenant API keys, PostgreSQL, rate limiting, and backups.

## Container Hardening & Deployment Boundaries
- **Non-root execution:**
  - `docker/backend.Dockerfile` runs as UID/GID `10001` (`optidemand`) with `tini` as PID 1 and minimal runtime packages (`libgomp1`, `tini`). Installs `.[app]` only — zero compilers, LightGBM, PyTorch, Jupyter, Plotly, Matplotlib, scikit-learn, pytest, or ruff.
  - `docker/frontend.Dockerfile` runs `nginxinc/nginx-unprivileged:1.30-alpine3.24-slim` (UID `101`, port `8080`).
- **Single-worker backend rationale:** `JobDispatcher` runs in-process inside FastAPI lifespan; `docker/backend-entrypoint.sh` explicitly passes **`--workers 1`** to avoid duplicate job dispatchers and SQLite write races. Migrations run deliberately once beforehand via `python -m optidemand.api.migrate` (serialized with `fcntl.flock`), then `OPTIDEMAND_AUTO_MIGRATE=false`.
- **Local source & import path boundaries:**
  - `OPTIDEMAND_CONTAINER_MODE=true` and `OPTIDEMAND_ALLOW_ARBITRARY_LOCAL_PATHS=false` disable arbitrary host filesystem registration (`403 path_outside_allowed_dir`).
  - Only the explicitly configured `OPTIDEMAND_IMPORT_HOST_DIR` (defaults to `./samples`) is mounted **read-only** to `/imports`. Never mount your home directory or Docker socket, and never run privileged containers.
- **Dev owner-header & Docker bridge NAT protection:** `compose.yaml` sets `OPTIDEMAND_ALLOW_OWNER_HEADER_IN_DEV=false` and `OPTIDEMAND_ALLOW_PRIVATE_PROXY_IN_DEV=true` (strictly for loopback-bound `127.0.0.1:8080` dev Compose where Docker NAT presents host `127.0.0.1` as an RFC1918 bridge gateway IP like `172.19.0.1`; public IPs remain blocked with `403`, and `validate_security_posture()` refuses `OPTIDEMAND_ALLOW_PRIVATE_PROXY_IN_DEV=true` outside `development`/`test`). `compose.prod.yaml` enforces `OPTIDEMAND_ENVIRONMENT=production`, `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=false`, `OPTIDEMAND_ALLOW_OWNER_HEADER_IN_DEV=false`, `OPTIDEMAND_ALLOW_PRIVATE_PROXY_IN_DEV=false`, and mandatory `OPTIDEMAND_API_KEY`.
- **Reverse proxy alignment:** `docker/nginx.conf` sets `client_max_body_size 55m` (aligned with FastAPI `max_request_body_bytes = 55 MiB`), disables proxy buffering for SSE (`/api/v1/jobs/*/events`), caches hashed `/assets/*` immutably, revalidates `index.html`, and adds `X-Content-Type-Options: nosniff`, `Referrer-Policy`, and `X-Frame-Options`.

## Existing Defensive Application Controls
- **Fail-closed production auth:** `validate_security_posture()` refuses startup in `production` without configured credentials (`hmac.compare_digest` comparison; conflicting `X-Owner-Id` → `403`).
- **Upload & request bounds:** `50 MiB` upload cap, `55 MiB` body cap, `500,000` row cap, `64` column cap, strict dense panel/matrix caps (`12M` cells / `768 MiB`).
- **No arbitrary pickle loading:** Production XGBoost models persist as native `*.xgb.json` boosters (and optional research LightGBM models as `*.lgb.txt`); NumPy arrays load with `allow_pickle=False`; SHA-256 manifests verify artifacts on read (integrity protection assumes the manifest itself resides in trusted server-side storage; hashes alone do not authenticate a replaced manifest).
- **Path traversal & CSV injection guards:** Regex-validated IDs rejecting Windows reserved names, `relative_to(base_dir)` checks, and `neutralize_csv_cell` on CSV exports.
- **Fail-closed optimization exports:** Standalone & nested `full_workflow` actionable CSV exports return `409 optimization_infeasible` unless verified feasible.
- **Strict request validation:** Pydantic `extra="forbid"` and `allow_inf_nan=False`.
- **Dependency & toolchain audit snapshot (`2026-12-30`, Phase 11C Addendum, machine-readable JSON cross-checked against NVD/OSV/PyPI):**
  - `npm audit --omit=dev --audit-level=high`: **`0` production vulnerabilities** (`347` locked packages total).
  - `npm audit --audit-level=high` (full/dev): **`2` high findings** inside `jsdom` → `parse5` (npm's proposed breaking remediation is `jsdom@31.3.0`; not forced).
  - `pip-audit 2.10.1` against clean minimal `.[app]` wheel (`39` packages, **`RC=1`**): **`lightgbm==4.7.0` → `CVE-2026-92786`** / `GHSA-fhjh-xqqj-cjf5` (NVD `Awaiting Analysis`, `CVSS 4.0` **`8.5 HIGH`**, `CWE-787` out-of-bounds write in `leaf_depth_` when parsing untrusted malicious text-format model files with `pred_contrib=True`/SHAP; PyPI latest is `4.7.0`, **no patched release listed yet**). **Applicability & mitigation:** Included in `.[app]` container image and `pred_contrib=True` is used for TreeSHAP explainability; however, OptiDemand never accepts user-uploaded `.lgb.txt` model files — models are trained server-side inside isolated storage and SHA-256 manifest-verified before load (assuming trusted server-side storage). **CI impact:** `.github/workflows/ci.yml` (`security`) and `release.yml` (`quality-security`) **intentionally remain blocking** until LightGBM ships a patched version or the owner approves a narrowly scoped, expiring exception.
  - `pip-audit 2.10.1` against full dev/research `.venv` (**`RC=1`**, post-`setuptools` upgrade): same `lightgbm==4.7.0` finding plus research-only `pillow==13.0.0` (transitive via `matplotlib`, **not** in `.[app]` container) → **`CVE-2026-137940`** / `GHSA-rr9w-vmjp-9cg9` (NVD `Awaiting Analysis`, `CVSS 4.0` **`5.7 MEDIUM`**, `CWE-190` `ImageMath` `DIV_I`/`MOD_I` `INT32_MIN / -1` SIGFPE on crafted mode-`I` TIFF; PyPI latest `13.0.0`, no patched release listed; OptiDemand never calls `PIL.ImageMath` or parses uploaded images). Transitive `torch` build/dev dependency `setuptools` was upgraded locally from `78.1.0` to **`84.2.1`**, resolving `PYSEC-2025-49` (`CVE-2025-47273`, fix `78.1.1`), `PYSEC-2026-3447` (`CVE-2026-59890`, fix `83.0.0`), and `GHSA-xmj3-9gf7-h52w` (fix `84.1.0`); `setuptools` is not in `pyproject.toml` or `.[app]`. `torch==2.16.0+cpu` remains skipped by `pip-audit` (local wheel index — remaining audit coverage gap).
  - **Local vs CI toolchain note:** Local verification used Node **`v26.15.0`** / npm `11.21.3` vs CI & `docker/frontend.Dockerfile` **`Node 22`**. `actionlint` is not installed locally (workflows validated with PyYAML and daemon-free tests).

## Future Deployment & Rollback
1. Copy `compose.prod.yaml` to your chosen target host behind a TLS reverse proxy (Caddy/Traefik/Nginx/cloud LB).
2. Switch `OPTIDEMAND_DATABASE_URL` to PostgreSQL (`optidemand[app,postgres]`) with automated backups.
3. Rollback by pinning `OPTIDEMAND_IMAGE_TAG` to a prior verified semver or `sha-<commit>` image tag and restoring the matching database backup if schema changed.

## Verified Live Docker Execution (`2026-12-30`, Phase 11D)
- **Environment:** Docker Desktop `4.102.0`, Engine `29.10.1` (`linux/amd64`), Compose `v5.8.1`, clean `git archive` build context (`4e48ca5`, zero `.venv`/`node_modules`/`dist`/local DBs).
- **Candidate images:**
  - `optidemand-api`: `1.32 GB` (`1,316,890,992` B), Python `3.12.16`, UID/GID `10001`, `41` packages, zero forbidden research/ML packages, Alembic assets verified at `('/app/alembic.ini', '/app/alembic')`, cold build `125.67s` / rebuild `102.66s`, `~170–189 MiB` runtime RAM.
  - `optidemand-web`: `76.80 MB` (`76,799,503` B), Node `22` `vite build` `728ms` → `nginx-unprivileged:1.27-alpine`, UID/GID `101`, build `58.94s`, `~19 MiB` runtime RAM.
- **Checks passed live:** Fresh empty-DB Alembic migration, stack startup (`~12s`), full `scripts/container_smoke_test.py --check-restart` (CSV+v2+Parquet, `403 path_outside_allowed_dir`, train, intervals, TreeSHAP, recommendation constraints, MC + zero-demand MC, CSV spend reconciliation `247.81 vs 247.81`, identical image IDs & ports across `stop`/`start` and `force-recreate`, deterministic post-recreation forecast, Project A/B `404` isolation), connected browser E2E (`0` console/page/HTTP errors), production Compose missing-key failure (`RC=1`), `401`/`403`/`200` auth boundaries, unbuffered authenticated SSE training (`5` events, `2.84s`), export downloads, restart persistence, and zero leftover test containers/volumes/networks.
- **`pip-audit` on containerized `41`-package freeze:** `RC=1` — exactly one finding (`lightgbm==4.7.0`, `CVE-2026-92786`, no PyPI fix yet).
- **`docker scout cves` snapshot (`--only-severity critical,high`, local candidate images):**
  - `optidemand-api:p11d-verify` (`219` indexed packages, `310 MB` compressed): **`2 CRITICAL, 28 HIGH`** — the `2 CRITICAL` are Debian Bookworm base `perl 5.36.0-7+deb12u4` (`CVE-2026-151128`, `CVE-2026-151129`, both `not fixed` upstream; OptiDemand never invokes Perl); PyPI findings are `lightgbm 4.7.0` (`CVE-2026-92786`, `not fixed`) and base-image `setuptools 70.3.0` (`CVE-2025-47273`, fix `78.1.1` — not in `/opt/venv`).
  - `optidemand-web:p11d-verify` (`83` indexed packages): **`18 CRITICAL, 69 HIGH`** in Alpine `3.21` OS packages (`nginxinc/nginx-unprivileged:1.27-alpine`, e.g., `busybox`/`tiff` fixes available in newer Alpine branches; zero app JS vulnerabilities via `npm audit --omit=dev`). Evaluate upgrading the Nginx base image branch (`1.28+`/`alpine3.22+`) during future maintenance.
- **Note on Node parity:** Frontend image builds cleanly on **Node 22** inside `docker/frontend.Dockerfile` (`728ms`), matching CI.

## Migrating From Fixed Volume Names (Pre-Phase 11B)
`compose.yaml` and `compose.prod.yaml` now use **project-scoped named volumes** (`<project>_optidemand_db`, `<project>_optidemand_storage`). If an existing installation used the old fixed names (`optidemand_db`, `optidemand_storage`), copy data into the new project-scoped volumes before starting (never delete old volumes until verified):
```bash
# Example for project name "optidemand":
docker volume create optidemand_optidemand_db
docker volume create optidemand_optidemand_storage
docker run --rm -v optidemand_db:/from:ro -v optidemand_optidemand_db:/to alpine sh -c "cp -a /from/. /to/"
docker run --rm -v optidemand_storage:/from:ro -v optidemand_optidemand_storage:/to alpine sh -c "cp -a /from/. /to/"
```

## Partial Release Recovery (GHCR)
`release.yml` loads the exact verified candidate tarballs and pushes immutable `sha-<short>` and semver tags for **both** images before advancing `latest`. GHCR does not support atomic multi-repository transactions; if a push fails midway through the pair, `latest` remains at the previous complete stable release. Re-run the `publish` job (idempotent) or delete/ignore the incomplete version tag before retrying.

See also [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
