# OptiDemand v0.1.0 — Draft Release Notes (Not Published)

> **Draft only — no Git remote, push, package publish, image publish, deployment, or release tag has been performed.**

## Highlights — Phase 11 (Containerization, CI/CD & Portability)
- **Minimal Production Packaging (`pyproject.toml`, `docker/backend.Dockerfile`, `docker/backend-entrypoint.sh`):**
  - Split `app` (`lightgbm` + FastAPI/Uvicorn/Pydantic/SQLAlchemy/Alembic) and `research` (`plotly`, `matplotlib`) optional dependency groups; core runtime excludes PyTorch, Jupyter, scikit-learn, XGBoost, SHAP, Optuna, pytest, and Ruff.
  - Multi-stage non-root Python 3.12 slim backend (UID `10001`, `libgomp1`, `tini`, serialized `python -m optidemand.api.migrate`, mandatory `--workers 1` for in-process `JobDispatcher`).
- **Production Static Frontend & Proxy (`docker/frontend.Dockerfile`, `docker/nginx.conf`):**
  - Multi-stage Node 22 (`npm ci` + `npm run build`) → `nginxinc/nginx-unprivileged:1.27-alpine` (UID `101`, port `8080`, `55m` upload cap, SSE-safe unbuffered `/api/` proxy, SPA fallback, gzip, immutable `/assets/`, revalidated `index.html`).
- **Docker Compose (`compose.yaml`, `compose.prod.yaml`, `.dockerignore`, `.env.example`):**
  - Local stack binds solely to `127.0.0.1:8080` (isolated from native `5173`/`8000`/`8768`), keeps `api` internal, mounts named DB/storage volumes, and mounts `OPTIDEMAND_IMPORT_HOST_DIR` read-only to `/imports` with container-mode UI guidance and arbitrary-path registration disabled.
- **Portable Tracked Benchmark Summaries & RC2-C34 Primary Promotion (`benchmarks/m5_summary/`):**
  - Compact `28.7 KB` aggregate-only summaries (zero raw Kaggle rows, zero SKU IDs) keep all `/api/v1/benchmarks/m5/*` views working on fresh clones and clean containers with honest `artifact_source` provenance.
  - **RC2-C34 corrected results are now primary** across API responses, `Benchmarks.tsx`, and `README.md`:
    - 10-store `30,490 × 112d`: SN7 `(R,S)` `$854,902.55`, SN7 `(R,s,S)+EOQ` `$457,680.69`, STSB7 `(R,s,S)+EOQ` `$477,866.82`, LGBM `(R,S)` `$1,048,976.60`, LGBM `(R,s,S)+EOQ` `$484,673.72` (matched LGBM vs SN7: `+$26,993.02` unrounded / `+5.90%`, 95% CI `[+$13,587.69, +$35,607.35]`).
    - 3-store Shapley: `−41.80%` (`−$109,135.99`, Policy+EOQ `−$147,815.84 [79.26%]`).
    - Superseded Phase 6 frozen figures preserved under `historical_superseded` / collapsible UI disclosures.
- **CI/CD Workflows (`.github/workflows/ci.yml`, `.github/workflows/release.yml`, `scripts/container_smoke_test.py`):**
  - 5-job CI (`backend`, `frontend`, `integration`, `container`, `security`) and tag/dispatch-gated GHCR CD (`release.yml` with SBOM + provenance, `publish=false` dry-run default). *Configured locally — not yet executed on GitHub.*
- **Final UI Polish (`DataTable.tsx`, `workspace.css`, `LocalSourcesCard.tsx`):**
  - Fixed `390px` mobile `Nam / e` label wrapping in stacked record cards and added Docker `/imports` guidance.

## Earlier RC2 & Phase 10B Milestones
- `04195d7`: Help page maintainer email & GitHub profile link; Optimizer `uRelaxedMet` prefix-matching fix.
- `f860fb9`: Phase 10B medium/low audit fixes, local dataset discovery & live path checker, 9-step guided walkthrough tour, `/faq` (21 issues), `/help`, `/settings`, and `404` page.
- `d23d495`: High-severity audit fixes (Lab `NaN` → `422` & C34 banner, legacy model `integrity_status`, 4-digit timestamps, matrix caps, fallback relabeling).
- `03ae1a4` / `cfc1a35` / `2a8596d`: Immutable per-experiment artifacts, TreeSHAP parity, EOD review timing, path-indexed CRN compare, MILP oracle & fail-closed exports, Win32 handle-verified lifecycle, RC2-C34 recomputation.

## Known Limitations & Pending Before Publication
- Docker Linux engine was unreachable locally during Phase 11 (`BLOCKED` runtime image build & container smoke test).
- `LICENSE` file not yet present in repo root (`pyproject.toml` declares `MIT` — awaiting owner confirmation).
- Pre-RC2 custom model artifacts require retraining; M5/custom inventory metrics are simulated under explicit assumptions; default posture is single-user local/loopback (not multi-tenant SaaS).
