# OptiDemand — Demand Forecasting & Inventory Optimization Platform

## v1.1.0 candidate · local model comparison

On Windows, run `Start-Docker.cmd` with Docker Desktop running. This starts LightGBM and XGBoost together and opens the browser after checking readiness at http://127.0.0.1:8080/ (default port). `Stop-Docker.cmd` stops the optidemand project without removing its containers or named volumes. For the default XGBoost and statistical build, use `docker compose up -d --build --wait`. Native users can install `python -m pip install -e ".[app,local-boost]"`.

Use only trusted local storage and datasets. Read [the LightGBM disclosure](docs/SECURITY_AND_DEPLOYMENT.md) before importing data. Select one or more models in Training & Configuration. Compare runs on the same validation window, then choose a trained booster under SHAP Explainability.

### Full datasets for verification

**Heavy RAM usage.** The [M5 store partitions](verification/m5) contain all 59,181,090 daily sales observations (30,490 series × 1,941 days). The 10 partitions include demand, category and state, without the separate calendar or price tables. A compressed file's size does not predict training memory. At an illustrative 120–350 bytes per row a full in-memory table alone could use 6.6–19.3 GiB. Allow several GiB of temporary disk for large imports. Use the smaller Showcase panels for interactive training.

Run `python scripts/verify_datasets.py` from the repository root with Python 3.12 and PyArrow. It checks the [SHA-256 manifest](verification/checksums.json) and row counts of all 13 Parquet files, then writes `samples/Full_M5.parquet` in batches. This does not train models. The default Docker mount discovers it under **Datasets → Local & downloaded datasets → Re-check paths**. Import is a separate action. To regenerate from original downloads use `scripts/prepare_full.py`.

| Source | Verification data | Daily rows |
|---|---|---:|
| M5 Forecasting Accuracy | All stores, d_1 through d_1941 | 59,181,090 |
| Store Item Demand Forecasting | [All daily sales](samples/Full_Store_Item.parquet) | 913,000 |
| UCI Online Retail | [Positive quantities by country, product and date](samples/Full_Online_Retail.parquet), excluding negative prices | 305,478 |
| Superstore Sales | [All orders aggregated by region, product and date](samples/Full_Superstore.parquet) | 9,977 |

Transaction extracts omit customer and invoice details and leave unobserved days absent. Source dataset terms apply independently of the software licence. Online Retail attribution: Chen, D. (2015), [Online Retail, UCI Machine Learning Repository](https://doi.org/10.24432/C5BW33).

The local workspace defaults to no fixed upload byte or row ceiling. Large daily imports use disk-backed aggregation and require valid dates, nonnegative units and nonblank keys. The preview samples up to 100,000 rows. The memory estimate is illustrative and the timer assumes 200k rows/s plus 25 MB/s for reads. Public deployments and model training retain separate resource controls.

### Local dataset showcase

Run `python scripts/prepare_showcase.py` from the repository root with the app installed. Supply the original M5 sales_train_evaluation.csv in data/raw/m5 and store_item_demand_train.csv, online_retail_uci.csv and superstore_sales.csv in data/external_test. Generated CSVs stay in samples/ on the host, excluded from Git and images. With the default Docker mount, open **Datasets → Local & downloaded datasets → Re-check paths → Import into workspace** for each Showcase entry.

- M5 uses the benchmark sample of 108 series over 504 days. The historical full M5 summary stays in Research.
- Store Item covers the first two stores and last 504 days.
- Online Retail uses 60 frequent UK stock codes with positive sales and prices. Superstore uses region and subcategory as the series key. Both aggregate by day, choose series by active days in the first half, and treat absent transactions as zero sales. This assumption can include closures and unavailable products.

Train LightGBM and XGBoost under **Forecasting → Training & Configuration**, then choose **View SHAP**. Switch boosters with **Explain model** and scroll past global gain importance for signed TreeSHAP contributions. Append `&tab=shap` to a forecasting URL containing the dataset ID to open this tab directly.

The [108-series benchmark](docs/mini_benchmark.md) is separate from the historical M5 results below. Seasonal TSB led model selection. XGBoost led the final accuracy check.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![React + TypeScript](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=111827)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> *Note: CI and GHCR release workflows are configured locally under `.github/workflows/`. No GitHub Actions status badge is shown until hosted workflows execute on a remote repository.*

An end-to-end, reproducible **retail demand forecasting, probabilistic uncertainty, inventory simulation, Monte Carlo risk analysis, and HiGHS MILP budget optimization** platform built to run completely locally with **Python 3.12**, **DuckDB/Parquet**, **XGBoost (CPU)** (`xgboost-cpu` in the hardened production app; optional **LightGBM** for reproducing historical M5 research benchmarks), **SciPy HiGHS**, **FastAPI**, **React/TypeScript**, and **Apache ECharts**.

OptiDemand separates two scopes strictly:
1. **Official M5 Forecasting Research Benchmark (Read-Only):** Out-of-core processing of all **59,181,090** store-item-day observations (`30,490` series × `1,941` days), full-scale `3,414,880` SKU-day inventory evaluation, and exact 3-player Shapley policy attribution (historical research runs generated with LightGBM `lgbm_store_direct_3bucket`). Compact aggregate summaries (`benchmarks/m5_summary/`, `28.7 KB`, zero raw Kaggle data or SKU IDs) ship tracked for clean clones and containers.
2. **Custom Dataset Planning Application:** Import CSV/Parquet sales histories (or discover approved files via the local `/imports` folder), inspect data quality, train statistical baselines and **XGBoost Tweedie (`p=1.2`)** models, explore native gain + exact TreeSHAP contributions, calculate order recommendations, stress-test with path-indexed CRN Monte Carlo, and solve constrained procurement budgets.

---

## Product Screenshots

| Overview (Light) | Overview (Dark) |
|---|---|
| ![OptiDemand Overview Light](docs/screenshots/overview-light.png) | ![OptiDemand Overview Dark](docs/screenshots/overview-dark.png) |

| Forecasting & Intervals | Inventory Recommendation |
|---|---|
| ![Forecasting Chart](docs/screenshots/forecasting.png) | ![Inventory Recommendation](docs/screenshots/inventory-recommendation.png) |

| Monte Carlo Risk Analysis | Budget Optimizer Diagnostics |
|---|---|
| ![Monte Carlo Risk Analysis](docs/screenshots/risk-analysis.png) | ![Budget Optimizer Infeasible Diagnostics](docs/screenshots/optimizer-diagnostics.png) |

| Research Benchmarks (M5 C34) | FAQ & Troubleshooting |
|---|---|
| ![M5 Research Benchmarks](docs/screenshots/benchmarks.png) | ![FAQ Help Center](docs/screenshots/faq-help-center.png) |

---

## Architecture

```mermaid
flowchart LR
  Browser["Browser (Same-Origin)"] --> Web["web · Nginx (unprivileged :8080)<br/>Static Vite dist + /api proxy + SSE"]
  Web -->|"http://api:8000/api/*"| API["api · FastAPI /api/v1 (--workers 1)<br/>Strict Pydantic extra=forbid + tini"]
  API --> DB["SQLAlchemy 2.0 + Alembic<br/>(SQLite WAL / PostgreSQL)"]
  API --> Store["Isolated Storage Volume<br/>(Parquet, .xgb.json, .npy, SHA-256)"]
  API --> Imports["Read-Only /imports Mount<br/>(local_sources path checker)"]
  API --> Engine["Pure Python Engines<br/>(Baselines, XGBoost CPU, Sim, MC, HiGHS)"]
  API --> M5["Read-Only M5 Benchmarks<br/>(local artifacts -> bundled summary)"]
```

---

## Quick Start

### Option A — Docker Compose (Recommended Portable Run)
Uses isolated ports (`127.0.0.1:8080` only; API stays internal) so it never conflicts with native ports `5173`/`8000`/`8768`.

```bash
cp .env.example .env
docker compose up --build
```
- **App UI:** `http://127.0.0.1:8080/`
- **Proxied API Readiness:** `http://127.0.0.1:8080/api/v1/ready`
- **Dataset Discovery in Docker:** Windows paths (e.g. `C:\Users\you\Downloads`) are not accessible inside Linux containers. Set `OPTIDEMAND_IMPORT_HOST_DIR` in `.env` to a single approved folder — it mounts **read-only** at `/imports`. Arbitrary host path registration is disabled in container mode.
- **Stop (preserving volumes):** `docker compose stop` or `docker compose down` (never pass `-v` unless you intentionally want to delete persisted datasets and models).
- **Smoke Test:** `python scripts/container_smoke_test.py --base-url http://127.0.0.1:8080 --check-restart`

### Option B — Windows Native Installation
**Prerequisites:** Python `3.12` (with [`uv`](https://docs.astral.sh/uv/)), Node.js `^20.19.0 || >=22.12.0`, and `npm`.

```bat
Setup-OptiDemand.cmd
Start-OptiDemand.cmd
```
- **Enterprise UI:** `http://127.0.0.1:5173/`
- **Swagger OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Stop cleanly:** `Stop-OptiDemand.cmd`

### Using Published Container Images & Rollback (`compose.prod.yaml`)
Once a release tag (`vX.Y.Z`) is pushed to GitHub and GHCR images are published by `.github/workflows/release.yml`:
```bash
export GHCR_OWNER=120watt
export OPTIDEMAND_IMAGE_TAG=0.1.0
export OPTIDEMAND_API_KEY="replace-with-strong-secret"
docker compose -f compose.prod.yaml pull
docker compose -f compose.prod.yaml up -d
```
**Rollback:**
1. Back up `/app/data/db` and `/app/data/storage` volumes before every upgrade.
2. Pin `OPTIDEMAND_IMAGE_TAG` to the previous verified semver or immutable `sha-<commit>` tag.
3. Run `docker compose -f compose.prod.yaml up -d` (if a future release introduces a breaking schema migration, restore the matching pre-upgrade DB backup).

---

## Core User Workflow
1. **Select or Import Data** (`/datasets`): Explore `samples/custom_retail_sample.csv`, upload CSV/Parquet, or inspect auto-discovered files with live path health checks (`Ready`, `File missing / moved`, `Exceeds cap`).
2. **Overview & Data Quality** (`/`): Filter by date/store/category/SKU. Missing calendar dates stay `null` (chart gaps), strictly distinct from observed zero sales.
3. **Forecasting & Explainability** (`/forecasting`): Train Seasonal Naive, Moving Average, Croston/SBA, TSB, and XGBoost Tweedie chronologically (optional LightGBM remains available in the `.[ml]` research extra); compare horizons, calibrated direct-day `P10–P90` bands, and TreeSHAP contributions.
4. **Inventory Planner & Risk** (`/inventory`, `/risk`): Compute exact protection-period `P = R + max(L − 1, 0)` order recommendations, run lost-sales/backorder simulations, and compare Baseline vs Stress scenarios with path-indexed CRN Monte Carlo.
5. **Budget Optimizer** (`/optimizer`): Solve discrete Multiple-Choice Knapsack with SciPy HiGHS (`budget`, `total_capacity`, `MOQ`, `case_pack`, `min_fill_rate_pct` in `0–100`). Infeasible plans fail closed (`HTTP 409` on actionable CSV export) and show diagnostics.
6. **Guided Tour, FAQ & Help**: First-visit 9-step walkthrough (replayable via Topbar Compass), searchable `/faq` (21 categorized fixes with numbered steps and deep links), `/help` issue reporter, and `/settings` live diagnostics.

---

## Official M5 Benchmark Results (Primary: RC2-C34 Timing-Corrected)

All benchmark endpoints (`/api/v1/benchmarks/m5/*`) are strictly read-only, clearly labeled as **not computed during the current session**, and fall back gracefully from full local `artifacts/benchmarks/` to compact tracked aggregate summaries in `benchmarks/m5_summary/`.

### Data Reconciliation
| Population | Observations | Note |
|---|---:|---|
| Raw M5 source (`d_1..d_1941`) | **59,181,090** | `30,490` store-item series × `1,941` days |
| Active post-launch rows | **46,881,677** | Post first observed listing price proxy |
| Strict lag-56 pre-holdout eligible | **44,320,517** | Excludes cold-start 56d and locked holdout |
| Locked final holdout (`d_1914..d_1941`) | **853,720** | `30,490` series × `28` days (opened once) |
| Full-scale simulation (`d_1802..d_1913`) | **3,414,880** | `30,490` series × `112` days (`4,628,919` units conserved) |

### Locked Holdout Leaderboard (`30,490` series × `28d`)
| Model | WRMSSE | WMAPE | RMSE | MAE | Rel. Bias |
|---|---:|---:|---:|---:|---:|
| **LightGBM Direct 3-Bucket (`Tweedie p=1.2`)** | **0.64816** | **71.82%** | **2.12201** | **1.03619** | **-5.80%** |
| Seasonal Naive (7d) | 0.86970 | 86.22% | 2.67689 | 1.24397 | -7.36% |
| Croston Classic | 1.05668 | 75.50% | 2.23810 | 1.08939 | -0.20% |
| TSB Intermittent | 1.06998 | 73.46% | 2.21089 | 1.05987 | -3.21% |

*PyTorch GRU was evaluated on a **600-series CPU subset only** (not all `30,490` SKUs). No LSTM model is implemented.*

### Primary 10-Store, 112-Day Inventory Simulation — RC2-C34 Corrected (`$2.00/line`, `30%` margin proxy)
Independently verified from `artifacts/benchmarks/rc2_c34_full30k_112d.json` (exact EOD `(t+1)//7` slicing, `4,628,919.0` demand units conserved, `holding + ordering + stockout == total_relevant_cost` for every policy):

| Policy | Total Relevant Cost | Fill Rate | Cycle SL | Orders |
|---|---:|---:|---:|---:|
| **Seasonal Naive 7d `(R,s,S)+EOQ`** | **$457,680.69** | **98.24%** | **97.74%** | 98,833 |
| Seasonal TSB 7d `(R,s,S)+EOQ` | $477,866.82 | 97.86% | 96.96% | 109,023 |
| LightGBM `(R,s,S)+EOQ` (Block SS) | $484,673.72 | 97.90% | 96.85% | 114,221 |
| Seasonal Naive 7d `(R,S)` | $854,902.55 | 93.73% | 90.92% | 249,976 |
| LightGBM `(R,S)` (Block SS) | $1,048,976.60 | 94.05% | 90.29% | 359,643 |

- **Matched-policy comparison (`lgbm_rss_eoq_block` vs `snaive7_rss_eoq`):** **`+$26,993.02`** from unrounded daily arrays (**`+5.90%`**, 95% 7-day MBB CI `[+$13,587.69, +$35,607.35]`). *(Difference of rounded display totals is `$484,673.72 − $457,680.69 = +$26,993.03`, `$0.01` rounding.)*
- **Cross-policy comparison (`lgbm_rss_eoq_block` vs `snaive7_rs`):** **`−$370,228.83`** (`−43.31%`, 95% CI `[−$401,350.34, −$329,380.28]`).
- **RC2-C34 3-Store Shapley Attribution (`9,147` SKUs, `CA_1`, `TX_2`, `WI_2`, `112d`):** **`−41.80%`** (`−$109,135.99`, 95% CI `[−$125,733.56, −$89,919.98]`):
  - **Policy+EOQ (`(R,s,S)+EOQ` vs `(R,S)`):** **`−$147,815.84`** (`79.26%` of `Σ|φ|`)
  - **Forecast (LightGBM vs SN7):** `+$37,090.37` (`19.89%` of `Σ|φ|`)
  - **Safety Stock (Block vs Normal):** `+$1,589.48` (`0.85%` of `Σ|φ|`)

> **Important interpretation:** A more accurate point forecast (LightGBM WRMSSE `0.64816` vs SN7 `0.86970`) can still produce a **higher simulated inventory cost** under a fixed ordering fee (`$2.00/line`) when it triggers more replenishment orders. All inventory metrics are **simulated outcomes under explicit assumptions**, not observed commercial P&L.

<details>
<summary><strong>Historical / Superseded Results (Frozen Phase 6 — 7-day-early timing defect)</strong></summary>

Preserved unaltered in local `artifacts/benchmarks/` for auditability only — **do not cite as primary results**. Earlier Phase 6 scripts indexed `weekly[t // 7]` instead of `(t + 1) // 7` (consuming forecasts 7 days early; zero future-target leakage):
- Phase 6A initial baseline (`3` stores): `−47.15%` (`$307,531.87 → $162,542.50`)
- Phase 6D matched attribution (`3` stores): `−44.52%` (`$292,992.98 → $162,542.50`)
- Phase 6D.6 frozen 10-store replication: SN7 `(R,S)` `$959,522.85`, SN7 `(R,s,S)+EOQ` `$499,488.86`, STSB7 `(R,s,S)+EOQ` `$514,100.59`, LGBM `(R,S)` `$1,118,631.14`, LGBM `(R,s,S)+EOQ` `$512,196.25` (`−46.62%` vs SN7 `(R,S)`; `+$12,707.39 / +2.54%` vs SN7 `(R,s,S)+EOQ`).
</details>

---

## CI/CD & Testing
- **CI (`.github/workflows/ci.yml`):** 5 independent jobs — `backend` (Ruff + pytest), `frontend` (`npm ci`, typecheck, ESLint, Vitest, build), `integration` (minimal `.[app]` fixture pipeline), `container` (Compose validate, build, smoke test, restart persistence), and `security` (`npm audit --omit=dev` gate + dev-only report + `pip-audit`).
- **CD (`.github/workflows/release.yml`):** Builds and publishes `ghcr.io/<owner>/optidemand-{api,web}` with semver/`sha-*` tags, lowercase owner normalization, non-root UID & Alembic assertions, and `IMAGE_IDENTITIES.json` verification on explicit `v*.*.*` tags or manual dispatch (`publish=true`). Does **not** auto-deploy anywhere.
- **Measured Docker footprint (local Linux engine `29.10.1`, clean `git archive` build):** `optidemand-api` `1.32 GB` (`125.67s` cold / `102.66s` rebuild, `~170–189 MiB` runtime RAM, UID `10001`, Python `3.12.16`, `41` packages); `optidemand-web` `76.8 MB` (`58.94s`, `~19 MiB` runtime RAM, UID `101`); stack readiness `~12s`.

```powershell
# Local verification
.venv\Scripts\ruff.exe check src tests scripts alembic
.venv\Scripts\pytest.exe -m "not slow" -q
Push-Location frontend; npm.cmd run typecheck; npm.cmd run lint; npm.cmd test -- --run; npm.cmd run build; Pop-Location
```

---

## 5-Minute Recruiter Demonstration Guide
1. **Minute 1 — Overview & Data Honesty (`/`):** Open `Sample Retail Dataset`, toggle light/dark mode, and point out calendar gaps (`null`) vs recorded zeros (`0`).
2. **Minute 2 — Ingestion & Local Sources (`/datasets`):** Inspect live path checking and explain the heavy RAM estimate and `/imports` container mounting.
3. **Minute 3 — Forecasting & Explainability (`/forecasting`):** Compare `LightGBM` vs `Seasonal Naive (7d)`, show direct-horizon `P10–P90` bands, toggle `View as table`, and open TreeSHAP explanations.
4. **Minute 4 — Risk & Optimization (`/inventory`, `/optimizer`):** Show `"Why this order?"` calculation steps, edit a parameter to show automatic `Outdated` export lock, then run `Zero Capacity` / `Infeasible ($25 / 95%)` to demonstrate fail-closed HiGHS diagnostics.
5. **Minute 5 — Benchmarks & Engineering Rigor (`/benchmarks`, `/faq`):** Show **RC2-C34** primary results (explaining honestly why EOQ batching drove `79.26%` of simulated cost reduction), open `FAQ & Fixes`, and highlight single-worker Docker Compose + CI/CD workflows.

---

## Limitations & Troubleshooting
- Official M5 and custom CSVs contain no confirmed stockouts, on-hand inventory, wholesale costs, or supplier lead times.
- Single-user loopback/local deployment posture by default — **not** a public multi-tenant SaaS without configured API keys/OIDC, TLS reverse proxy, and PostgreSQL.
- `SavedScenarios` persists in browser `localStorage` only.
- Pre-RC2 custom model artifacts lack `manifest_sha256` and require retraining.
- Known upstream advisory: `lightgbm==4.7.0` (`CVE-2026-92786`, no PyPI fix yet; mitigates via server-only SHA-256-verified model storage — see [Security & Deployment](docs/SECURITY_AND_DEPLOYMENT.md)).
- For interactive error troubleshooting, visit `/faq` in the app.

## Documentation, Support & License
- [API Architecture](docs/API_ARCHITECTURE.md) · [API Contract](docs/API_CONTRACT.md) · [OpenAPI v1 JSON](docs/openapi_v1.json)
- [Security & Deployment](docs/SECURITY_AND_DEPLOYMENT.md) · [Metrics & Limitations](docs/METRICS_AND_LIMITATIONS.md) · [Data Dictionary](docs/DATA_DICTIONARY.md)
- [Frontend Integration](docs/FRONTEND_INTEGRATION.md) · [Design Research](docs/FRONTEND_DESIGN_RESEARCH.md) · [Third-Party Notices](docs/THIRD_PARTY_NOTICES.md)
- [Draft Release Notes (v1.0.0)](docs/RELEASE_NOTES_DRAFT.md) · [GitHub Publication Guide](docs/GITHUB_PUBLICATION_GUIDE.md)

**Support:** `devsrivastava54@gmail.com` · GitHub: [github.com/120watt](https://github.com/120watt)

**License:** OptiDemand source code is licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Devansh Srivastava`). Official M5 Forecasting dataset © Walmart / University of Nicosia (Makridakis Open Forecasting Center) — **not** redistributed in this repository; see [Third-Party Notices](docs/THIRD_PARTY_NOTICES.md).
