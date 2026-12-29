# OptiDemand — Demand Forecasting & Inventory Optimization Platform

An end-to-end, reproducible demand forecasting, probabilistic uncertainty, inventory simulation, Monte Carlo risk analysis, and HiGHS MILP budget optimization platform built locally with **Python 3.12**, **DuckDB/Parquet**, **LightGBM**, **SciPy HiGHS**, **FastAPI**, **React/TypeScript**, and **Apache ECharts**.

OptiDemand combines two strictly separated scopes:
1. **Official M5 Forecasting Research Benchmark (Read-Only):** Genuine out-of-core processing of all **59,181,090** store-item-day observations (`30,490` series × `1,941` days), full-scale `3,414,880` SKU-day inventory evaluation, and exact Shapley policy attribution.
2. **Custom Dataset Planning Application:** Upload your own CSV or Parquet sales history, inspect data quality and exceptions, train baselines and LightGBM Tweedie models, inspect native feature contributions, generate order recommendations, simulate replenishment policies, stress-test with CRN Monte Carlo, and solve constrained procurement budgets.

---

## Architecture

```mermaid
flowchart LR
  UI["React + TS + Vite UI<br/>(Apache ECharts, TanStack Table/Query)"] --> API["FastAPI /api/v1<br/>(Pydantic strict extra=forbid)"]
  API --> DB["SQLAlchemy 2.0 + Alembic<br/>(SQLite WAL / PostgreSQL)"]
  API --> Store["Isolated Storage<br/>(Parquet, .lgb.txt, .npy, SHA-256)"]
  API --> Workers["Fenced Subprocess Worker<br/>(RAM/Disk admission + SSE replay)"]
  API --> Engines["Pure Python Research Engines<br/>(Baselines, LightGBM, Sim, MC, HiGHS)"]
  API --> M5["Read-Only M5 Benchmarks<br/>(artifacts/benchmarks/*)"]
```

---

## Key Verified Capabilities
- **Data Ingestion & Quality:** CSV/Parquet upload with streaming byte cap (`50 MiB` upload / `55 MiB` request body default), pre-commit `/datasets/preview`, canonical optional column auto-detection (with explicit `null` exclusion), immutable versioning (`v1`, `v2`, …), and strict separation between **missing calendar dates** and **observed zero sales**.
- **Chart-First Forecasting:** Continuous observed history, distinct chronological validation vs future forecast origins, explicit `strict_model` & `strict_horizon` toggles, direct-horizon `P10–P90` residual intervals (date-aligned, never extrapolated onto tail days), keyed chart/table toggle with CSV/PNG parity, baseline Δ comparison, and **native LightGBM gain + TreeSHAP `pred_contrib=True` explainability** for custom datasets.
- **Result Integrity Snapshots:** Every calculation (`Inventory Planner`, `Policy Simulation`, `Monte Carlo`, `Budget Optimizer`, `Forecasting`) binds results to an immutable, collision-safe parameter & model-artifact snapshot (`useCalculationSnapshot`). Editing any assumption or retraining immediately marks results **Outdated** and disables UI exports (`CSV`, `JSON`, `Export Order CSV`, `Download Diagnostic CSV`, and `DataTable` `Export CSV`). *(Backend RC2 work hardens per-experiment immutable artifact directories and companion array SHA-256 verification.)*
- **Inventory Planning & Policy Simulation:** Deterministic leading-SKU resolution (`(-observed_volume, store_id, item_id)`), `"Why this order?"` backend-derived step breakdown (showing selected CSL/fill target basis, protection demand, safety stock adjustment, inventory position, MOQ, case pack, and capacity clamp), exact protection horizon `P = R + max(L − 1, 0)`, lost-sales & backorder modes, and capacity-clamped shortage recomputation.
- **Risk Analysis & Stress Testing:** Common random numbers (CRN) Monte Carlo comparing competing policies within a scenario using block-resampled residuals and demand/lead-time/cost shock presets, reproducible RNG seed, and server-side path-indexed paired **Baseline vs Stress** comparison (`POST /inventory/monte-carlo/compare`, `crn_scheme: path_indexed_v1`, `delta_direction: stress_minus_baseline`, paired `MC SE` & 95% CI, marginal P95 Δ, zero-demand valid pairs).
- **Portfolio Budget Optimizer (HiGHS MILP):** Discrete Multiple-Choice Knapsack minimizing protection-period expected relevant cost proxy (terminal surplus/shortage) subject to budget, optional warehouse capacity, MOQ, case pack, and `min_fill_rate_pct` (`0–100%`), with independent post-solver verification, distinct Funded/Partial/Deferred/No-order counts, and **fail-closed** `409` gating on standalone actionable optimization CSV exports.
- **Scalability & Usability:** Server-side debounced `/datasets/{id}/skus` ordered catalog search/filter/pagination (verified beyond 200 SKUs), browser-local **Saved Planning Scenarios** (schema v2), light (default) & dark themes, offline Inter typography, responsive layouts (`360px`–`1920px`).

---

## Official M5 Benchmark Results (Read-Only Research Scope)

### Data Reconciliation
| Population | Observation Count | Note |
|---|---:|---|
| Raw M5 source (`d_1..d_1941`) | **59,181,090** | `30,490` store-item series × `1,941` days |
| Active post-launch rows | **46,881,677** | Post first observed listing price proxy |
| Strict lag-56 pre-holdout eligible | **44,320,517** | Excludes cold-start 56d and locked holdout |
| Full 10-store H28 point training rows | **46,027,957** | Unique active pre-holdout rows |
| Locked final holdout (`d_1914..d_1941`) | **853,720** | `30,490` series × `28` days (opened once) |
| Phase 6D.6 full-scale simulation (`d_1802..d_1913`) | **3,414,880** | `30,490` series × `112` days (`4,628,919` units conserved) |

### Locked Holdout Leaderboard (`30,490` series × `28d`)
| Model | WRMSSE | WMAPE | RMSE | MAE | Rel. Bias |
|---|---:|---:|---:|---:|---:|
| **LightGBM Direct 3-Bucket (`Tweedie p=1.2`)** | **0.64816** | **71.82%** | **2.12201** | **1.03619** | **-5.80%** |
| Seasonal Naive (7d) | 0.86970 | 86.22% | 2.67689 | 1.24397 | -7.36% |
| Croston Classic | 1.05668 | 75.50% | 2.23810 | 1.08939 | -0.20% |
| TSB Intermittent | 1.06998 | 73.46% | 2.21089 | 1.05987 | -3.20% |

*PyTorch GRU was evaluated only on a **600-series CPU subset** (NOT full 30,490 SKUs). No LSTM model is implemented.*

### Policy Attribution & Full-Scale Inventory Simulation (`$2.00/line` fee, `30%` margin proxy)
Three **distinct, non-conflated** frozen comparisons are reported transparently:
- **Phase 6A initial baseline (`9,147` SKUs, 3 stores):** `-47.15%` (`$307,531.87 → $162,542.50`)
- **Phase 6D matched attribution (`9,147` SKUs, 3 stores, equal OOF residual std):** `-44.52%` (`$292,992.98 → $162,542.50`; exact Shapley `φ(Policy+EOQ) = -$165,015.41` [`82.68%` of `Σ|φ|`], `φ(Forecast) = +$32,259.24`, `φ(Safety Stock) = +$2,305.70`)
- **Phase 6D.6 full-scale replication (`30,490` SKUs, 10 stores, `112d`, empirical block SS):** **`-46.62%`** (`$959,522.85` SN7 `(R,S)` → `$512,196.25` LGBM `(R,s,S)+EOQ`; SN7 `(R,s,S)+EOQ` = **`$499,488.86`**, so LGBM costs **`+$12,707.39` / `+2.54%`**, 95% paired block-bootstrap CI `[−$7,201.03, +$31,023.56]`, i.e. no demonstrated matched-policy cost advantage)

> **Crucial disclosures:**
> 1. **Policy vs forecast attribution:** Under the `$2.00` fixed ordering fee, these simulated reductions are **primarily driven by `(R,s,S)` + EOQ batching**, not isolated LightGBM forecasting superiority over Seasonal Naive 7.
> 2. **Forecast timing correction (`RC2-C34` — frozen preserved + separately recomputed):** An independent audit found that the preserved Phase 6 M5 scripts (`run_phase6_experiments.py`, `run_phase6d_attribution.py`, `run_phase6d_full30k_112d.py`) indexed `weekly[t // 7, :, :P]` at review offset 6 (`d_1808`), consuming `d_1802..d_1814` instead of `d_1809..d_1821` (**7 days early** — a timing defect, NOT future-target leakage). Every frozen report is preserved unaltered. A separately versioned corrected 10-store rerun (`scripts/run_rc2_c34_corrected_m5.py --run` → `artifacts/benchmarks/rc2_c34_full30k_112d.json` & `rc2_c34_attribution.json`, exact EOD `(t+1)//7` slicing, `assert_conservation=True`, reusing the 30 leak-free cached shards `<= d_1913` in `29.3s`, peak RSS `1,072.62 MB`) confirms **lower costs & higher fill rates across all 5 policies** and preserves the qualitative finding that `(R,s,S)+EOQ` batching drives the reduction:
>    - **10-store corrected (`30,490` SKUs × `112d`):** `snaive7_rs` **`$854,902.55`** (`-10.90%`, fill `93.73%`), `snaive7_rss_eoq` **`$457,680.69`** (`-8.37%`, fill `98.24%`), `stsb7_rss_eoq` **`$477,866.82`** (`-7.05%`, fill `97.86%`), `lgbm_rs_block` **`$1,048,976.60`** (`-6.23%`, fill `94.05%`), `lgbm_rss_eoq_block` **`$484,673.72`** (`-5.37%`, fill `97.90%`). Matched-policy LGBM vs SN7: **`+$26,993.02` (`+5.90%`)**, 95% 7-day MBB CI `[+$13,587.69, +$35,607.35]`.
>    - **3-store corrected Shapley cube (`9,147` SKUs):** **`-41.80%`** (`-$109,135.99`, 95% CI `[−$125,733.56, −$89,919.98]`), `φ(Policy+EOQ) = -$147,815.84` (`79.26%` of `Σ|φ|`), `φ(Forecast) = +$37,090.37` (`19.89%`), `φ(Safety Stock) = +$1,589.48` (`0.85%`).
> 3. **Simulated outcomes only:** M5 and custom uploads contain no confirmed stockouts, lead times, or wholesale costs.

---

## Quick Start (Windows Local)

### Prerequisites
- **Python 3.12** (with [`uv`](https://docs.astral.sh/uv/) required for fresh setup unless `.venv` already exists)
- **Node.js `^20.19.0 || >=22.12.0`** (Vite 8 requirement) and `npm`

### One-Command Setup & Launch
```bat
Setup-OptiDemand.cmd
Start-OptiDemand.cmd
```
- **Enterprise UI:** `http://127.0.0.1:5173/`
- **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Stop cleanly:** `Stop-OptiDemand.cmd`
- Optional configuration: copy `.env.example` to `.env`.

### Manual Development Commands
```powershell
# Backend API
.venv\Scripts\alembic.exe upgrade head
.venv\Scripts\python.exe -m uvicorn optidemand.api.main:app --host 127.0.0.1 --port 8000

# Frontend
Push-Location frontend
npm.cmd install
npm.cmd run build
npm.cmd run preview -- --host 127.0.0.1 --port 5173 --strictPort
Pop-Location
```

---

## Testing & Verification
```powershell
# Backend lint & tests (no Kaggle M5 files needed)
.venv\Scripts\ruff.exe check src tests scripts alembic
.venv\Scripts\pytest.exe -m "not slow" -q

# Frontend checks & production build
Push-Location frontend
npm.cmd run typecheck; npm.cmd run lint; npm.cmd test -- --run; npm.cmd run build
Pop-Location
```

---

## Documentation
- [API Architecture](docs/API_ARCHITECTURE.md) · [API Contract](docs/API_CONTRACT.md) · [OpenAPI v1 JSON](docs/openapi_v1.json)
- [Frontend Integration Guide](docs/FRONTEND_INTEGRATION.md) · [Design Research](docs/FRONTEND_DESIGN_RESEARCH.md) · [API Coverage Matrix](docs/FRONTEND_API_COVERAGE.md)
- [Data Dictionary](docs/DATA_DICTIONARY.md) · [Metrics & Limitations](docs/METRICS_AND_LIMITATIONS.md) · [Security & Deployment](docs/SECURITY_AND_DEPLOYMENT.md)
- [Draft Release Notes](docs/RELEASE_NOTES_DRAFT.md)

## Third-Party Acknowledgements
Built with open-source libraries including DuckDB, Apache Arrow/Parquet, Polars, NumPy, Pandas, SciPy (HiGHS), LightGBM, PyTorch (CPU), FastAPI, SQLAlchemy, Alembic, React, TypeScript, Vite, Tailwind CSS, TanStack Query/Table, Radix UI, Lucide Icons, and Apache ECharts. Official M5 Forecasting dataset © Walmart / University of Nicosia (Makridakis Open Forecasting Center) — not redistributed in this repository.
