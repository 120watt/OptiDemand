# OptiDemand v0.1.0-rc1 — Draft Release Notes (Not Published)

> **Draft only — local release candidate prepared for independent review. No GitHub push, tag, or public release has been performed.**

## Highlights
- **Genuine Full-Scale M5 Research Foundation (`59,181,090` raw store-item-day rows):**
  - Out-of-core DuckDB + ZSTD Parquet + Polars pipeline with strict chronological hygiene and leakage regression tests.
  - 10 sequential store-specific LightGBM `Tweedie(p=1.2)` models × 3 direct horizon buckets (`WRMSSE 0.64816`, `WMAPE 71.82%`, `RMSE 2.12201`, Bias `-5.80%` on locked `d_1914..d_1941` holdout).
  - Phase 5B pre-holdout research (Hurdle LightGBM, Seasonal TSB, 5-loss GRU ablation on 600-series subset, nested calibration) preserved separately.
  - Full-scale `30,490 × 112d` (`3,414,880` SKU-days) inventory simulation & exact 3-player Shapley attribution (`-46.62%` full-scale / `-44.52%` matched 3-store / `-47.15%` initial Phase 6A — all transparently attributed primarily to `(R,s,S)` + EOQ batching under `$2.00` order fee).
- **Production-Oriented FastAPI Backend (`/api/v1`):**
  - SQLAlchemy 2.0 + Alembic migrations (SQLite WAL local default, PostgreSQL portable), fenced subprocess workers with resource-aware admission & SSE replay.
  - Isolated custom CSV/Parquet ingestion with auto-detected canonical optional columns, missing-date vs zero-sales preservation, scalable `/skus` search/pagination, native `.lgb.txt` `/explain` gain & TreeSHAP contributions, strict `strict_model`/`strict_horizon` semantics, and fail-closed HiGHS MILP exports.
- **Enterprise React + TypeScript Frontend (`frontend/`):**
  - Light default + Dark mode, offline Inter typography, lazy tree-shaken ECharts (`493.24 kB` initial JS / `156.66 kB` gzip).
  - Workspaces: Overview (with calculated exceptions & drill-downs), Datasets & 4-Step Import Wizard, Chart-first Forecasting (direct-horizon P10–P90 bands, keyed chart/table toggle, native LightGBM Explainability), Inventory Planner (`"Why this order?"` step breakdown + Policy Simulation), Risk Analysis (Baseline vs Stress same-seed delta), Budget Optimizer (friendly labels, allocation table, infeasibility diagnostics), Jobs & Experiments (SSE live progress), and Read-Only M5 Benchmarks.
  - Request-snapshot integrity hook (`useCalculationSnapshot`) with collision-safe serialization, artifact revision invalidation, race cancellation, and export disabling across all outdated calculations.
- **Reproducibility & Tooling:**
  - Windows `Setup-OptiDemand.cmd`, `Start-OptiDemand.cmd`, `Stop-OptiDemand.cmd`, `.env.example`, and `.github/workflows/ci.yml`.

## Known Limitations
- Simulated inventory assumptions only (no confirmed stockouts, wholesale costs, or supplier lead times in M5 or custom sales CSVs).
- Custom `lgbm_tweedie` currently uses 11 lag/rolling/intermittency/calendar/group features (promo/holiday/price/region are stored and explored but not yet fed into custom LightGBM).
- GRU evaluated on 600-series CPU subset only; no LSTM implemented.
- `SavedScenarios` persists in browser `localStorage` only.
- Final independent Codex review pending quota reset.
