# OptiDemand REST API Contract (`/api/v1`)

Base URL (local development): `http://127.0.0.1:8000`  
Interactive Swagger UI: `http://127.0.0.1:8000/docs`  
ReDoc: `http://127.0.0.1:8000/redoc`  
OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`  
*(Preserved Phase 6E Inventory Optimization Research Lab remains independently live at `http://127.0.0.1:8768/`.)*

## Authentication & Isolation

- **Local dev default:** `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=true` assigns requests to owner `local` (or validated `X-Owner-Id` when `OPTIDEMAND_ALLOW_OWNER_HEADER_IN_DEV=true`).
- **Production / multi-tenant:** Set `OPTIDEMAND_API_KEYS_JSON='{"<secret-1>":"tenant_a","<secret-2>":"tenant_b"}'` (or `OPTIDEMAND_API_KEY`) and `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=false`. Every request derives `owner_id` exclusively from the matched secret key (`hmac.compare_digest`). Supplying a conflicting `X-Owner-Id` returns `403 Forbidden`.
- **Browser SSE note:** Native `EventSource` cannot attach custom `X-API-Key` headers. Use `fetch()` streaming with `Authorization`/`X-API-Key` headers or an authenticated same-origin reverse proxy/session cookie in browser clients.

## Database & Installation

- Local SQLite WAL default: `sqlite:///data/api/optidemand.db` (auto-migrated via Alembic `0001_initial_schema`).
- PostgreSQL: install with `uv pip install -e ".[api,postgres]"` and set:
  ```powershell
  $env:OPTIDEMAND_DATABASE_URL = "postgresql+psycopg://user:password@localhost:5432/optidemand"
  ```

## Unified Error Envelope

All errors (`400`, `401`, `403`, `404`, `409`, `413`, `422`, `500`) return:

```json
{
  "error": {
    "code": "idempotency_conflict",
    "message": "Idempotency key was already used with a different job payload.",
    "request_id": "9a1f2c...",
    "details": null
  }
}
```

## Endpoints

### Health
- `GET /api/v1/health` — liveness probe (`status`, `version`, `environment`).
- `GET /api/v1/ready` — DB connectivity, storage availability, dispatcher status, live free RAM/disk.

### Custom Datasets (Isolated from M5)
- `GET /api/v1/datasets/sample` — download `samples/custom_retail_sample.csv`.
- `GET /api/v1/datasets/schema` — canonical column schema & default mapping JSON.
- `POST /api/v1/datasets/upload` — multipart upload (`.csv` or `.parquet`, streaming byte-capped, optional `column_mapping_json` and `dataset_id` to append a new version). Returns `validation_report` distinguishing `observed_zero_sales_rows` vs `missing_calendar_dates_in_span`.
- `GET /api/v1/datasets` | `GET /api/v1/datasets/{id}` | `DELETE /api/v1/datasets/{id}`
- `GET /api/v1/datasets/{id}/versions` — full immutable version history & SHA-256 fingerprints.
- `GET /api/v1/datasets/{id}/eda` — demand summary, daily totals, weekly seasonality, top series, price/promo & intermittency stats.
- `POST /api/v1/datasets/{id}/features` — builds strictly causal per-series lag/rolling/intermittency/calendar/price features (`run_async=true` queues a job).

### Forecasting, Backtesting & Calibration
- `POST /api/v1/datasets/{id}/train` — trains selected baselines (`last_value_naive`, `seasonal_naive_7`, `moving_average_28`, `croston_sba`, `tsb_intermittent`, `seasonal_tsb_7`) and/or native LightGBM Tweedie (`lgbm_tweedie`, saved as `.lgb.txt` — never pickle). Automatically returns `skipped_insufficient_history` when pre-validation history < 28 days.
- `POST /api/v1/datasets/{id}/backtest` — chronological rolling-origin baseline backtest.
- `GET /api/v1/datasets/{id}/models` — registered model artifacts with SHA-256 checksums & metrics.
- `GET /api/v1/datasets/{id}/forecasts` — point forecasts & validation-residual `P10/P90` intervals (returns honest `fallback_used=true` using `seasonal_naive_7` when requested model artifact is absent).
- `GET /api/v1/datasets/{id}/calibration` — empirical residual quantile coverage, width, Winkler score, and pinball losses.

### Inventory Optimization & Exports
- `POST /api/v1/datasets/{id}/inventory/recommend` — single-SKU protection-period recommendation (`P = R + max(L - 1, 0)`) with MOQ, case-pack, and capacity-adjusted post-order shortage metrics.
- `POST /api/v1/datasets/{id}/inventory/simulate` — chronological multi-policy simulation (`seasonal_naive_7`, `lgbm_forecast_driven`, `lgbm_uncertainty_aware`, `ss_policy`).
- `POST /api/v1/datasets/{id}/inventory/monte-carlo` — CRN Monte Carlo simulation with configurable demand, lead-time, delay, holding & shortage multipliers.
- `POST /api/v1/datasets/{id}/inventory/optimize` — budget/capacity/fill-constrained HiGHS MILP vs heuristic baselines + SKU recommendations.
- `GET /api/v1/datasets/{id}/inventory/attribution` — honest status note (directs M5 multi-origin Shapley analysis to `/api/v1/benchmarks/m5/attribution`).
- `GET /api/v1/exports/{result_id}?fmt=json|csv` — safe attachment export (CSV formula-injection neutralized for string cells while preserving numeric values).

### Persistent Background Jobs
- `POST /api/v1/jobs` — submit `feature_build`, `train_models`, `inventory_simulate`, `monte_carlo`, `optimize_budget`, or `full_workflow` with optional `idempotency_key` (`202` created, `200` identical replay, `409` payload mismatch).
- `GET /api/v1/jobs` | `GET /api/v1/jobs/{job_id}` — status, stage, `progress_pct`, `elapsed_sec`, `eta_sec`, live RAM/CPU/disk telemetry, checkpoint flag.
- `GET /api/v1/jobs/{job_id}/events` — SSE event stream supporting `Last-Event-ID` replay & heartbeats.
- `GET /api/v1/jobs/{job_id}/logs` — downloadable JSONL log file.
- `POST /api/v1/jobs/{job_id}/cancel` | `/pause` | `/resume` | `/retry`
- `GET /api/v1/jobs/{job_id}/result` — SHA-256 verified result JSON.

### Read-Only Official M5 Benchmarks (Strictly Separate)
- `GET /api/v1/benchmarks/m5/summary`
- `GET /api/v1/benchmarks/m5/attribution`
- `GET /api/v1/benchmarks/m5/calibration`
- `GET /api/v1/benchmarks/m5/full-scale`

## Example PowerShell 5.1 Workflow

```powershell
# 1. Start the production API
.venv\Scripts\python.exe -m uvicorn optidemand.api.main:app --host 127.0.0.1 --port 8000

# 2. Health & readiness
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health
Invoke-RestMethod http://127.0.0.1:8000/api/v1/ready

# 3. Upload sample non-M5 dataset
curl.exe -s -X POST http://127.0.0.1:8000/api/v1/datasets/upload `
  -F "file=@samples/custom_retail_sample.csv" `
  -F "name=Acme Retail Demo"

# 4. Run full asynchronous 4-stage pipeline (replace <DS_ID>)
$body = @{ job_type = "full_workflow"; dataset_id = "<DS_ID>"; payload = @{ budget = 300.0 }; idempotency_key = "demo-1" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/jobs -ContentType "application/json" -Body $body
```
