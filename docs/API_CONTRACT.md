# OptiDemand REST API Contract (`/api/v1`)

Base URL (local development): `http://127.0.0.1:8000`  
Interactive Swagger UI: `http://127.0.0.1:8000/docs`  
ReDoc: `http://127.0.0.1:8000/redoc`  
OpenAPI JSON (live): `http://127.0.0.1:8000/openapi.json`  
Versioned Contract Snapshot: [openapi_v1.json](openapi_v1.json) (`35` paths, schema version `1.0.0` / Phase 7G)  
*(Preserved Phase 6E Inventory Optimization Research Lab remains independently live at `http://127.0.0.1:8768/`.)*

## Authentication & Isolation

- **Local dev default:** `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=true` assigns requests to owner `local` (or validated `X-Owner-Id` on loopback when `OPTIDEMAND_ALLOW_OWNER_HEADER_IN_DEV=true`).
- **Production / multi-tenant:** Set `OPTIDEMAND_API_KEYS_JSON='{"<secret-1>":"tenant_a","<secret-2>":"tenant_b"}'` (or `OPTIDEMAND_API_KEY`) and `OPTIDEMAND_ALLOW_UNAUTHENTICATED_LOCAL=false`. Every request derives `owner_id` exclusively from the matched secret key (`hmac.compare_digest`). Conflicting `X-Owner-Id` returns `403 Forbidden`.
- **Browser SSE note:** Native `EventSource` cannot attach custom `X-API-Key` headers. Use `fetch()` streaming with `X-API-Key` headers or an authenticated same-origin reverse proxy/session cookie.

## Recommended Execution Sequence

1. `GET /api/v1/capabilities` — read upload/panel/history limits, supported models, defaults, and worker state.
2. `POST /api/v1/datasets/upload` — upload CSV or Parquet (canonical optional columns auto-detected!). Inspect `validation_report`.
3. `GET /api/v1/datasets/{id}/eda` and/or `POST /api/v1/datasets/{id}/features` — inspect demand structure & build causal features.
4. `POST /api/v1/datasets/{id}/train` — train baselines and/or `lgbm_tweedie` (default `horizon_days=14`, `validation_days=14`).
5. `GET /api/v1/datasets/{id}/forecasts` — fetch forecasts & residual intervals (respect `strict_horizon` / `extrapolated_days`!).
6. `POST /api/v1/datasets/{id}/inventory/simulate` — aligned causal multi-policy simulation (default `eval_days=14` matches training default!).
7. `POST /api/v1/datasets/{id}/inventory/optimize` — budget/capacity/fill HiGHS MILP (inspect `solution_available` before acting on `recommendations`!).
8. `GET /api/v1/exports/{result_id}?fmt=csv` — actionable CSV (returns `409 optimization_infeasible` on infeasible plans; pass `?mode=diagnostic` for labelled non-actionable diagnostics).

*(Or run steps 3–7 asynchronously with full config parity via `POST /api/v1/jobs` with `job_type="full_workflow"`.)*

## Automatic Column Mapping & Feature Usage Disclosure

- Required columns (default names): `date`, `store_id`, `item_id`, `units_sold`.
- Optional columns auto-detected when omitted from `column_mapping_json`:
  - `price`: `unit_price` → `price`
  - `promo`: `promo_flag` → `promo`
  - `holiday`: `holiday_flag` → `holiday`
  - `category`: `category`
  - `region`: `region`
- **Intentional exclusion:** Passing explicit `null` (e.g. `{"price": null}`) excludes that column even if present in the file. Explicit non-null mappings take precedence and fail loudly (`400 missing_mapped_optional_columns`) if absent.
- **Validation report** includes `mapping_source`, `detected_optional_columns`, `explicitly_excluded_columns`, `unmapped_file_columns`, `null_price_rows`, `invalid_or_nonpositive_price_rows`, `observed_zero_sales_rows`, `missing_calendar_dates_in_span`, and `feature_usage_disclosure`.
- **Honest model usage:** `promo`, `holiday`, `price`, and `region` are preserved in canonical Parquet, EDA, and causal feature tables, and `price` feeds inventory unit cost via `assumed_gross_margin`. Custom `lgbm_tweedie` currently consumes `lag_1`, `lag_7`, `lag_14`, `rmean_7`, `rmean_28`, `rstd_28`, `zero_prop_28`, `dow`, `is_weekend`, `horizon_step`, and `group_code (store_id|category)` only — future promo/holiday/price covariates are not required on upload.

## Horizon Integrity, Simulation Consistency & Infeasibility Semantics

- **Forecast horizon integrity:** When `requested_horizon_days > trained_horizon_days` (or no artifact satisfies `strict_horizon=true`):
  - `strict_horizon=true` → HTTP `422 horizon_not_trained` (even when `strict_model=false`).
  - `strict_horizon=false` → explicitly returns `fallback_used=true`, `extrapolated_days > 0`, `extension_method="periodic_{k}d_tail_repeat"` (`k = min(7, trained_horizon_days)`), `interval_calibration_applicable=false`, and sets `p10`/`p90` entries on extrapolated tail days to `null`.
- **Simulation consistency:** Defaults align (`validation_days=14`, `eval_days=14`), and unequal `horizon_days < validation_days` align validation to the final `eval_h` days ending at dataset tail. Responses include `model_requested`, `model_used`, `fallback_used`, `fallback_reason`, `prediction_origin`, `eval_start_date`, `eval_end_date`, `prediction_boundary_padded`, `prediction_boundary_max_padded_days`, `prediction_boundary_note`, and `supported_evaluation_windows`. Pass `strict_model=true` to return HTTP `422 model_window_unavailable` instead of falling back to `moving_average_28_causal`.
- **Optimization feasibility:**
  - `solution_available=true` only when HiGHS returns a feasible solution **and** independent post-solver verification confirms candidate indices, quantity-to-candidate consistency, budget, capacity, MOQ, case-pack, and fill-rate constraints.
  - Legitimate `$0`-budget zero-order plans (`min_fill_rate_pct=null`) report `solution_available=true` and `is_zero_order_plan=true`.
  - Infeasible, grid-limited, legacy/unverified, or no-incumbent-timeout runs block actionable CSV exports fail-closed with HTTP `409 optimization_infeasible` (`?mode=diagnostic` returns a labelled non-actionable CSV).

## Strict Request Validation & Units

- All request schemas and typed nested job payloads use `extra="forbid"` and `allow_inf_nan=False`.
- Unknown fields return HTTP `422` with actionable hints (e.g. `min_fill_rate` → `"Did you mean 'min_fill_rate_pct' (percentage 0-100, e.g. 95.0 for 95%)?"`).
- **Key units:**
  - `optimize.min_fill_rate_pct`: **percentage `0–100`** (e.g. `95.0` for 95%).
  - `params.target_fill_rate` & `params.target_service_level`: **decimal `(0.05, 0.999)`** (e.g. `0.95` for 95%).
  - `budget`: dollars `$ >= 0`.
  - `total_capacity`, `current_inventory`, `outstanding_orders`: physical units `>= 0`.

## Unified Error Envelope

```json
{
  "error": {
    "code": "validation_error",
    "message": "Request validation failed: Did you mean 'min_fill_rate_pct' (percentage 0-100, e.g. 95.0 for 95%)?",
    "request_id": "9a1f2c...",
    "details": [{ "loc": ["body", "min_fill_rate"], "msg": "Extra inputs are not permitted", "type": "extra_forbidden", "hint": "..." }]
  }
}
```

## Endpoints (`35` Paths)

- **Health & Capabilities:** `GET /api/v1/health`, `/ready`, `/capabilities`
- **Datasets:** `GET /datasets/sample`, `/schema`, `POST /datasets/upload`, `GET /datasets`, `GET|DELETE /datasets/{id}`, `GET /datasets/{id}/versions`, `/eda`, `POST /datasets/{id}/features`
- **Forecasting:** `POST /datasets/{id}/train`, `/backtest`, `GET /datasets/{id}/models`, `/forecasts`, `/calibration`
- **Inventory & Exports:** `POST /datasets/{id}/inventory/recommend`, `/simulate`, `/monte-carlo`, `/optimize`, `GET /datasets/{id}/inventory/attribution`, `GET /exports/{result_id}?fmt=json|csv&mode=actionable|diagnostic`
- **Background Jobs:** `POST /jobs`, `GET /jobs`, `GET /jobs/{id}`, `/events` (SSE), `/logs` (JSONL), `/result`, `POST /jobs/{id}/cancel|pause|resume|retry`
- **Read-Only M5 Benchmarks:** `GET /benchmarks/m5/summary|attribution|calibration|full-scale`

## PowerShell 5.1 Example

```powershell
# Upload sample dataset (canonical optional columns auto-detected!)
curl.exe -s -X POST http://127.0.0.1:8000/api/v1/datasets/upload `
  -F "file=@samples/custom_retail_sample.csv" `
  -F "name=Acme Retail Demo"

# Submit typed full_workflow job with explicit config parity
$body = @{
  job_type = "full_workflow"
  dataset_id = "<DS_ID>"
  payload = @{
    horizon_days = 14
    validation_days = 14
    budget = 250.0
    max_skus = 12
    min_fill_rate_pct = 90.0
    include_monte_carlo = $false
  }
  idempotency_key = "demo-parity-1"
} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/jobs -ContentType "application/json" -Body $body
```
