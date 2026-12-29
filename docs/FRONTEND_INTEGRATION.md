# Frontend Integration Guide (OptiDemand API v1)

This guide defines how the upcoming React + TypeScript frontend (Phase 8) should consume the OptiDemand FastAPI backend (`/api/v1`) without duplicating business logic or misrepresenting model outputs, fallback states, or infeasible plans.

Machine-readable OpenAPI contract: [openapi_v1.json](openapi_v1.json) (live at `http://127.0.0.1:8000/openapi.json`).

---

## 1. App Bootstrap & Feature Gating
Call `GET /api/v1/capabilities` on startup. Use its response to drive UI constraints dynamically:
- `upload_limits.max_upload_bytes`, `max_csv_rows`, `max_columns`
- `panel_limits.max_dense_panel_cells`, `max_forecast_horizon_days`, `max_optimize_skus`, `max_mc_paths`
- `history_requirements.min_days_lgbm_pre_validation` (`28d`) & `cold_start_threshold_days` (`7d`)
- `supported_models` & `supported_job_types`
- `workers.dispatcher_running`, `max_concurrent_jobs`, `available_ram_gb`, `disk_free_gb`
- `auth_mode.auth_required` (prompt for `X-API-Key` only when `true`)
- `feature_usage_disclosure` (render honest tooltips explaining `promo`/`holiday`/`price`/`region` usage!)

## 2. Dataset Upload & Column Mapping Flow
1. Provide a downloadable link to `GET /api/v1/datasets/sample` and render schema guidance from `GET /api/v1/datasets/schema`.
2. Submit `multipart/form-data` to `POST /api/v1/datasets/upload`:
   - `file`: `.csv` or `.parquet`
   - `name`: user display name
   - `dataset_id`: optional (creates immutable next version `v2`, `v3`, ...)
   - `column_mapping_json`: optional JSON object. **Omitted optional keys auto-detect** canonical columns (`unit_price`/`price`, `promo_flag`/`promo`, `holiday_flag`/`holiday`, `category`, `region`). Send explicit `null` (e.g. `{"price": null}`) only when the user intentionally turns off a detected column.
3. After upload, show:
   - `validation_report.mapping_source`, `detected_optional_columns`, `explicitly_excluded_columns`, `unmapped_file_columns`
   - `observed_zero_sales_rows` **separately** from `missing_calendar_dates_in_span` (never label missing dates as zero sales or stockouts!)
   - `null_price_rows` / `invalid_or_nonpositive_price_rows` warnings
   - `data_limitations_disclosure` & `feature_usage_disclosure`

## 3. Training, Forecasts & Horizon Badges
- `POST /api/v1/datasets/{id}/train` defaults to `horizon_days=14`, `validation_days=14`.
- Display `ranking_note`: `best_model_by_rmse` optimizes validation RMSE and may differ from lowest simulated inventory cost or WMAPE.
- When querying `GET /api/v1/datasets/{id}/forecasts`:
  - Always inspect `fallback_used`, `fallback_reason`, `trained_horizon_days`, `directly_predicted_days`, `extrapolated_days`, `extension_method`, and `interval_calibration_applicable`.
  - **Render extrapolated tail days (`h >= directly_predicted_days`) with a dashed line and warning badge**, and never plot `p10`/`p90` bands where the API returns `null`!
  - Pass `strict_horizon=true` / `strict_model=true` in workflows requiring exact trained predictions (surfaces HTTP `422` cleanly).

## 4. Inventory Simulation & Optimization UX
- **Simulation (`POST /inventory/simulate`):** Default `eval_days=14` aligns with default `validation_days=14`. Show a banner whenever `fallback_used=true` displaying `fallback_reason` and list `supported_evaluation_windows` so users can pick an aligned model/window directly.
- **Optimization (`POST /inventory/optimize`):**
  - Keep unit labels explicit: `min_fill_rate_pct` is **`0–100%`**, whereas `params.target_fill_rate` and `params.target_service_level` are **`0.05–0.999` decimals**.
  - **Always gate order tables on `solution_available === true`!**
  - If `solution_available === false`:
    - Hide actionable "Place Order" / "Export Order CSV" buttons (API returns `409 optimization_infeasible` on actionable CSV).
    - Render `feasibility_status`, `diagnostics.infeasibility_class`, `violated_constraints`, `max_attainable_fill_rate_within_limits`, `min_required_budget_for_requested_fill`, `capacity_excess_units`, and `moq_case_pack_notes`.
    - Offer only the clearly labelled **Download Diagnostic CSV** button (`GET /api/v1/exports/{result_id}?fmt=csv&mode=diagnostic`).
  - If `solution_available === true && is_zero_order_plan === true`: explain why `$0` procurement is a legitimate feasible decision (e.g. no minimum fill constraint or adequate opening stock).

## 5. Background Jobs & Live Progress (SSE)
- Submit typed payloads to `POST /api/v1/jobs` with a stable client-generated `idempotency_key` (`202` created, `200` replay, `409` conflict if key reused with different payload).
- Stream events from `GET /api/v1/jobs/{job_id}/events` (use `fetch()` streaming with `X-API-Key` header when auth is enabled; pass `Last-Event-ID` on reconnect).
- Display `status` (`queued`, `waiting_resources`, `running`, `paused`, `completed`, `failed`, `cancelled`), `progress_pct`, `stage`, `elapsed_sec`, `eta_sec`, and `telemetry` (`available_ram_gb`, `peak_rss_mb`, `cpu_percent`, `disk_free_gb`).
- Provide **Pause**, **Resume** (resumes post-training checkpoints without retraining), **Cancel**, **Retry**, **Download Logs** (`/logs`), and **View Result** (`/result`).

## 6. Research vs. Custom Scope Separation
- Keep uploaded-dataset screens cleanly separated from the read-only **M5 Benchmark** tab (`/api/v1/benchmarks/m5/*`). Never show M5 numbers (`-41.80%` RC2-C34 Shapley, `WRMSSE 0.64816`) as predictions or savings for a customer's uploaded dataset.
- Every error displays `error.message` and `error.request_id` (plus `error.details[].hint` on `422 validation_error`).
