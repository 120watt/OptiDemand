# OptiDemand Production API Architecture (Phase 7)

## Overview

Phase 7 introduces a modular, production-oriented FastAPI backend under `src/optidemand/api/` that exposes **OptiDemand** as a reusable forecasting and inventory optimization platform for customer-uploaded datasets while keeping official M5 research benchmarks strictly separated and read-only.

```text
Client / Swagger (/docs)
        │  X-Request-ID, optional X-API-Key, X-Owner-Id
        ▼
FastAPI App Factory (src/optidemand/api/app.py, /api/v1)
  ├── Middleware: Request ID + Structured JSON Log + Configurable CORS + Body Limit
  ├── Exception Handlers: Unified ErrorResponse envelope
  ├── Routers: health | datasets | forecasting | inventory | jobs | benchmarks/m5 (read-only)
  ├── Services: storage | ingestion | analytics | forecasting | inventory | jobs
  ├── Repositories: datasets | experiments | jobs
  └── SQLAlchemy 2.0 + Alembic (SQLite WAL local default / PostgreSQL via env URL)
        │
        ▼  Bounded Dispatcher Thread + Resource Admission (utils/resources.py)
Isolated Subprocess Worker (python -m optidemand.api.services.worker)
  ├── Reuses: forecasting/baselines.py, forecasting/hurdle.py, evaluation/metrics.py,
  │           inventory/{config,simulator,policies,monte_carlo,optimizer}.py
  ├── Stores artifacts under isolated <storage_dir>/<owner_id>/datasets/<id>/v<n>/
  └── Persists progress, telemetry (RAM/CPU/disk/ETA), checkpoints & logs to DB + JSONL
```

## Core Design Decisions

1. **Zero duplicated research logic & no microservices:** Services call existing pure Python/NumPy/Polars/LightGBM/SciPy engines directly. One FastAPI process + isolated subprocess workers per heavy ML job keeps deployment simple on a Windows laptop and maps cleanly to containers.
2. **Strict M5 vs custom dataset isolation:**
   - Official M5 benchmarks are exposed read-only under `/api/v1/benchmarks/m5/*` with `dataset_scope="m5_official_benchmark"`.
   - Customer datasets live under `<api_storage_dir>/<owner_id>/datasets/<dataset_id>/v<version>/`, indexed by `(owner_id, dataset_id)` with path traversal checks (`Path.resolve().relative_to(...)`). Custom endpoints never read M5 artifacts or report M5 metrics as custom predictions.
3. **Database portability:** SQLAlchemy 2.0 declarative models + Alembic `0001_initial_schema.py` using portable types (`String`, `Integer`, `Float`, `Boolean`, `Text`, `DateTime(timezone=True)`, `JSON`). Local development defaults to SQLite with WAL mode and `PRAGMA foreign_keys=ON`; setting `OPTIDEMAND_DATABASE_URL=postgresql+psycopg://...` switches directly to PostgreSQL.
4. **Honest data ingestion & missing-date semantics:**
   - Supports CSV and Parquet via streaming byte-capped uploads (`max_upload_bytes`, default `50 MB`).
   - Distinguishes genuinely observed zero sales from missing calendar dates inside each `(store_id, item_id)` observed span; records anomalies (nulls, duplicates, invalid dates, negative quantities) in a persisted validation report instead of silently dropping them.
   - Never assumes unavailable inventory positions, lead times, wholesale costs, or stockout labels.
5. **No arbitrary user pickle loading:** LightGBM boosters persist in native text format (`*.lgb.txt`); arrays persist as `.npy`/`.npz` loaded with `allow_pickle=False`; tabular data uses Parquet; metadata/configs use JSON with SHA-256 verification on read.
6. **Persistent background jobs & crash recovery:**
   - States: `queued`, `waiting_resources`, `running`, `paused`, `completed`, `failed`, `cancelled`.
   - Idempotent submission via unique `(owner_id, idempotency_key)`.
   - Controlled concurrency (`max_concurrent_jobs=1` default) gated by `utils/resources.py` `check_worker_admission` (historical peak RSS × safety factor + configurable OS RAM headroom + minimum free disk).
   - Cooperative cancel & pause/resume via persisted DB state + sibling control flag file; checkpoint JSON allows clean resumption; startup recovery marks any orphaned `running` jobs from a crashed server as `paused` (if resumable checkpoint exists) or `failed` with clear explanation.
   - Live streaming via native FastAPI `StreamingResponse` SSE (`/api/v1/jobs/{job_id}/events`) plus polling (`GET /api/v1/jobs/{job_id}`), downloadable JSONL logs, and result artifact references.
7. **Security baseline:**
   - Secrets (`OPTIDEMAND_API_KEY`, DB credentials) loaded strictly from environment variables.
   - Optional API key auth (`hmac.compare_digest`) enforced whenever `OPTIDEMAND_API_KEY` is configured.
   - Configurable CORS allowlist (never `*` with credentials).
   - Strict ID regex validation (`^[a-zA-Z0-9_-]{1,64}$`), MIME/extension/magic-byte upload verification, CSV formula-injection neutralization on string export cells, and safe `Content-Disposition` headers.
   - Existing Checkpoint 3C research lab (`lab_server.py` on port `8768`) remains completely preserved; production API defaults to port `8000`.

## Database Schema Summary (`0001_initial_schema`)

- `datasets`: `id`, `owner_id`, `name`, `description`, `current_version`, `created_at`, `updated_at`
- `dataset_versions`: `id`, `dataset_id`, `owner_id`, `version` (`>=1`), `fingerprint_sha256`, `original_filename`, `file_format`, `row_count` (`>=0`), `unique_series_count`, `date_min`, `date_max`, `column_mapping_json`, `validation_report_json`, `parquet_relpath`, `parquet_sha256`, `created_at`; composite FK `(owner_id, dataset_id)`, `UNIQUE(dataset_id, version)`.
- `experiments`: `id`, `owner_id`, `dataset_id`, `dataset_version`, `kind`, `config_json`, `config_hash`, `git_commit`, `status`, `created_at`; composite FKs to `datasets(owner_id, id)` and `dataset_versions(dataset_id, version)`.
- `model_artifacts`: `id`, `owner_id`, `experiment_id`, `dataset_id`, `dataset_version`, `model_name`, `artifact_format` (`lgb_txt` / `json_params`), `artifact_relpath`, `artifact_sha256`, `metrics_json`, `feature_cols_json`, `train_rows` (`>=0`), `created_at`.
- `jobs`: `id`, `owner_id`, `dataset_id`, `dataset_version`, `experiment_id`, `job_type`, `idempotency_key`, `request_hash`, `status` (CHECK enum), `stage`, `progress_pct` (`0..100`), `elapsed_sec`, `eta_sec`, `payload_json`, `checkpoint_relpath`, `checkpoint_sha256`, `checkpoint_schema_version`, `log_relpath`, `telemetry_json`, `attempt_count`, `max_attempts`, `error_message`, `cancel_requested`, `pause_requested`, `worker_pid`, `worker_token`, `heartbeat_at`, `lease_expires_at`, `created_at`, `started_at`, `finished_at`, `updated_at`; `UNIQUE(owner_id, idempotency_key)`.
- `job_events`: `id`, `job_id` (FK), `seq`, `status`, `stage`, `progress_pct`, `message`, `telemetry_json`, `created_at`; `UNIQUE(job_id, seq)`.
- `results`: `id`, `owner_id`, `dataset_id`, `dataset_version`, `experiment_id`, `job_id` (authoritative unique nullable FK — avoids circular `jobs.result_id`), `result_type`, `summary_json`, `artifact_relpath`, `artifact_sha256`, `created_at`.

## Key API Routes (`/api/v1`)

- `GET /health`, `GET /ready`
- `GET /datasets/sample`, `GET /datasets/schema`, `POST /datasets/upload`, `GET /datasets`, `GET /datasets/{dataset_id}`, `DELETE /datasets/{dataset_id}`, `GET /datasets/{dataset_id}/versions`, `GET /datasets/{dataset_id}/eda`, `POST /datasets/{dataset_id}/features`
- `POST /datasets/{dataset_id}/train`, `POST /datasets/{dataset_id}/backtest`, `GET /datasets/{dataset_id}/forecasts`, `GET /datasets/{dataset_id}/calibration`, `GET /datasets/{dataset_id}/models`
- `POST /datasets/{dataset_id}/inventory/recommend`, `POST /datasets/{dataset_id}/inventory/simulate`, `POST /datasets/{dataset_id}/inventory/monte-carlo`, `POST /datasets/{dataset_id}/inventory/optimize`, `GET /datasets/{dataset_id}/inventory/attribution`
- `GET /exports/{result_id}` (JSON or CSV with formula-injection neutralization)
- `POST /jobs`, `GET /jobs`, `GET /jobs/{job_id}`, `GET /jobs/{job_id}/events` (SSE), `GET /jobs/{job_id}/logs`, `POST /jobs/{job_id}/cancel`, `POST /jobs/{job_id}/pause`, `POST /jobs/{job_id}/resume`, `POST /jobs/{job_id}/retry`, `GET /jobs/{job_id}/result`
- `GET /benchmarks/m5/summary`, `GET /benchmarks/m5/attribution`, `GET /benchmarks/m5/calibration`, `GET /benchmarks/m5/full-scale` (strictly read-only M5 research scope)
