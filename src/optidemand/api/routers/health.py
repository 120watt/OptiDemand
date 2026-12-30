"""Health, readiness, and machine-readable frontend capabilities endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from optidemand.api.db.session import check_db_ready
from optidemand.api.schemas.common import (
    CapabilitiesResponse,
    HealthResponse,
    ReadinessResponse,
)
from optidemand.api.schemas.forecasting import SUPPORTED_MODELS
from optidemand.api.schemas.jobs import JOB_TYPES
from optidemand.api.services.forecasting import MAX_PANEL_CELLS
from optidemand.api.services.ingestion import (
    ALLOWED_EXTENSIONS,
    FORECAST_FEATURE_USAGE_DISCLOSURE,
)
from optidemand.utils.resources import take_system_snapshot

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    s = request.app.state.settings
    return HealthResponse(
        status="ok",
        app=s.app_name,
        version=s.app_version,
        environment=s.environment,
    )


@router.get("/ready", response_model=ReadinessResponse)
def ready(request: Request) -> ReadinessResponse:
    s = request.app.state.settings
    eng = request.app.state.engine
    disp = request.app.state.dispatcher
    db_ok = False
    try:
        db_ok = check_db_ready(eng)
    except Exception:
        db_ok = False
    storage_ok = s.storage_dir.exists() and s.storage_dir.is_dir()
    snap = take_system_snapshot(s.storage_dir)
    all_ok = db_ok and storage_ok
    return ReadinessResponse(
        status="ready" if all_ok else "degraded",
        database_ok=db_ok,
        storage_ok=storage_ok,
        dispatcher_running=disp.is_running,
        available_ram_gb=snap.available_ram_gb,
        disk_free_gb=snap.disk_free_gb,
        database_dialect=eng.dialect.name,
        checks=disp.status_snapshot(),
    )


@router.get("/capabilities", response_model=CapabilitiesResponse)
def capabilities(request: Request) -> CapabilitiesResponse:
    """Expose upload/panel/history limits, supported models/jobs & worker availability for clients."""
    s = request.app.state.settings
    disp = request.app.state.dispatcher
    snap = take_system_snapshot(s.storage_dir)
    return CapabilitiesResponse(
        app_name=s.app_name,
        app_version=s.app_version,
        environment=s.environment,
        supported_upload_formats=list(ALLOWED_EXTENSIONS),
        supported_models=list(SUPPORTED_MODELS),
        supported_job_types=list(JOB_TYPES),
        upload_limits={
            "max_upload_bytes": s.max_upload_bytes,
            "max_request_body_bytes": s.max_request_body_bytes,
            "max_csv_rows": s.max_csv_rows,
            "max_columns": s.max_columns,
            "max_parquet_uncompressed_bytes": 250 * 1024 * 1024 if s.max_csv_rows else 0,
        },
        panel_limits={
            "max_dense_panel_cells": MAX_PANEL_CELLS,
            "max_forecast_horizon_days": 28,
            "max_validation_days": 56,
            "max_optimize_skus": 1000,
            "max_mc_paths": 1000,
        },
        history_requirements={
            "min_days_baselines": 2,
            "min_days_lgbm_pre_validation": 28,
            "min_training_examples_lgbm": 20,
            "short_history_threshold_days": 56,
            "cold_start_threshold_days": 7,
        },
        defaults={
            "train_horizon_days": 14,
            "train_validation_days": 14,
            "simulate_eval_days": 14,
            "assumed_gross_margin": 0.30,
            "default_retail_price": 10.0,
            "min_fill_rate_pct_unit": "percent (0-100)",
            "target_fill_rate_unit": "decimal (0.05-0.999)",
            "target_service_level_unit": "decimal (0.05-0.999)",
        },
        auth_mode={
            "auth_required": s.auth_required,
            "allow_unauthenticated_local": s.allow_unauthenticated_local,
            "header_name": "X-API-Key",
        },
        workers={
            "dispatcher_running": disp.is_running,
            "max_concurrent_jobs": s.max_concurrent_jobs,
            "available_ram_gb": snap.available_ram_gb,
            "disk_free_gb": snap.disk_free_gb,
            "os_headroom_gb": s.job_os_headroom_gb,
            "default_worker_rss_gb": s.job_default_worker_rss_gb,
            "min_free_disk_gb": s.job_min_free_disk_gb,
        },
        feature_usage_disclosure=FORECAST_FEATURE_USAGE_DISCLOSURE,
        notes=[
            "Official M5 benchmark endpoints (/api/v1/benchmarks/m5/*) are strictly read-only and separate from custom uploads.",
            "Missing calendar dates are preserved as gaps and never coerced to zero sales or confirmed stockouts.",
            "No arbitrary user-supplied pickle artifacts are accepted or loaded.",
        ],
    )
