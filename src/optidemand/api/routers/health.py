"""Health and readiness probe endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from optidemand.api.db.session import check_db_ready
from optidemand.api.schemas.common import HealthResponse, ReadinessResponse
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
