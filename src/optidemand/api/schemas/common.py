"""Shared API schema envelopes and runtime capabilities contract."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str
    details: Any = None


class ErrorResponse(BaseModel):
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: str = "ok"
    app: str
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    status: str
    database_ok: bool
    storage_ok: bool
    dispatcher_running: bool
    available_ram_gb: float
    disk_free_gb: float
    database_dialect: str
    checks: dict[str, Any] = Field(default_factory=dict)


class CapabilitiesResponse(BaseModel):
    """Machine-readable limits, supported models, history rules & worker state for frontend clients."""

    app_name: str
    app_version: str
    api_prefix: str = "/api/v1"
    environment: str
    supported_upload_formats: list[str]
    supported_models: list[str]
    supported_job_types: list[str]
    upload_limits: dict[str, Any]
    panel_limits: dict[str, Any]
    history_requirements: dict[str, Any]
    defaults: dict[str, Any]
    auth_mode: dict[str, Any]
    workers: dict[str, Any]
    feature_usage_disclosure: dict[str, Any]
    notes: list[str]
