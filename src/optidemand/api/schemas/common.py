"""Shared API schema envelopes."""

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
