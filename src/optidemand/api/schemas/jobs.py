"""Schemas for persistent background jobs, events, SSE, and control actions."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

JOB_TYPES = (
    "feature_build",
    "train_models",
    "inventory_simulate",
    "monte_carlo",
    "optimize_budget",
    "full_workflow",
)


class JobSubmitRequest(BaseModel):
    job_type: Literal[
        "feature_build",
        "train_models",
        "inventory_simulate",
        "monte_carlo",
        "optimize_budget",
        "full_workflow",
    ]
    dataset_id: str | None = Field(default=None, max_length=64)
    dataset_version: int | None = Field(default=None, ge=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    max_attempts: int = Field(default=2, ge=1, le=5)


class JobResponse(BaseModel):
    id: str
    owner_id: str
    dataset_id: str | None
    dataset_version: int | None
    experiment_id: str | None
    job_type: str
    idempotency_key: str | None
    request_hash: str
    status: str
    stage: str
    progress_pct: float
    elapsed_sec: float
    eta_sec: float | None
    attempt_count: int
    max_attempts: int
    error_message: str | None
    cancel_requested: bool
    pause_requested: bool
    telemetry: dict[str, Any] | None
    result_id: str | None = None
    has_checkpoint: bool = False
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    updated_at: datetime


class JobListResponse(BaseModel):
    items: list[JobResponse]
    total: int


class JobEventResponse(BaseModel):
    seq: int
    status: str
    stage: str
    progress_pct: float
    message: str
    telemetry: dict[str, Any] | None
    created_at: datetime


class JobActionResponse(BaseModel):
    job_id: str
    action: str
    status: str
    message: str
