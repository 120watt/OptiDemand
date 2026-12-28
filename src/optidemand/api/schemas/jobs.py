"""Schemas for persistent background jobs, typed payloads, events, SSE, and control actions."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from optidemand.api.schemas.datasets import FeatureBuildRequest
from optidemand.api.schemas.forecasting import ModelName, TrainRequest
from optidemand.api.schemas.inventory import (
    CustomInventoryParams,
    CustomMonteCarloRequest,
    CustomOptimizeRequest,
    CustomSimulateRequest,
)

JOB_TYPES = (
    "feature_build",
    "train_models",
    "inventory_simulate",
    "monte_carlo",
    "optimize_budget",
    "full_workflow",
)

JobType = Literal[
    "feature_build",
    "train_models",
    "inventory_simulate",
    "monte_carlo",
    "optimize_budget",
    "full_workflow",
]


class FullWorkflowRequest(BaseModel):
    """Shared typed configuration for end-to-end background `full_workflow` jobs.

    Ensures exact parity with direct synchronous feature, train, simulate, optional MC, and optimize calls.
    """

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "models": ["seasonal_naive_7", "moving_average_28", "seasonal_tsb_7", "lgbm_tweedie"],
                "horizon_days": 14,
                "validation_days": 14,
                "eval_days": 14,
                "seed": 42,
                "num_boost_round": 60,
                "budget": 250.0,
                "min_fill_rate_pct": None,
                "total_capacity": None,
                "max_skus": 200,
                "initial_days_of_supply_sim": 14.0,
                "initial_days_of_supply_opt": 7.0,
                "strict_model": False,
                "strict_horizon": False,
                "include_monte_carlo": False,
            }
        },
    )

    include_price_features: bool = True
    include_calendar_features: bool = True
    include_intermittency_features: bool = True
    models: list[ModelName] = Field(
        default_factory=lambda: [
            "seasonal_naive_7",
            "moving_average_28",
            "seasonal_tsb_7",
            "lgbm_tweedie",
        ],
        min_length=1,
    )
    horizon_days: int = Field(default=14, ge=1, le=28)
    validation_days: int = Field(default=14, ge=7, le=56)
    eval_days: int | None = Field(
        default=None, ge=7, le=112,
        description="Simulation eval window in days; defaults to validation_days so trained models align cleanly.",
    )
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    num_boost_round: int = Field(default=60, ge=10, le=500)
    model_name: ModelName | None = Field(
        default=None,
        description="Optional explicit model for simulate/optimize; defaults to best_model_by_rmse from training.",
    )
    budget: float = Field(default=500.0, ge=0.0, description="Optimization procurement budget in dollars ($).")
    min_fill_rate_pct: float | None = Field(default=None, ge=0.0, le=100.0, description="Min portfolio fill rate (%) 0-100.")
    total_capacity: float | None = Field(default=None, ge=0.0, description="Total physical warehouse capacity in units.")
    max_skus: int = Field(default=200, ge=1, le=1000)
    initial_days_of_supply_sim: float = Field(default=14.0, ge=0.0, le=90.0)
    initial_days_of_supply_opt: float = Field(default=7.0, ge=0.0, le=90.0)
    time_limit_sec: float = Field(default=10.0, gt=0.1, le=60.0)
    mip_rel_gap: float = Field(default=0.005, ge=0.0, le=0.2)
    strict_model: bool = False
    strict_horizon: bool = False
    include_monte_carlo: bool = False
    mc_n_paths: int = Field(default=200, ge=20, le=1000)
    mc_current_inventory: float = Field(default=10.0, ge=0.0)
    params: CustomInventoryParams = Field(default_factory=CustomInventoryParams)

    @field_validator("models")
    @classmethod
    def _unique_models(cls, v: list[ModelName]) -> list[ModelName]:
        if len(set(v)) != len(v):
            raise ValueError("Duplicate model names in 'models' are not allowed.")
        return v

    def effective_eval_days(self) -> int:
        return int(self.eval_days if self.eval_days is not None else min(self.horizon_days, self.validation_days))

    @model_validator(mode="after")
    def _check_effective_eval_days(self) -> FullWorkflowRequest:
        eff = self.effective_eval_days()
        if eff < 7:
            raise ValueError(
                f"Effective simulation evaluation window ({eff}d) is below the 7-day minimum. "
                "Set horizon_days >= 7 or specify eval_days >= 7 explicitly."
            )
        return self


_PAYLOAD_MODELS: dict[str, type[BaseModel]] = {
    "feature_build": FeatureBuildRequest,
    "train_models": TrainRequest,
    "inventory_simulate": CustomSimulateRequest,
    "monte_carlo": CustomMonteCarloRequest,
    "optimize_budget": CustomOptimizeRequest,
    "full_workflow": FullWorkflowRequest,
}


def validate_typed_job_payload(
    job_type: str,
    raw_payload: dict[str, Any],
    *,
    allow_test_debug_keys: bool = False,
) -> dict[str, Any]:
    """Validate nested job payload strictly against its typed Pydantic schema (preserving test-only sleep hook)."""
    model_cls = _PAYLOAD_MODELS.get(job_type)
    if model_cls is None:
        raise ValueError(f"Unsupported job_type: {job_type}")
    clean = dict(raw_payload)
    debug_extra: dict[str, Any] = {}
    if allow_test_debug_keys:
        for k in list(clean.keys()):
            if str(k) == "_debug_step_sleep_sec":
                debug_extra[k] = clean.pop(k)
    parsed = model_cls.model_validate(clean)
    # Return full validated effective dict (excluding sync/async routing flags when present)
    drop_keys = {"run_async", "idempotency_key"}
    out = {k: v for k, v in parsed.model_dump(mode="json").items() if k not in drop_keys}
    out.update(debug_extra)
    return out


def format_pydantic_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    from optidemand.api.errors import _FIELD_HINTS

    out: list[dict[str, Any]] = []
    for err in exc.errors():
        loc = [str(x) for x in err.get("loc", ())]
        etype = str(err.get("type", ""))
        item: dict[str, Any] = {"loc": ["payload", *loc], "msg": str(err.get("msg", "")), "type": etype}
        if etype == "extra_forbidden" and loc and loc[-1] in _FIELD_HINTS:
            item["hint"] = _FIELD_HINTS[loc[-1]]
        out.append(item)
    return out


class JobSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    job_type: JobType
    dataset_id: str | None = Field(default=None, max_length=64)
    dataset_version: int | None = Field(default=None, ge=1)
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Strictly validated against the typed schema matching job_type (unknown keys return HTTP 422).",
    )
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
