"""Schemas for custom dataset forecasting, backtesting, intervals, and calibration."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SUPPORTED_MODELS = (
    "last_value_naive",
    "seasonal_naive_7",
    "moving_average_28",
    "croston_sba",
    "tsb_intermittent",
    "seasonal_tsb_7",
    "lgbm_tweedie",
)

ModelName = Literal[
    "last_value_naive",
    "seasonal_naive_7",
    "moving_average_28",
    "croston_sba",
    "tsb_intermittent",
    "seasonal_tsb_7",
    "lgbm_tweedie",
]


class TrainRequest(BaseModel):
    """Configuration for chronological model training and evaluation on custom uploaded datasets."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "models": ["seasonal_naive_7", "moving_average_28", "seasonal_tsb_7", "lgbm_tweedie"],
                "horizon_days": 14,
                "validation_days": 14,
                "seed": 42,
                "num_boost_round": 80,
                "run_async": False,
            }
        },
    )

    version: int | None = Field(default=None, ge=1, description="Dataset version (defaults to latest).")
    models: list[ModelName] = Field(
        default_factory=lambda: [
            "seasonal_naive_7",
            "moving_average_28",
            "seasonal_tsb_7",
            "lgbm_tweedie",
        ],
        min_length=1,
        description="Unique list of models to train/evaluate.",
    )
    horizon_days: int = Field(default=14, ge=1, le=28, description="Future forecast horizon in days (1-28).")
    validation_days: int = Field(default=14, ge=7, le=56, description="Chronological holdout validation window in days (7-56).")
    seed: int = Field(default=42, ge=0, le=2_147_483_647, description="Deterministic RNG seed.")
    num_boost_round: int = Field(default=80, ge=10, le=500, description="LightGBM boosting rounds (10-500).")
    run_async: bool = Field(default=False, description="Enqueue as background job when true.")
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("models")
    @classmethod
    def _unique_models(cls, v: list[ModelName]) -> list[ModelName]:
        if len(set(v)) != len(v):
            raise ValueError("Duplicate model names in 'models' are not allowed.")
        return v


class ModelArtifactResponse(BaseModel):
    id: str
    experiment_id: str
    dataset_id: str
    dataset_version: int
    model_name: str
    artifact_format: str
    artifact_sha256: str
    metrics: dict[str, Any]
    feature_cols: list[str]
    train_rows: int
    created_at: datetime


class BacktestRequest(BaseModel):
    """Chronological rolling-origin backtest request for baseline models."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    version: int | None = Field(default=None, ge=1, description="Dataset version (defaults to latest).")
    models: list[ModelName] = Field(
        default_factory=lambda: ["seasonal_naive_7", "moving_average_28", "tsb_intermittent", "seasonal_tsb_7"],
        min_length=1,
        description="Unique list of supported models. Note: lgbm_tweedie uses /train for multi-step evaluation.",
    )
    horizon_days: int = Field(default=14, ge=1, le=28, description="Forecast horizon per fold in days (1-28).")
    n_folds: int = Field(default=2, ge=1, le=4, description="Number of rolling chronological folds (1-4).")

    @field_validator("models")
    @classmethod
    def _unique_models(cls, v: list[ModelName]) -> list[ModelName]:
        if len(set(v)) != len(v):
            raise ValueError("Duplicate model names in 'models' are not allowed.")
        return v
