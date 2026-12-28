"""Schemas for custom dataset forecasting, backtesting, intervals, and calibration."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

SUPPORTED_MODELS = (
    "last_value_naive",
    "seasonal_naive_7",
    "moving_average_28",
    "croston_sba",
    "tsb_intermittent",
    "seasonal_tsb_7",
    "lgbm_tweedie",
)


class TrainRequest(BaseModel):
    version: int | None = Field(default=None, ge=1)
    models: list[
        Literal[
            "last_value_naive",
            "seasonal_naive_7",
            "moving_average_28",
            "croston_sba",
            "tsb_intermittent",
            "seasonal_tsb_7",
            "lgbm_tweedie",
        ]
    ] = Field(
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
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    num_boost_round: int = Field(default=80, ge=10, le=500)
    run_async: bool = False
    idempotency_key: str | None = Field(default=None, max_length=128)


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
    version: int | None = Field(default=None, ge=1)
    models: list[str] = Field(
        default_factory=lambda: ["seasonal_naive_7", "moving_average_28", "tsb_intermittent", "seasonal_tsb_7"]
    )
    horizon_days: int = Field(default=14, ge=1, le=28)
    n_folds: int = Field(default=2, ge=1, le=4)
