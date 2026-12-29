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
    "xgb_tweedie",
    "lgbm_tweedie",
)

ModelName = Literal[
    "last_value_naive",
    "seasonal_naive_7",
    "moving_average_28",
    "croston_sba",
    "tsb_intermittent",
    "seasonal_tsb_7",
    "xgb_tweedie",
    "lgbm_tweedie",
]


class TrainRequest(BaseModel):
    """Configuration for chronological model training and evaluation on custom uploaded datasets."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "models": ["seasonal_naive_7", "moving_average_28", "seasonal_tsb_7", "xgb_tweedie"],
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
            "xgb_tweedie",
        ],
        min_length=1,
        description="Unique list of models to train/evaluate.",
    )
    horizon_days: int = Field(default=14, ge=1, le=28, description="Future forecast horizon in days (1-28).")
    validation_days: int = Field(default=14, ge=7, le=56, description="Chronological holdout validation window in days (7-56).")
    seed: int = Field(default=42, ge=0, le=2_147_483_647, description="Deterministic RNG seed.")
    num_boost_round: int = Field(default=80, ge=10, le=500, description="GBDT boosting rounds (10-500).")
    run_async: bool = Field(default=False, description="Enqueue as background job when true.")
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("models")
    @classmethod
    def _unique_models(cls, v: list[ModelName]) -> list[ModelName]:
        if len(set(v)) != len(v):
            raise ValueError("Duplicate model names in 'models' are not allowed.")
        return v


class ArtifactIdentity(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    dataset_id: str
    dataset_version: int
    model_name: ModelName
    model_artifact_id: str | None
    experiment_id: str | None
    artifact_sha256: str | None
    manifest_sha256: str | None
    forecast_origin_date: str
    trained_horizon_days: int | None
    validation_days: int | None


class PublishedIdentity(ArtifactIdentity):
    model_artifact_id: str
    experiment_id: str
    artifact_sha256: str
    manifest_sha256: str
    trained_horizon_days: int
    validation_days: int


class ModelArtifactResponse(ArtifactIdentity):
    id: str
    validation_start_date: str | None = None
    validation_end_date: str | None = None
    training_rows_by_step: list[int] | None = None
    is_latest: bool
    integrity_status: Literal["verified", "unverified_legacy"] = "verified"
    integrity_error: str | None = None
    artifact_format: str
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
        description="Unique list of supported models. Note: xgb_tweedie and optional lgbm_tweedie use /train for multi-step evaluation.",
    )
    horizon_days: int = Field(default=14, ge=1, le=28, description="Forecast horizon per fold in days (1-28).")
    n_folds: int = Field(default=2, ge=1, le=4, description="Number of rolling chronological folds (1-4).")

    @field_validator("models")
    @classmethod
    def _unique_models(cls, v: list[ModelName]) -> list[ModelName]:
        if len(set(v)) != len(v):
            raise ValueError("Duplicate model names in 'models' are not allowed.")
        return v


class ForecastSeries(BaseModel):
    store_id: str
    item_id: str
    category: str
    point_forecast: list[float]
    p10: list[float | None] | None = None
    p90: list[float | None] | None = None


class ForecastResponse(ArtifactIdentity):
    dataset_scope: Literal["custom_upload"]
    model_requested: str | None
    model_used: ModelName
    horizon_days: int
    requested_horizon_days: int
    directly_predicted_days: int
    extrapolated_days: int
    returned_days: int
    truncated_days: int
    extension_method: str
    fallback_used: bool
    fallback_reason: str | None
    forecast_provenance: str
    dates: list[str]
    point_source: list[Literal["direct", "extension", "fallback"]]
    intervals_source: str
    calibrated_interval_days: int
    direct_horizon_intervals_available: bool
    interval_calibration_applicable: bool
    series: list[ForecastSeries]


class TailExtension(BaseModel):
    dates: list[str]
    values: list[float]
    method: str
    calibrated: Literal[False]


class FuturePrediction(PublishedIdentity):
    origin_date: str
    dates: list[str]
    values: list[float]
    requested_horizon_days: int
    directly_predicted_days: int
    returned_days: int
    truncated_days: int
    extrapolated_days: int
    extension: TailExtension | None = None


class ValidationPrediction(PublishedIdentity):
    origin_date: str
    eval_start_date: str
    eval_end_date: str
    values: list[float | None]


class SkuSeriesResponse(BaseModel):
    dataset_id: str
    dataset_version: int
    sku_meta: dict[str, Any]
    dates: list[str]
    actual: list[float | None]
    missing_dates_represented_as_null: bool
    available_models: list[ModelName]
    val_predictions: dict[str, ValidationPrediction]
    future_predictions: dict[str, FuturePrediction]
    catalog_sample: list[dict[str, str]]


class CalibrationEntry(PublishedIdentity):
    validation_start_date: str
    validation_end_date: str
    evaluated_sample_count: int
    calibration_method: str
    calibration: dict[str, Any] | None
    rmse: float | None
    wmape: float | None


class CalibrationResponse(BaseModel):
    dataset_scope: Literal["custom_upload"]
    dataset_id: str
    dataset_version: int
    models: list[CalibrationEntry]


class FeatureContribution(BaseModel):
    feature: str
    label: str
    value: float | None
    contribution_margin: float


class SkuContributions(BaseModel):
    store_id: str
    item_id: str
    horizon_step: int
    target_date: str
    feature_schema_version: str
    base_raw_margin: float
    predicted_raw_margin: float
    predicted_units: float
    saved_forecast_units: float
    link_function: Literal["exp"]
    note: str
    contributions: list[FeatureContribution]


class ExplanationResponse(PublishedIdentity):
    dataset_scope: Literal["custom_upload"]
    available: Literal[True]
    method: str
    causal_warning: str
    feature_schema_version: str
    feature_importance: list[dict[str, Any]]
    sku_contributions: SkuContributions


class ExplanationUnavailable(BaseModel):
    dataset_scope: Literal["custom_upload"]
    dataset_id: str
    dataset_version: int
    model_artifact_id: None
    available: Literal[False]
    reason: str
