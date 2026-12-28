"""Schemas for custom dataset ingestion, validation, EDA, and feature generation."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ColumnMapping(BaseModel):
    """Maps customer CSV/Parquet column names into OptiDemand canonical fields."""

    date: str = Field(default="date", min_length=1, max_length=128)
    store_id: str = Field(default="store_id", min_length=1, max_length=128)
    item_id: str = Field(default="item_id", min_length=1, max_length=128)
    quantity: str = Field(default="units_sold", min_length=1, max_length=128)
    price: str | None = Field(default=None, max_length=128)
    promo: str | None = Field(default=None, max_length=128)
    holiday: str | None = Field(default=None, max_length=128)
    category: str | None = Field(default=None, max_length=128)


class DatasetVersionResponse(BaseModel):
    id: str
    dataset_id: str
    version: int
    fingerprint_sha256: str
    original_filename: str
    file_format: str
    row_count: int
    unique_series_count: int
    date_min: str | None
    date_max: str | None
    column_mapping: dict[str, Any]
    validation_report: dict[str, Any]
    parquet_sha256: str
    created_at: datetime


class DatasetResponse(BaseModel):
    id: str
    owner_id: str
    name: str
    description: str | None
    current_version: int
    created_at: datetime
    updated_at: datetime
    latest_version: DatasetVersionResponse | None = None
    data_scope: str = "custom_upload"


class DatasetListResponse(BaseModel):
    items: list[DatasetResponse]
    total: int


class FeatureBuildRequest(BaseModel):
    version: int | None = Field(default=None, ge=1)
    include_price_features: bool = True
    include_calendar_features: bool = True
    include_intermittency_features: bool = True
    run_async: bool = False
    idempotency_key: str | None = Field(default=None, max_length=128)


class FeatureBuildResponse(BaseModel):
    dataset_id: str
    dataset_version: int
    feature_table_rows: int
    feature_columns: list[str]
    eligible_lag28_rows: int
    eligible_lag56_rows: int
    short_history_series_count: int
    cold_start_series_count: int
    artifact_sha256: str
    result_id: str
    leakage_note: str
