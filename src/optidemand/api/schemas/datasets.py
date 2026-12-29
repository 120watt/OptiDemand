"""Schemas for custom dataset ingestion, validation, EDA, and feature generation."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ColumnMapping(BaseModel):
    """Maps customer CSV/Parquet column names into OptiDemand canonical fields.

    Omitted optional fields are auto-detected from canonical schema defaults/aliases
    (e.g. `unit_price`, `promo_flag`, `holiday_flag`, `category`, `region`).
    Pass explicit `null` in `column_mapping_json` to intentionally exclude a column.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    date: str = Field(default="date", min_length=1, max_length=128, description="ISO date column name (YYYY-MM-DD).")
    store_id: str = Field(default="store_id", min_length=1, max_length=128, description="Store identifier column.")
    item_id: str = Field(default="item_id", min_length=1, max_length=128, description="Item/SKU identifier column.")
    quantity: str = Field(default="units_sold", min_length=1, max_length=128, description="Non-negative sales/demand quantity column.")
    price: str | None = Field(default=None, max_length=128, description="Optional unit retail selling price column (auto-detects `unit_price`, `price`).")
    promo: str | None = Field(default=None, max_length=128, description="Optional 0/1 promo flag column (auto-detects `promo_flag`, `promo`).")
    holiday: str | None = Field(default=None, max_length=128, description="Optional 0/1 holiday flag column (auto-detects `holiday_flag`, `holiday`).")
    category: str | None = Field(default=None, max_length=128, description="Optional category label column (auto-detects `category`).")
    region: str | None = Field(default=None, max_length=128, description="Optional store region label column (auto-detects `region`).")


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
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    version: int | None = Field(default=None, ge=1, description="Dataset version (defaults to latest).")
    include_price_features: bool = Field(default=True, description="Include causal historical price forward-fill and relative price ratio.")
    include_calendar_features: bool = Field(default=True, description="Include day-of-week, weekend, month, and preserved promo/holiday flags.")
    include_intermittency_features: bool = Field(default=True, description="Include unbiased zero-sales share and calendar days since non-zero sale.")
    run_async: bool = Field(default=False, description="When true, enqueue a background job instead of running synchronously.")
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128, description="Optional idempotency key when run_async=true.")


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


class LocalSourceItem(BaseModel):
    id: str
    name: str
    filename: str
    path: str
    origin: str  # "discovered" | "registered"
    file_format: str | None = None
    exists: bool
    size_bytes: int | None = None
    estimated_rows: int | None = None
    modified_at: str | None = None
    status: str  # "ready" | "missing" | "too_large" | "invalid_format" | "unreadable"
    error_message: str | None = None
    suggested_mapping: dict[str, str] | None = None
    description: str | None = None
    importable: bool = False


class LocalSourceListResponse(BaseModel):
    local_dir: str
    items: list[LocalSourceItem]
    total: int
    ready_count: int
    issue_count: int
    container_mode: bool = False
    arbitrary_paths_allowed: bool = True
    import_dir_hint: str | None = None


class LocalSourceRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    path: str = Field(..., min_length=1, max_length=1024, description="Absolute path to a local .csv or .parquet file.")
    name: str | None = Field(default=None, max_length=160, description="Optional display name.")
    column_mapping: ColumnMapping | None = Field(default=None, description="Optional default column mapping for import.")


class LocalSourceImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str | None = Field(default=None, max_length=160, description="Optional dataset display name.")
    description: str | None = Field(default=None, max_length=1000)
    column_mapping: ColumnMapping | None = Field(default=None, description="Optional override column mapping.")
    dataset_id: str | None = Field(default=None, description="Optional existing dataset_id to add a new version.")
