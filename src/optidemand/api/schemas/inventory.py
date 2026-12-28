"""Schemas for custom dataset inventory recommendations, simulation, MC, and MILP optimization."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from optidemand.api.schemas.forecasting import ModelName
from optidemand.inventory.policies import compute_protection_days


class CustomInventoryParams(BaseModel):
    """Shared economic, lead-time, and physical constraint parameters (units documented per field)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mode: Literal["lost_sales", "backorder"] = Field(default="lost_sales", description="Shortage accounting regime.")
    lead_time_days: int = Field(default=7, ge=0, le=21, description="Supplier lead time L in days (0-21).")
    review_period_days: int = Field(default=7, ge=1, le=14, description="Review interval R in days (1-14).")
    target_service_level: float = Field(
        default=0.90, gt=0.05, lt=0.999,
        description="Cycle service level target as a DECIMAL in (0.05, 0.999), e.g. 0.90 for 90%.",
    )
    target_fill_rate: float | None = Field(
        default=0.95, gt=0.05, lt=0.999,
        description="Fill-rate target as a DECIMAL in (0.05, 0.999), e.g. 0.95 for 95%.",
    )
    assumed_gross_margin: float = Field(
        default=0.30, ge=0.05, lt=0.90,
        description="Assumed retail-to-wholesale gross margin fraction (unit_cost = retail_price * (1 - margin)).",
    )
    annual_holding_rate: float = Field(default=0.25, ge=0.0, le=2.0, description="Annualized carrying cost fraction of unit cost.")
    fixed_ordering_cost: float = Field(default=2.0, ge=0.0, description="Fixed ordering fee per SKU-line PO ($).")
    lost_margin_multiplier: float = Field(default=1.0, ge=0.0, le=10.0, description="Multiplier on lost unit margin for shortage penalty.")
    default_retail_price: float = Field(default=10.0, gt=0.0, le=100_000.0, description="Fallback retail price ($) when price column is absent or invalid.")
    min_order_qty: int = Field(default=0, ge=0, description="Minimum order quantity (units) when ordering > 0.")
    case_pack_size: int = Field(default=1, ge=1, description="Order quantity rounding multiple (units).")
    max_storage_capacity: float | None = Field(default=None, ge=0.0, description="Per-SKU physical storage cap (units).")

    @model_validator(mode="after")
    def _check_p(self) -> CustomInventoryParams:
        p = compute_protection_days(self.lead_time_days, self.review_period_days)
        if p > 28:
            raise ValueError(f"Protection period P = R + max(L-1, 0) = {p} exceeds 28-day horizon.")
        return self


class SkuRecommendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    version: int | None = Field(default=None, ge=1, description="Dataset version (defaults to latest).")
    store_id: str | None = Field(default=None, min_length=1, max_length=128)
    item_id: str | None = Field(default=None, min_length=1, max_length=128)
    model_name: ModelName | None = Field(default=None, description="Requested model name; defaults to best available saved model or causal SN7.")
    strict_model: bool = Field(default=False, description="When true, return HTTP 422 instead of falling back if model_name is unavailable.")
    strict_horizon: bool = Field(default=False, description="When true, return HTTP 422 if protection horizon exceeds saved trained_horizon_days.")
    current_inventory: float = Field(default=10.0, ge=0.0, description="Current on-hand units (>= 0).")
    outstanding_orders: float = Field(default=0.0, ge=0.0, description="In-transit PO units (>= 0).")
    params: CustomInventoryParams = Field(default_factory=CustomInventoryParams)


class CustomSimulateRequest(BaseModel):
    """Historical rolling-origin inventory policy simulation request."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "model_name": "lgbm_tweedie",
                "eval_days": 14,
                "initial_days_of_supply": 14.0,
                "strict_model": False,
            }
        },
    )

    version: int | None = Field(default=None, ge=1, description="Dataset version (defaults to latest).")
    model_name: ModelName | None = Field(default=None, description="Requested model name; must match a trained validation window to avoid fallback.")
    eval_days: int = Field(
        default=14, ge=7, le=112,
        description="Evaluation window length in days (defaults to 14 to match default TrainRequest.validation_days).",
    )
    initial_days_of_supply: float = Field(default=14.0, ge=0.0, le=90.0, description="Opening stock expressed as days of pre-eval mean demand.")
    strict_model: bool = Field(default=False, description="When true, return HTTP 422 instead of falling back if aligned validation predictions are unavailable.")
    params: CustomInventoryParams = Field(default_factory=CustomInventoryParams)


class CustomMonteCarloRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    version: int | None = Field(default=None, ge=1, description="Dataset version (defaults to latest).")
    store_id: str | None = Field(default=None, min_length=1, max_length=128)
    item_id: str | None = Field(default=None, min_length=1, max_length=128)
    model_name: ModelName | None = Field(default=None)
    strict_model: bool = Field(default=False, description="Reject unavailable model instead of causal fallback.")
    strict_horizon: bool = Field(default=False, description="Reject horizon extension beyond trained_horizon_days.")
    current_inventory: float = Field(default=10.0, ge=0.0, description="Opening on-hand inventory units.")
    demand_multiplier: float = Field(default=1.0, gt=0.1, le=3.0)
    lead_time_delta_days: int = Field(default=0, ge=-5, le=10)
    variable_delay: bool = False
    holding_cost_multiplier: float = Field(default=1.0, ge=0.1, le=5.0)
    shortage_penalty_multiplier: float = Field(default=1.0, ge=0.1, le=5.0)
    n_paths: int = Field(default=200, ge=20, le=1000)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    params: CustomInventoryParams = Field(default_factory=CustomInventoryParams)


class CustomOptimizeRequest(BaseModel):
    """Portfolio budget-constrained replenishment optimization (HiGHS MILP over discrete candidate grid)."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "model_name": "lgbm_tweedie",
                "budget": 250.0,
                "min_fill_rate_pct": 90.0,
                "total_capacity": None,
                "max_skus": 12,
                "initial_days_of_supply": 7.0,
                "strict_model": False,
                "strict_horizon": False,
            }
        },
    )

    version: int | None = Field(default=None, ge=1, description="Dataset version (defaults to latest).")
    model_name: ModelName | None = Field(default=None)
    budget: float = Field(default=500.0, ge=0.0, description="Total procurement spend budget in dollars ($ >= 0).")
    min_fill_rate_pct: float | None = Field(
        default=None, ge=0.0, le=100.0,
        description="Optional minimum portfolio fill rate as PERCENTAGE 0-100 (e.g. 95.0 for 95%, NOT 0.95).",
    )
    total_capacity: float | None = Field(default=None, ge=0.0, description="Optional total physical warehouse capacity in units (existing + ordered).")
    max_skus: int = Field(default=200, ge=1, le=1000, description="Maximum number of SKUs included in optimization.")
    initial_days_of_supply: float = Field(default=7.0, ge=0.0, le=90.0, description="Opening stock expressed as days of mean demand.")
    time_limit_sec: float = Field(default=10.0, gt=0.1, le=60.0, description="HiGHS solver time limit in seconds.")
    mip_rel_gap: float = Field(default=0.005, ge=0.0, le=0.2, description="Target relative MIP optimality gap (0.0 = exact).")
    strict_model: bool = Field(default=False, description="Reject unavailable model instead of causal fallback.")
    strict_horizon: bool = Field(default=False, description="Reject horizon extension beyond trained_horizon_days.")
    params: CustomInventoryParams = Field(default_factory=CustomInventoryParams)
