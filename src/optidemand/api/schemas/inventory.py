"""Schemas for custom dataset inventory recommendations, simulation, MC, and MILP optimization."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from optidemand.inventory.policies import compute_protection_days


class CustomInventoryParams(BaseModel):
    mode: Literal["lost_sales", "backorder"] = "lost_sales"
    lead_time_days: int = Field(default=7, ge=0, le=21)
    review_period_days: int = Field(default=7, ge=1, le=14)
    target_service_level: float = Field(default=0.90, gt=0.05, lt=0.999)
    target_fill_rate: float | None = Field(default=0.95, gt=0.05, lt=0.999)
    assumed_gross_margin: float = Field(default=0.30, ge=0.05, lt=0.90)
    annual_holding_rate: float = Field(default=0.25, ge=0.0, le=2.0)
    fixed_ordering_cost: float = Field(default=2.0, ge=0.0)
    lost_margin_multiplier: float = Field(default=1.0, ge=0.0, le=10.0)
    default_retail_price: float = Field(default=10.0, gt=0.0, le=100_000.0)
    min_order_qty: int = Field(default=0, ge=0)
    case_pack_size: int = Field(default=1, ge=1)
    max_storage_capacity: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _check_p(self) -> CustomInventoryParams:
        p = compute_protection_days(self.lead_time_days, self.review_period_days)
        if p > 28:
            raise ValueError(f"Protection period P = R + max(L-1, 0) = {p} exceeds 28-day horizon.")
        return self


class SkuRecommendRequest(BaseModel):
    version: int | None = Field(default=None, ge=1)
    store_id: str | None = None
    item_id: str | None = None
    model_name: str | None = None
    current_inventory: float = Field(default=10.0, ge=0.0)
    outstanding_orders: float = Field(default=0.0, ge=0.0)
    params: CustomInventoryParams = Field(default_factory=CustomInventoryParams)


class CustomSimulateRequest(BaseModel):
    version: int | None = Field(default=None, ge=1)
    model_name: str | None = None
    eval_days: int = Field(default=28, ge=7, le=112)
    initial_days_of_supply: float = Field(default=14.0, ge=0.0, le=90.0)
    params: CustomInventoryParams = Field(default_factory=CustomInventoryParams)


class CustomMonteCarloRequest(BaseModel):
    version: int | None = Field(default=None, ge=1)
    store_id: str | None = None
    item_id: str | None = None
    model_name: str | None = None
    current_inventory: float = Field(default=10.0, ge=0.0)
    demand_multiplier: float = Field(default=1.0, gt=0.1, le=3.0)
    lead_time_delta_days: int = Field(default=0, ge=-5, le=10)
    variable_delay: bool = False
    holding_cost_multiplier: float = Field(default=1.0, ge=0.1, le=5.0)
    shortage_penalty_multiplier: float = Field(default=1.0, ge=0.1, le=5.0)
    n_paths: int = Field(default=200, ge=20, le=1000)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    params: CustomInventoryParams = Field(default_factory=CustomInventoryParams)


class CustomOptimizeRequest(BaseModel):
    version: int | None = Field(default=None, ge=1)
    model_name: str | None = None
    budget: float = Field(default=500.0, ge=0.0)
    min_fill_rate_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    total_capacity: float | None = Field(default=None, ge=0.0)
    max_skus: int = Field(default=200, ge=1, le=1000)
    initial_days_of_supply: float = Field(default=7.0, ge=0.0, le=90.0)
    params: CustomInventoryParams = Field(default_factory=CustomInventoryParams)
