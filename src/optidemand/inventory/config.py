"""Configuration and economic cost model for discrete-day inventory simulation.

IMPORTANT DATA LIMITATION:
M5 provides recorded unit sales and retail ``sell_price`` only. It does NOT provide
wholesale procurement costs, supplier lead times, holding rates, stockout penalties,
physical on-hand inventory, or uncensored lost demand. Every cost and operational
parameter below is an explicit, configurable simulation assumption.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

SimulationMode = Literal["lost_sales", "backorder"]
TerminalValuationMode = Literal["salvage_at_cost", "none"]
CapacityBasis = Literal["position", "on_hand_plus_order"]


def _assert_finite_nonneg(name: str, value: float | None) -> None:
    if value is None:
        return
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}")


@dataclass(frozen=True)
class InventoryPolicyParams:
    """Explicit operational and economic assumptions for a SKU or panel simulation."""

    mode: SimulationMode = "lost_sales"
    lead_time_days: int = 7
    review_period_days: int = 7
    review_offset: int = 0
    target_service_level: float = 0.90  # Cycle service level target in (0, 1)
    # Explicit retail-to-wholesale margin assumption (NEVER equate retail price silently to cost!)
    assumed_gross_margin: float = 0.30
    annual_holding_rate: float = 0.25
    # Optional explicit per-unit overrides (when not None, override margin/rate derivation)
    unit_cost_override: float | None = None
    holding_cost_per_unit_day_override: float | None = None
    lost_sale_penalty_override: float | None = None
    backorder_event_penalty_override: float | None = None
    backorder_holding_per_unit_day_override: float | None = None
    # Ordering costs
    fixed_ordering_cost: float = 2.00
    variable_ordering_cost: float = 0.00
    # Shortage penalty components (used when overrides are None)
    lost_margin_multiplier: float = 1.0
    extra_goodwill_penalty: float = 0.0
    backorder_event_multiplier: float = 0.25
    backorder_daily_multiplier: float = 0.05
    # Order constraints
    min_order_qty: int = 0
    case_pack_size: int = 1
    max_storage_capacity: float | None = None
    capacity_basis: CapacityBasis = "on_hand_plus_order"
    # Backorder same-day L=0 receipt clearing behavior (keeps immediate fill separate!)
    settle_same_day_backorder: bool = True
    # Terminal valuation and unresolved backorder continuation liability
    terminal_valuation: TerminalValuationMode = "salvage_at_cost"
    apply_terminal_backlog_liability: bool = True
    # Optional initial inventory coverage (days of origin daily demand) when explicit qty is omitted
    initial_days_of_supply: float = 14.0
    # Warm-up length excluded from reported business metrics
    warm_up_days: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("lost_sales", "backorder"):
            raise ValueError(f"Unsupported simulation mode: {self.mode}")
        if not isinstance(self.lead_time_days, (int, np.integer)) or isinstance(self.lead_time_days, bool) or self.lead_time_days < 0:
            raise ValueError(f"lead_time_days must be an integer >= 0, got {self.lead_time_days!r}")
        if not isinstance(self.review_period_days, (int, np.integer)) or isinstance(self.review_period_days, bool) or self.review_period_days < 1:
            raise ValueError(f"review_period_days must be an integer >= 1, got {self.review_period_days!r}")
        if not isinstance(self.review_offset, (int, np.integer)) or isinstance(self.review_offset, bool):
            raise ValueError(f"review_offset must be an integer, got {self.review_offset!r}")
        if not math.isfinite(self.target_service_level) or not (0.0 < self.target_service_level < 1.0):
            raise ValueError(f"target_service_level must be in (0, 1), got {self.target_service_level}")
        if not math.isfinite(self.assumed_gross_margin) or not (0.0 <= self.assumed_gross_margin < 1.0):
            raise ValueError(f"assumed_gross_margin must be in [0, 1), got {self.assumed_gross_margin}")
        _assert_finite_nonneg("annual_holding_rate", self.annual_holding_rate)
        _assert_finite_nonneg("unit_cost_override", self.unit_cost_override)
        _assert_finite_nonneg("holding_cost_per_unit_day_override", self.holding_cost_per_unit_day_override)
        _assert_finite_nonneg("lost_sale_penalty_override", self.lost_sale_penalty_override)
        _assert_finite_nonneg("backorder_event_penalty_override", self.backorder_event_penalty_override)
        _assert_finite_nonneg("backorder_holding_per_unit_day_override", self.backorder_holding_per_unit_day_override)
        _assert_finite_nonneg("fixed_ordering_cost", self.fixed_ordering_cost)
        _assert_finite_nonneg("variable_ordering_cost", self.variable_ordering_cost)
        _assert_finite_nonneg("lost_margin_multiplier", self.lost_margin_multiplier)
        _assert_finite_nonneg("extra_goodwill_penalty", self.extra_goodwill_penalty)
        _assert_finite_nonneg("backorder_event_multiplier", self.backorder_event_multiplier)
        _assert_finite_nonneg("backorder_daily_multiplier", self.backorder_daily_multiplier)
        _assert_finite_nonneg("max_storage_capacity", self.max_storage_capacity)
        _assert_finite_nonneg("initial_days_of_supply", self.initial_days_of_supply)
        if not isinstance(self.min_order_qty, (int, np.integer)) or isinstance(self.min_order_qty, bool) or self.min_order_qty < 0:
            raise ValueError(f"min_order_qty must be an integer >= 0, got {self.min_order_qty!r}")
        if not isinstance(self.case_pack_size, (int, np.integer)) or isinstance(self.case_pack_size, bool) or self.case_pack_size < 1:
            raise ValueError(f"case_pack_size must be an integer >= 1, got {self.case_pack_size!r}")
        if not isinstance(self.warm_up_days, (int, np.integer)) or isinstance(self.warm_up_days, bool) or self.warm_up_days < 0:
            raise ValueError(f"warm_up_days must be an integer >= 0, got {self.warm_up_days!r}")
        if self.terminal_valuation not in ("salvage_at_cost", "none"):
            raise ValueError(f"Unsupported terminal_valuation: {self.terminal_valuation}")
        if self.capacity_basis not in ("position", "on_hand_plus_order"):
            raise ValueError(f"Unsupported capacity_basis: {self.capacity_basis}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SkuCostArrays:
    """Vectorized per-SKU economic unit costs (float64 arrays of shape `(N,)`)."""

    retail_price: np.ndarray
    unit_cost: np.ndarray
    unit_margin: np.ndarray
    holding_per_day: np.ndarray
    lost_sale_penalty: np.ndarray
    goodwill_penalty: np.ndarray
    backorder_event_penalty: np.ndarray
    backorder_daily_penalty: np.ndarray
    fixed_ordering_cost: np.ndarray
    variable_ordering_cost: np.ndarray


def derive_sku_costs(
    retail_prices: np.ndarray | float,
    params: InventoryPolicyParams,
) -> SkuCostArrays:
    """Derive explicit per-SKU cost arrays from M5 retail prices and documented margin assumptions.

    Important: M5 ``sell_price`` is retail selling price, NOT wholesale cost.
    Default wholesale proxy: ``unit_cost = sell_price * (1 - assumed_gross_margin)``.
    For lost-sales economic comparison:
    - Primary ranking metric ``total_relevant_cost`` sums
      ``holding_cost + ordering_cost + lost_sale_penalty * lost_sales``
      (where default ``lost_sale_penalty = unit_margin * lost_margin_multiplier + extra_goodwill_penalty``).
    - Because forgone contribution margin already captures lost profit, COGS of fulfilled sales
      must NOT be added onto ``total_relevant_cost`` without sales revenue!
    """
    rp = np.atleast_1d(np.asarray(retail_prices, dtype=np.float64))
    if np.any(~np.isfinite(rp)) or np.any(rp < 0.0):
        raise ValueError("retail_prices must be finite and non-negative.")

    if params.unit_cost_override is not None:
        unit_cost = np.full_like(rp, float(params.unit_cost_override))
    else:
        unit_cost = rp * (1.0 - params.assumed_gross_margin)

    unit_margin = np.maximum(rp - unit_cost, 0.0)

    if params.holding_cost_per_unit_day_override is not None:
        holding_day = np.full_like(rp, float(params.holding_cost_per_unit_day_override))
    else:
        holding_day = unit_cost * (params.annual_holding_rate / 365.0)

    if params.lost_sale_penalty_override is not None:
        lost_pen = np.full_like(rp, float(params.lost_sale_penalty_override))
        goodwill = np.maximum(lost_pen - unit_margin, 0.0)
    else:
        lost_pen = unit_margin * params.lost_margin_multiplier + params.extra_goodwill_penalty
        goodwill = np.full_like(rp, float(params.extra_goodwill_penalty))

    if params.backorder_event_penalty_override is not None:
        bo_evt = np.full_like(rp, float(params.backorder_event_penalty_override))
    else:
        bo_evt = unit_margin * params.backorder_event_multiplier

    if params.backorder_holding_per_unit_day_override is not None:
        bo_day = np.full_like(rp, float(params.backorder_holding_per_unit_day_override))
    else:
        bo_day = np.maximum(rp, unit_cost) * (params.backorder_daily_multiplier / 7.0)

    return SkuCostArrays(
        retail_price=rp,
        unit_cost=unit_cost,
        unit_margin=unit_margin,
        holding_per_day=holding_day,
        lost_sale_penalty=lost_pen,
        goodwill_penalty=goodwill,
        backorder_event_penalty=bo_evt,
        backorder_daily_penalty=bo_day,
        fixed_ordering_cost=np.full_like(rp, params.fixed_ordering_cost),
        variable_ordering_cost=np.full_like(rp, params.variable_ordering_cost),
    )


def apply_order_constraints(
    raw_qty: np.ndarray,
    on_hand: np.ndarray,
    on_order: np.ndarray,
    backorder: np.ndarray,
    params: InventoryPolicyParams,
) -> np.ndarray:
    """Apply finite validation, MOQ, integer case-pack rounding, and capacity constraints.

    Capacity basis semantics:
    - ``'on_hand_plus_order'`` (default physical limit): caps ``on_hand + on_order + Q <= cap``
      so physical warehouse space cannot overflow even when backlog is positive.
    - ``'position'`` (net-position limit): caps ``on_hand + on_order - backorder + Q <= cap``.
      Note: when ``backorder > 0``, physical inventory received can exceed ``cap`` under
      net-position control unless backorders absorb incoming units immediately.
    """
    q_in = np.asarray(raw_qty, dtype=np.float64)
    if np.any(~np.isfinite(q_in)):
        raise ValueError("raw_qty contains NaN or Inf values.")
    q = np.maximum(q_in, 0.0)
    pos = q > 1e-12
    out = np.zeros_like(q)
    if not np.any(pos):
        return out

    qp = q[pos]
    if params.min_order_qty > 0:
        qp = np.maximum(qp, float(params.min_order_qty))

    pack = int(params.case_pack_size)
    if pack > 1:
        qp = np.ceil(qp / pack - 1e-12) * pack
    else:
        qp = np.ceil(qp - 1e-12)

    if params.max_storage_capacity is not None:
        cap = float(params.max_storage_capacity)
        if params.capacity_basis == "position":
            used = on_hand[pos] + on_order[pos] - backorder[pos]
        else:
            used = on_hand[pos] + on_order[pos]
        room = np.maximum(cap - used, 0.0)
        if pack > 1:
            max_feas = np.floor(room / pack + 1e-12) * pack
        else:
            max_feas = np.floor(room + 1e-12)
        qp = np.minimum(qp, max_feas)
        if params.min_order_qty > 0:
            qp = np.where(qp < float(params.min_order_qty) - 1e-12, 0.0, qp)
        qp = np.maximum(qp, 0.0)

    out[pos] = qp
    return out
