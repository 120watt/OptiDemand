"""Seven matched replenishment policies for Phase 6A chronological inventory simulation.

Exact protection-period timing (matching simulator end-of-day ordering & start-of-day receipt):
  - An order placed at end of review day `t` arrives at start of `t + L` (for `L >= 1`) or
    post-demand end of `t` (for `L == 0`).
  - The next review order placed at end of `t + R` arrives at start of `t + R + L` (or end of `t + R`).
  - Therefore the exact number of demand days protected by order `t` is:
        P = R + max(L - 1, 0)
    Examples:
      * L=0, R=1 -> P=1  (order arrives end of t, protects t+1)
      * L=1, R=1 -> P=1  (order arrives start of t+1, protects t+1; next arrives start of t+2)
      * L=7, R=7 -> P=13 (order arrives start of t+7; next arrives start of t+14; protects t+1..t+13)
      * L=0, R=7 -> P=7  (order arrives end of t; next arrives end of t+7; protects t+1..t+7)

All external providers MUST be strictly causal at decision day `t` (only information `<= t`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

from optidemand.inventory.config import InventoryPolicyParams, derive_sku_costs
from optidemand.inventory.simulator import simulate_panel_vectorized

POLICY_NAMES: tuple[str, ...] = (
    "fixed_rop_q",
    "moving_average_28",
    "seasonal_naive_7",
    "lgbm_forecast_driven",
    "lgbm_uncertainty_aware",
    "periodic_order_up_to_rs",
    "ss_policy",
)


def compute_protection_days(lead_time_days: int, review_period_days: int) -> int:
    """Exact discrete-time protection period ``P = R + max(L - 1, 0)`` for EOD order / SOD receipt."""
    if lead_time_days < 0 or review_period_days < 1:
        raise ValueError(f"Invalid lead_time={lead_time_days}, review_period={review_period_days}")
    return int(review_period_days) + max(int(lead_time_days) - 1, 0)


@dataclass(frozen=True)
class PolicyDecisionConfig:
    """Parameters guiding how each policy maps forecasts and history to order quantities."""

    policy_name: str
    fixed_rop_override: np.ndarray | None = None
    fixed_q_override: np.ndarray | None = None
    allow_normal_fallback_for_uncertainty: bool = False
    max_safety_stock_days: float = 45.0
    min_cycle_days: float = 7.0
    max_cycle_days: float = 28.0

    def __post_init__(self) -> None:
        if self.min_cycle_days < 0.0 or self.max_cycle_days < self.min_cycle_days:
            raise ValueError(
                f"Cycle day bounds must satisfy 0 <= min <= max, got ({self.min_cycle_days}, {self.max_cycle_days})"
            )
        if self.max_safety_stock_days < 0.0 or not np.isfinite(self.max_safety_stock_days):
            raise ValueError(f"max_safety_stock_days must be finite and >= 0, got {self.max_safety_stock_days}")


def _validate_sku_vector(name: str, arr: np.ndarray, n_skus: int, non_negative: bool = True) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.shape != (n_skus,):
        raise ValueError(f"{name} shape {out.shape} != ({n_skus},)")
    if np.any(~np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if non_negative and np.any(out < 0.0):
        raise ValueError(f"{name} must be non-negative.")
    return out


def compute_protection_forecast_sum(
    forecast_provider: Callable[[int, int], np.ndarray],
    t: int,
    protection_days: int,
    n_skus: int,
) -> np.ndarray:
    """Return expected cumulative demand over `[t+1, t+protection_days]` with strict shape/finite checks."""
    if protection_days <= 0:
        raise ValueError(f"protection_days must be >= 1, got {protection_days}")
    fmat = np.asarray(forecast_provider(t, protection_days), dtype=np.float64)
    if fmat.ndim != 2 or fmat.shape[0] != n_skus or fmat.shape[1] < protection_days:
        raise ValueError(
            f"forecast_provider at t={t} returned shape {fmat.shape}, expected ({n_skus}, >={protection_days})"
        )
    if np.any(~np.isfinite(fmat[:, :protection_days])):
        raise ValueError(f"forecast_provider at t={t} returned NaN or Inf values.")
    return np.sum(np.maximum(fmat[:, :protection_days], 0.0), axis=1)


def compute_eoq_order_qty(
    daily_demand_rate: np.ndarray,
    fixed_order_cost: np.ndarray,
    holding_per_day: np.ndarray,
    min_cycle_days: float = 7.0,
    max_cycle_days: float = 28.0,
) -> np.ndarray:
    """Classic EOQ bounded between `[min_cycle_days, max_cycle_days]` of daily demand.

    Edge cases handled explicitly without epsilon hacks:
    - ``d == 0`` -> ``0.0``
    - ``K == 0`` -> ``d * min_cycle_days``
    - ``h == 0`` and ``K > 0`` -> ``d * max_cycle_days``
    """
    if min_cycle_days < 0.0 or max_cycle_days < min_cycle_days:
        raise ValueError(f"Invalid cycle bounds: ({min_cycle_days}, {max_cycle_days})")
    d = np.maximum(np.asarray(daily_demand_rate, dtype=np.float64), 0.0)
    k = np.maximum(np.asarray(fixed_order_cost, dtype=np.float64), 0.0)
    h = np.maximum(np.asarray(holding_per_day, dtype=np.float64), 0.0)
    if np.any(~np.isfinite(d)) or np.any(~np.isfinite(k)) or np.any(~np.isfinite(h)):
        raise ValueError("EOQ inputs must be finite.")

    lo = d * min_cycle_days
    hi = d * max_cycle_days
    out = np.zeros_like(d)
    pos_d = d > 0.0
    zero_k = pos_d & (k == 0.0)
    zero_h = pos_d & (k > 0.0) & (h == 0.0)
    std = pos_d & (k > 0.0) & (h > 0.0)
    out[zero_k] = lo[zero_k]
    out[zero_h] = hi[zero_h]
    if np.any(std):
        raw = np.sqrt(2.0 * k[std] * d[std] / h[std])
        out[std] = np.clip(raw, lo[std], hi[std])
    return out


def compute_normal_safety_stock(
    daily_std: np.ndarray,
    protection_days: int,
    target_service_level: float,
    max_ss: np.ndarray | None = None,
) -> np.ndarray:
    """Standard parametric safety stock: `z_SL * sigma_daily * sqrt(P)`."""
    if not (0.0 < target_service_level < 1.0):
        raise ValueError(f"target_service_level must be in (0, 1), got {target_service_level}")
    sd = np.asarray(daily_std, dtype=np.float64)
    if np.any(~np.isfinite(sd)):
        raise ValueError("daily_std contains NaN or Inf values.")
    z = float(norm.ppf(target_service_level))
    ss = np.maximum(z * np.maximum(sd, 0.0) * np.sqrt(max(protection_days, 1)), 0.0)
    if max_ss is not None:
        ss = np.minimum(ss, np.maximum(max_ss, 0.0))
    return ss


def compute_empirical_protection_safety_stock(
    cum_error_provider: Callable[[int, int, float], np.ndarray],
    t: int,
    protection_days: int,
    target_service_level: float,
    n_skus: int,
    max_ss: np.ndarray | None = None,
) -> np.ndarray:
    """Empirical quantile of cumulative protection-period out-of-fold residuals `e = y_cum - yhat_cum`.

    Uses cumulative protection-period errors (NOT a sum of daily P90 quantiles!).
    Uncentered empirical residuals adjust for forecast bias without double counting.
    """
    ss = _validate_sku_vector(
        f"cum_error_provider(t={t})",
        cum_error_provider(t, protection_days, target_service_level),
        n_skus,
        non_negative=False,
    )
    ss = np.maximum(ss, 0.0)
    if max_ss is not None:
        ss = np.minimum(ss, np.maximum(max_ss, 0.0))
    return ss


def run_policy_backtest(
    policy_name: str,
    demand: np.ndarray,
    retail_prices: np.ndarray,
    params: InventoryPolicyParams,
    hist_daily_mean: np.ndarray,
    hist_daily_std: np.ndarray,
    forecast_providers: dict[str, Callable[[int, int], np.ndarray]],
    cum_error_quantile_fn: Callable[[int, int, float], np.ndarray] | None = None,
    residual_daily_std_fn: Callable[[str, int], np.ndarray] | None = None,
    initial_on_hand: np.ndarray | None = None,
    initial_pipeline: np.ndarray | None = None,
    initial_backorder: np.ndarray | None = None,
    lead_time_schedule: np.ndarray | None = None,
    decision_cfg: PolicyDecisionConfig | None = None,
    record_daily_totals: bool = False,
    record_sku_traces: bool = False,
    assert_conservation: bool = True,
) -> dict[str, Any]:
    """Execute one replenishment policy under matched simulation conditions."""
    if policy_name not in POLICY_NAMES:
        raise ValueError(f"Unknown policy '{policy_name}'. Expected one of {POLICY_NAMES}")
    cfg = decision_cfg or PolicyDecisionConfig(policy_name=policy_name)

    if demand.ndim != 2:
        raise ValueError(f"demand must be 2D (N, T), got shape {demand.shape}")
    n_skus = demand.shape[0]
    rp = _validate_sku_vector("retail_prices", retail_prices, n_skus, non_negative=True)
    mu_h = _validate_sku_vector("hist_daily_mean", hist_daily_mean, n_skus, non_negative=True)
    sd_h = _validate_sku_vector("hist_daily_std", hist_daily_std, n_skus, non_negative=True)

    costs = derive_sku_costs(rp, params)
    protection_days = compute_protection_days(params.lead_time_days, params.review_period_days)
    max_ss = np.maximum(mu_h * cfg.max_safety_stock_days, sd_h * 6.0)

    if policy_name == "lgbm_uncertainty_aware" and cum_error_quantile_fn is None and not cfg.allow_normal_fallback_for_uncertainty:
        raise ValueError(
            "lgbm_uncertainty_aware requires `cum_error_quantile_fn` (empirical cumulative residuals). "
            "Set `allow_normal_fallback_for_uncertainty=True` only to permit an explicit normal fallback."
        )

    ss_fixed = compute_normal_safety_stock(sd_h, protection_days, params.target_service_level, max_ss)
    if cfg.fixed_rop_override is not None:
        fixed_rop = _validate_sku_vector("fixed_rop_override", cfg.fixed_rop_override, n_skus, non_negative=True)
    else:
        fixed_rop = mu_h * protection_days + ss_fixed

    eoq_q = compute_eoq_order_qty(
        mu_h,
        costs.fixed_ordering_cost,
        costs.holding_per_day,
        min_cycle_days=cfg.min_cycle_days,
        max_cycle_days=cfg.max_cycle_days,
    )
    if cfg.fixed_q_override is not None:
        fixed_q = _validate_sku_vector("fixed_q_override", cfg.fixed_q_override, n_skus, non_negative=True)
    else:
        fixed_q = np.maximum(eoq_q, mu_h * params.review_period_days)

    last_s_target = np.zeros(n_skus, dtype=np.float64)
    last_rop_s = np.zeros(n_skus, dtype=np.float64)
    last_ss = np.zeros(n_skus, dtype=np.float64)
    used_uncertainty_fallback = False

    def _get_daily_sd(model_key: str, t: int) -> np.ndarray:
        if residual_daily_std_fn is None:
            return sd_h
        return _validate_sku_vector(
            f"residual_daily_std_fn({model_key}, {t})",
            residual_daily_std_fn(model_key, t),
            n_skus,
            non_negative=True,
        )

    def _order_fn(
        t: int,
        on_hand: np.ndarray,
        on_order: np.ndarray,
        backorder: np.ndarray,
        inv_pos: np.ndarray,
    ) -> np.ndarray:
        nonlocal last_s_target, last_rop_s, last_ss, used_uncertainty_fallback

        if policy_name == "fixed_rop_q":
            last_ss = ss_fixed
            last_rop_s = fixed_rop
            last_s_target = fixed_rop + fixed_q
            return np.where(inv_pos <= fixed_rop, fixed_q, 0.0)

        if policy_name == "moving_average_28":
            mu_p = compute_protection_forecast_sum(forecast_providers["ma28"], t, protection_days, n_skus)
            ss = compute_normal_safety_stock(_get_daily_sd("ma28", t), protection_days, params.target_service_level, max_ss)
            s_tgt = mu_p + ss
            last_ss, last_rop_s, last_s_target = ss, s_tgt, s_tgt
            return np.maximum(s_tgt - inv_pos, 0.0)

        if policy_name == "seasonal_naive_7":
            mu_p = compute_protection_forecast_sum(forecast_providers["snaive7"], t, protection_days, n_skus)
            ss = compute_normal_safety_stock(_get_daily_sd("snaive7", t), protection_days, params.target_service_level, max_ss)
            s_tgt = mu_p + ss
            last_ss, last_rop_s, last_s_target = ss, s_tgt, s_tgt
            return np.maximum(s_tgt - inv_pos, 0.0)

        if policy_name == "lgbm_forecast_driven":
            mu_p = compute_protection_forecast_sum(forecast_providers["lgbm"], t, protection_days, n_skus)
            ss = compute_normal_safety_stock(_get_daily_sd("lgbm", t), protection_days, params.target_service_level, max_ss)
            s_tgt = mu_p + ss
            last_ss, last_rop_s, last_s_target = ss, s_tgt, s_tgt
            return np.maximum(s_tgt - inv_pos, 0.0)

        if policy_name == "lgbm_uncertainty_aware":
            mu_p = compute_protection_forecast_sum(forecast_providers["lgbm"], t, protection_days, n_skus)
            if cum_error_quantile_fn is not None:
                ss = compute_empirical_protection_safety_stock(
                    cum_error_quantile_fn, t, protection_days, params.target_service_level, n_skus, max_ss
                )
            else:
                used_uncertainty_fallback = True
                ss = compute_normal_safety_stock(_get_daily_sd("lgbm", t), protection_days, params.target_service_level, max_ss)
            s_tgt = mu_p + ss
            last_ss, last_rop_s, last_s_target = ss, s_tgt, s_tgt
            return np.maximum(s_tgt - inv_pos, 0.0)

        if policy_name == "periodic_order_up_to_rs":
            key = "stsb7" if "stsb7" in forecast_providers else "tsb"
            mu_p = compute_protection_forecast_sum(forecast_providers[key], t, protection_days, n_skus)
            ss = compute_normal_safety_stock(_get_daily_sd(key, t), protection_days, params.target_service_level, max_ss)
            s_tgt = mu_p + ss
            last_ss, last_rop_s, last_s_target = ss, s_tgt, s_tgt
            return np.maximum(s_tgt - inv_pos, 0.0)

        # policy_name == "ss_policy": Periodic-review (R, s, S) policy!
        # Both reorder point `s` and protection coverage use P = R + max(L - 1, 0) so skipping
        # a review CANNOT cause an avoidable stockout before the next feasible replenishment arrives!
        mu_p = compute_protection_forecast_sum(forecast_providers["lgbm"], t, protection_days, n_skus)
        if cum_error_quantile_fn is not None:
            ss_p = compute_empirical_protection_safety_stock(
                cum_error_quantile_fn, t, protection_days, params.target_service_level, n_skus, max_ss
            )
        else:
            ss_p = compute_normal_safety_stock(_get_daily_sd("lgbm", t), protection_days, params.target_service_level, max_ss)
        s_low = mu_p + ss_p
        # Target order-up-to level S adds cycle stock / EOQ above reorder point s
        s_high = s_low + np.maximum(eoq_q - mu_p * 0.0, 0.0)
        last_ss, last_rop_s, last_s_target = ss_p, s_low, s_high
        return np.where(inv_pos <= s_low, np.maximum(s_high - inv_pos, 0.0), 0.0)

    if initial_on_hand is None:
        init_oh = np.round(mu_h * params.initial_days_of_supply)
    else:
        init_oh = initial_on_hand

    res = simulate_panel_vectorized(
        demand=demand,
        retail_prices=rp,
        params=params,
        order_fn=_order_fn,
        initial_on_hand=init_oh,
        initial_pipeline=initial_pipeline,
        initial_backorder=initial_backorder,
        lead_time_schedule=lead_time_schedule,
        record_daily_totals=record_daily_totals,
        record_sku_traces=record_sku_traces,
        assert_conservation=assert_conservation,
    )
    res["policy_name"] = policy_name
    res["params"] = params.to_dict()
    res["protection_period_days"] = protection_days
    res["uncertainty_fallback_used"] = used_uncertainty_fallback
    res["final_thresholds"] = {
        "safety_stock_sum": round(float(np.sum(last_ss)), 2),
        "reorder_point_sum": round(float(np.sum(last_rop_s)), 2),
        "order_up_to_sum": round(float(np.sum(last_s_target)), 2),
    }
    return res
