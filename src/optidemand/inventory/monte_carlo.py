"""Phase 6B: Temporally correlated residual pooling, Monte Carlo CRN simulation, and service solvers.

Methodology guarantees:
  - Lead-time / protection-period demand distributions are built from strictly pre-evaluation
    out-of-fold cumulative residuals (`y_cum - yhat_cum`) via moving-block bootstrap or
    contiguous empirical blocks — NEVER by summing daily P90 quantiles!
  - Store-level common shock sampling draws synchronized time-block indices across SKUs
    within each store — including normalized hierarchical fallback SKUs!
  - Default uncentered empirical residuals adjust for systematic forecast bias empirically
    without double-counting bias.
  - Monte Carlo evaluation streams memory-bounded path batches with Common Random Numbers (CRN)
    across policies and never allocates `(N_skus, T, N_paths)` in memory.
  - MC sampling standard error is explicitly distinguished from historical backtesting uncertainty
    (and reported as `None` when `n_paths < 2`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from optidemand.inventory.config import InventoryPolicyParams, derive_sku_costs
from optidemand.inventory.policies import (
    POLICY_NAMES,
    PolicyDecisionConfig,
    compute_protection_days,
    compute_protection_forecast_sum,
    run_policy_backtest,
)

MAX_BATCH_ELEMENTS = 4_000_000  # ~32 MB float64 batch cap


@dataclass(frozen=True)
class StressScenario:
    """Named stress scenario (synthetic perturbations explicitly tagged)."""

    name: str
    description: str
    synthetic_stress: bool = True
    demand_multiplier: float = 1.0
    seasonal_spike_multiplier: float = 1.0
    seasonal_spike_days: tuple[int, int] | None = None  # [start, end)
    lead_time_delta_days: int = 0
    variable_delay_probs: tuple[tuple[int, float], ...] | None = None  # ((extra_days, prob), ...)
    holding_cost_multiplier: float = 1.0
    shortage_penalty_multiplier: float = 1.0
    capacity_multiplier: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_STRESS_SCENARIOS: tuple[StressScenario, ...] = (
    StressScenario("baseline", "Historical residual distribution, nominal assumptions", synthetic_stress=False),
    StressScenario("demand_plus_10", "Synthetic +10% demand shock", demand_multiplier=1.10),
    StressScenario("demand_plus_25", "Synthetic +25% demand shock", demand_multiplier=1.25),
    StressScenario("demand_plus_50", "Synthetic +50% demand shock", demand_multiplier=1.50),
    StressScenario("demand_minus_15", "Synthetic -15% demand contraction", demand_multiplier=0.85),
    StressScenario(
        "seasonal_spike_40",
        "Synthetic +40% 7-day seasonal peak (days 7..13)",
        seasonal_spike_multiplier=1.40,
        seasonal_spike_days=(7, 14),
    ),
    StressScenario("lead_time_plus_2", "Synthetic supplier delay +2 days", lead_time_delta_days=2),
    StressScenario("lead_time_plus_4", "Synthetic supplier delay +4 days", lead_time_delta_days=4),
    StressScenario(
        "variable_delay",
        "Synthetic stochastic supplier delay (+0:50%, +1:25%, +2:15%, +3:10%)",
        variable_delay_probs=((0, 0.50), (1, 0.25), (2, 0.15), (3, 0.10)),
    ),
    StressScenario("holding_plus_50", "Synthetic +50% holding cost", holding_cost_multiplier=1.50),
    StressScenario("shortage_2x", "Synthetic 2x shortage/lost-sale penalty", shortage_penalty_multiplier=2.0),
)


class CumulativeResidualPool:
    """Empirical cumulative out-of-fold residual pool with synchronized hierarchical fallback.

    Preserves multi-day error autocorrelation by extracting contiguous ``P``-day sums of
    daily residuals ``e_t = y_t - yhat_t`` strictly from pre-evaluation out-of-fold records.
    Normalized fallback pools preserve aligned time columns so `common_store_shocks=True`
    remains correlated even when ``n_blocks < min_own_blocks``.
    """

    def __init__(
        self,
        y_oof: np.ndarray,
        yhat_oof: np.ndarray,
        store_ids: np.ndarray | list[str] | None = None,
        regimes: np.ndarray | list[str] | None = None,
        centered: bool = False,
        min_own_blocks: int = 20,
        pool_subsample_seed: int = 0,
        observed_counts: np.ndarray | None = None,
        daily_donors: list[np.ndarray] | None = None,
    ) -> None:
        y = np.asarray(y_oof, dtype=np.float64)
        yh = np.asarray(yhat_oof, dtype=np.float64)
        if y.ndim != 2 or y.shape != yh.shape or y.shape[0] == 0 or y.shape[1] == 0:
            raise ValueError(f"y_oof and yhat_oof must have matching non-empty 2D shapes, got {y.shape} vs {yh.shape}")
        if np.any(~np.isfinite(y)) or np.any(~np.isfinite(yh)):
            raise ValueError("y_oof and yhat_oof must be finite.")
        self.n_skus, self.t_oof = y.shape
        self.observed_counts = (np.full(self.n_skus, self.t_oof) if observed_counts is None
                                else np.asarray(observed_counts))
        # Exclude missing and single-observation proxy histories from donor pools.
        self.donor_mask = np.ones(self.n_skus, dtype=bool) if observed_counts is None else self.observed_counts >= 2
        self.daily_donors = daily_donors
        self.centered = bool(centered)
        self.min_own_blocks = int(min_own_blocks)
        self.pool_subsample_seed = int(pool_subsample_seed)
        self.resid_daily = y - yh
        if self.centered:
            self.resid_daily = self.resid_daily - np.mean(self.resid_daily, axis=1, keepdims=True)
        self.yhat_daily = np.maximum(yh, 0.0)
        self.store_ids = (
            np.full(self.n_skus, "ALL", dtype=object)
            if store_ids is None
            else np.asarray(store_ids, dtype=object)
        )
        self.regimes = (
            np.full(self.n_skus, "ALL", dtype=object)
            if regimes is None
            else np.asarray(regimes, dtype=object)
        )
        if len(self.store_ids) != self.n_skus or len(self.regimes) != self.n_skus:
            raise ValueError("store_ids and regimes must match n_skus.")
        self._cache: dict[int, dict[str, Any]] = {}

    def _uniform_subsample_1d(self, vals: np.ndarray, rng: np.random.Generator, cap: int = 4000) -> np.ndarray:
        if vals.size <= cap:
            return vals.copy()
        idx = rng.choice(vals.size, size=cap, replace=False)
        return vals[idx]

    def _build_for_protection(self, protection_days: int) -> dict[str, Any]:
        p = int(protection_days)
        if p < 1:
            raise ValueError(f"protection_days must be >= 1, got {p}")
        if p in self._cache:
            return self._cache[p]

        # Fall back to resampling observed days when a whole-history sum would be constant.
        if self.t_oof > p:
            cs_r = np.concatenate(
                [np.zeros((self.n_skus, 1), dtype=np.float64), np.cumsum(self.resid_daily, axis=1)],
                axis=1,
            )
            cs_h = np.concatenate(
                [np.zeros((self.n_skus, 1), dtype=np.float64), np.cumsum(self.yhat_daily, axis=1)],
                axis=1,
            )
            cum_r = cs_r[:, p:] - cs_r[:, :-p]
            cum_h = cs_h[:, p:] - cs_h[:, :-p]
        else:
            # Independent resamples prevent exact multiples of history cancelling all variation.
            rng = np.random.default_rng([self.pool_subsample_seed, p])
            draws = max(self.t_oof, min(256, 2_000_000 // self.n_skus))
            cum_r = np.zeros((self.n_skus, draws))
            cum_h = np.zeros_like(cum_r)
            for _ in range(p):
                columns = rng.integers(self.t_oof, size=draws)
                cum_r += self.resid_daily[:, columns]
                cum_h += self.yhat_daily[:, columns]

        n_blocks = cum_r.shape[1]
        scale_r = np.sqrt(np.maximum(cum_h, 0.25))
        norm_r = cum_r / scale_r  # (N, n_blocks) — aligned along calendar block axis!

        rng = np.random.default_rng(self.pool_subsample_seed + p * 31)
        group_pools: dict[tuple[str, str], np.ndarray] = {}
        group_donors: dict[tuple[str, str], np.ndarray] = {}
        regime_pools: dict[str, np.ndarray] = {}
        regime_donors: dict[str, np.ndarray] = {}

        grouped: dict[tuple[str, str], list[int]] = {}
        for i, (sid, regime) in enumerate(zip(self.store_ids, self.regimes, strict=True)):
            if self.donor_mask[i]:
                grouped.setdefault((str(sid), str(regime)), []).append(i)
        for key, indices in grouped.items():
            rows_2d = norm_r[indices]
            group_donors[key] = rows_2d
            group_pools[key] = self._uniform_subsample_1d(rows_2d.ravel(), rng)
        for r in sorted(set(str(x) for x in self.regimes)):
            m = (self.regimes == r) & self.donor_mask
            if np.any(m):
                rows_2d = norm_r[m]
                regime_donors[r] = rows_2d
                regime_pools[r] = self._uniform_subsample_1d(rows_2d.ravel(), rng)
        global_pool = self._uniform_subsample_1d(norm_r[self.donor_mask].ravel(), rng) if self.donor_mask.any() else np.zeros(1)

        entry = {
            "cum_r": cum_r,
            "cum_h": cum_h,
            "norm_r": norm_r,
            "n_blocks": n_blocks,
            "group_pools": group_pools,
            "group_donors": group_donors,
            "regime_pools": regime_pools,
            "regime_donors": regime_donors,
            "global_pool": global_pool,
        }
        self._cache[p] = entry
        return entry

    def _select_pool_1d(self, data: dict[str, Any], i: int) -> np.ndarray:
        key = (str(self.store_ids[i]), str(self.regimes[i]))
        pool = data["group_pools"].get(key)
        if pool is not None and pool.size >= 20:
            return pool
        rpool = data["regime_pools"].get(str(self.regimes[i]))
        if rpool is not None and rpool.size >= 20:
            return rpool
        return data["global_pool"]

    def signed_residual_quantiles(
        self,
        protection_days: int,
        quantiles: tuple[float, ...],
        yhat_cum_current: np.ndarray | None = None,
        methods: tuple[str, ...] | None = None,
    ) -> dict[float, np.ndarray]:
        """Compute signed residual quantiles from own history or the exact hierarchical fallback pool.

        Does NOT clip residuals to >= 0; callers clip final demand `max(yhat + q_resid, 0)`.
        """
        data = self._build_for_protection(protection_days)
        own = self.observed_counts - protection_days + 1 >= self.min_own_blocks
        m_list = methods if methods is not None else tuple("linear" for _ in quantiles)
        if len(m_list) != len(quantiles):
            raise ValueError("methods length must match quantiles length.")

        out: dict[float, np.ndarray] = {}
        if own.all():
            for q, meth in zip(quantiles, m_list, strict=True):
                out[q] = np.quantile(data["cum_r"], q, axis=1, method=meth)
            return out

        if yhat_cum_current is None:
            yhat_cum_current = np.mean(data["cum_h"], axis=1)
        scale_cur = np.sqrt(np.maximum(np.asarray(yhat_cum_current, dtype=np.float64), 0.25))
        for q, meth in zip(quantiles, m_list, strict=True):
            vec = np.empty(self.n_skus, dtype=np.float64)
            for i in range(self.n_skus):
                if own[i]:
                    vec[i] = np.quantile(data["cum_r"][i], q, method=meth)
                    continue
                pool = self._select_pool_1d(data, i)
                vec[i] = float(np.quantile(pool, q, method=meth)) * scale_cur[i]
            out[q] = vec
        return out

    def empirical_safety_stock_quantile(
        self,
        protection_days: int,
        target_service_level: float,
        yhat_cum_current: np.ndarray | None = None,
    ) -> np.ndarray:
        """Finite-sample empirical quantile of cumulative P-day residuals (clipped >= 0 for safety stock)."""
        if not (0.0 < target_service_level < 1.0):
            raise ValueError(f"target_service_level must be in (0, 1), got {target_service_level}")
        q_signed = self.signed_residual_quantiles(
            protection_days=protection_days,
            quantiles=(target_service_level,),
            yhat_cum_current=yhat_cum_current,
            methods=("higher",),
        )[target_service_level]
        return np.maximum(q_signed, 0.0)

    def sample_protection_demand(
        self,
        yhat_cum: np.ndarray,
        protection_days: int,
        n_paths: int,
        seed: int = 42,
        common_store_shocks: bool = True,
        sku_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Draw `(N, n_paths)` non-negative cumulative protection-period demand samples.

        When `common_store_shocks=True`, ALL SKUs within a store share synchronized calendar
        block start indices per path — both for own-history blocks AND aligned fallback donors!
        """
        yh = np.maximum(np.asarray(yhat_cum, dtype=np.float64), 0.0)
        if yh.shape != (self.n_skus,):
            raise ValueError(f"yhat_cum shape {yh.shape} != ({self.n_skus},)")
        if n_paths < 1:
            raise ValueError(f"n_paths must be >= 1, got {n_paths}")

        rng = np.random.default_rng(seed)
        data = self._build_for_protection(protection_days)
        cum_r = data["cum_r"]
        norm_r = data["norm_r"]
        n_blocks = data["n_blocks"]
        selected = np.arange(self.n_skus) if sku_indices is None else np.asarray(sku_indices, dtype=int)
        eps = np.empty((len(selected), n_paths), dtype=np.float64)
        # Preserve synchronized calendar shocks, including for a selected subset.
        active_stores = set(map(str, self.store_ids[selected]))
        by_store = {sid: rng.integers(n_blocks, size=n_paths) for sid in sorted(active_stores)}
        for j, i in enumerate(selected):
            sid, regime = str(self.store_ids[i]), str(self.regimes[i])
            b_idx = by_store[sid] if common_store_shocks else rng.integers(n_blocks, size=n_paths)
            if self.observed_counts[i] - protection_days + 1 >= self.min_own_blocks:
                eps[j] = cum_r[i, b_idx]
            else:
                donors = data["group_donors"].get((sid, regime))
                if donors is None or donors.size < 20:
                    donors = data["regime_donors"].get(regime, norm_r)
                donor = rng.integers(donors.shape[0], size=n_paths)
                eps[j] = donors[donor, b_idx] * np.sqrt(max(yh[i], 0.25))
        return np.maximum(yh[selected, None] + eps, 0.0)

    def sample_daily_demand_paths(
        self,
        yhat_daily: np.ndarray,
        n_paths: int,
        block_length: int = 7,
        seed: int = 42,
        common_store_shocks: bool = True,
        path_offset: int = 0,
    ) -> np.ndarray:
        """Draw `(n_paths, N, T)` daily demand paths via moving-block bootstrap of daily residuals."""
        yh = np.maximum(np.asarray(yhat_daily, dtype=np.float64), 0.0)
        if yh.ndim != 2 or yh.shape[0] != self.n_skus:
            raise ValueError(f"yhat_daily shape {yh.shape} incompatible with n_skus={self.n_skus}")
        t_len = yh.shape[1]
        bl = max(1, min(int(block_length), self.t_oof - 1))
        max_start = self.t_oof - bl + 1
        n_chunks = int(np.ceil(t_len / bl))
        paths = np.empty((n_paths, self.n_skus, t_len), dtype=np.float64)
        _, groups = np.unique(self.store_ids, return_inverse=True)
        if not common_store_shocks:
            groups = np.arange(self.n_skus)
        # Chunk-major layout preserves every prefix when the evaluation horizon changes.
        for m in range(n_paths):
            rng = np.random.default_rng([seed, path_offset + m, 0])
            if self.daily_donors:
                # One selected SKU, one normalized donor per path. Draws remain paired across scenarios.
                donor = self.daily_donors[int(rng.integers(len(self.daily_donors)))]
                width = min(bl, max(1, len(donor) - 1))
                begins = rng.integers(len(donor) - width + 1, size=(t_len + width - 1) // width)
                indices = (begins[:, None] + np.arange(width)).ravel()[:t_len]
                paths[m] = np.maximum(yh + donor[indices] * np.sqrt(np.maximum(yh, 0.25)), 0.0)
                continue
            starts = rng.integers(max_start, size=(n_chunks, int(groups.max())+1))
            cols = (starts[:, groups].T[:, :, None] + np.arange(bl)).reshape(self.n_skus, -1)
            eps = np.take_along_axis(self.resid_daily, cols[:, :t_len], axis=1)
            paths[m] = np.maximum(yh + eps, 0.0)
        return paths


def solve_fill_rate_order_up_to(demand_samples: np.ndarray, target_fill_rate: float) -> float:
    """Solve `E[(D - S)^+] / E[D] <= 1 - target_fill_rate` numerically for 1D sample array `D`."""
    if not (0.0 < target_fill_rate < 1.0):
        raise ValueError(f"target_fill_rate must be in (0, 1), got {target_fill_rate}")
    d = np.maximum(np.asarray(demand_samples, dtype=np.float64), 0.0)
    mu = float(np.mean(d))
    if mu <= 1e-12:
        return 0.0
    max_allowed_short = (1.0 - target_fill_rate) * mu
    lo, hi = 0.0, float(np.max(d))
    if hi <= 0.0:
        return 0.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        exp_short = float(np.mean(np.maximum(d - mid, 0.0)))
        if exp_short <= max_allowed_short:
            hi = mid
        else:
            lo = mid
    return float(hi)


def compute_sku_protection_plan(
    demand_samples: np.ndarray,
    inventory_position: float,
    target_cycle_sl: float = 0.90,
    target_fill_rate: float | None = None,
    min_order_qty: int = 0,
    case_pack_size: int = 1,
    *,
    round_shortage_display: bool = True,
) -> dict[str, Any]:
    """Compute transparent SKU replenishment math from empirical protection-period demand samples."""
    d = np.maximum(np.asarray(demand_samples, dtype=np.float64), 0.0)
    if d.ndim != 1 or d.size == 0 or np.any(~np.isfinite(d)):
        raise ValueError("demand_samples must be non-empty finite 1D array.")
    exp_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1)) if d.size > 1 else 0.0
    p50 = float(np.quantile(d, 0.50))
    p90 = float(np.quantile(d, 0.90))
    p95 = float(np.quantile(d, 0.95))

    s_csl = float(np.quantile(d, target_cycle_sl, method="higher"))
    s_fill = (
        solve_fill_rate_order_up_to(d, target_fill_rate)
        if target_fill_rate is not None
        else None
    )
    order_up_to = max(s_csl, s_fill) if s_fill is not None else s_csl
    adjustment = order_up_to - exp_d
    safety_stock = max(adjustment, 0.0)
    source = "cycle_service_level" if s_fill is None or s_csl > s_fill else (
        "fill_rate" if s_fill > s_csl else "tied"
    )
    raw_order = max(order_up_to - float(inventory_position), 0.0)

    rec_qty = raw_order
    if rec_qty > 1e-12:
        if min_order_qty > 0:
            rec_qty = max(rec_qty, float(min_order_qty))
        if case_pack_size > 1:
            rec_qty = float(np.ceil(rec_qty / case_pack_size - 1e-12) * case_pack_size)
        else:
            rec_qty = float(np.ceil(rec_qty - 1e-12))

    post_pos = float(inventory_position) + rec_qty
    short_vec = np.maximum(d - post_pos, 0.0)
    short_no_ord = np.maximum(d - float(inventory_position), 0.0)

    def report(values: np.ndarray) -> float:
        mean = float(np.mean(values))
        return round(mean, 4) if round_shortage_display else mean

    return {
        "signed_target_adjustment": adjustment,
        "selected_target_source": source,
        "expected_protection_demand": exp_d,
        "std_protection_demand": std_d,
        "p50_demand": p50,
        "p90_demand": p90,
        "p95_demand": p95,
        "order_up_to_cycle_sl": s_csl,
        "order_up_to_fill_rate": s_fill if s_fill is not None else None,
        "order_up_to_selected": order_up_to,
        "safety_stock": safety_stock,
        "reorder_point": order_up_to,
        "inventory_position": float(inventory_position),
        "raw_recommended_order_qty": raw_order,
        "recommended_order_qty": rec_qty,
        "shortage_prob_without_order": report(d > float(inventory_position) + 1e-9),
        "expected_shortage_without_order": report(short_no_ord),
        "shortage_prob_after_order": report(d > post_pos + 1e-9),
        "expected_shortage_after_order": report(short_vec),
    }


def validate_ltd_distribution(
    y_future_cum: np.ndarray,
    yhat_future_cum: np.ndarray,
    pool: CumulativeResidualPool,
    protection_days: int,
    daily_std_baseline: np.ndarray,
    naive_sum_daily_p90: np.ndarray | None = None,
) -> dict[str, Any]:
    """Validate cumulative protection-period distribution coverage vs naive independence & daily-P90 sum."""
    y_c = np.asarray(y_future_cum, dtype=np.float64)
    yh_c = np.asarray(yhat_future_cum, dtype=np.float64)
    if y_c.shape != yh_c.shape or y_c.ndim != 1:
        raise ValueError("y_future_cum and yhat_future_cum must be matching 1D arrays.")

    q_map = pool.signed_residual_quantiles(
        protection_days=protection_days,
        quantiles=(0.10, 0.50, 0.90, 0.95),
        yhat_cum_current=yh_c,
        methods=("lower", "linear", "higher", "higher"),
    )
    p10 = np.maximum(yh_c + q_map[0.10], 0.0)
    p50 = np.maximum(yh_c + q_map[0.50], 0.0)
    p90 = np.maximum(yh_c + q_map[0.90], 0.0)
    p95 = np.maximum(yh_c + q_map[0.95], 0.0)

    z90 = 1.2815515655446004
    norm_p90 = np.maximum(yh_c + z90 * np.maximum(daily_std_baseline, 0.0) * np.sqrt(protection_days), 0.0)

    out: dict[str, Any] = {
        "n_series": int(len(y_c)),
        "protection_days": int(protection_days),
        "block_pool_p10_p90_coverage": round(float(np.mean((y_c >= p10) & (y_c <= p90))), 5),
        "block_pool_p90_coverage": round(float(np.mean(y_c <= p90)), 5),
        "block_pool_p95_coverage": round(float(np.mean(y_c <= p95)), 5),
        "block_pool_mean_p10_p90_width": round(float(np.mean(p90 - p10)), 4),
        "block_pool_p50_bias": round(float(np.mean(p50 - y_c)), 4),
        "naive_normal_p90_coverage": round(float(np.mean(y_c <= norm_p90)), 5),
        "naive_normal_mean_p90": round(float(np.mean(norm_p90)), 4),
        "block_pool_mean_p90": round(float(np.mean(p90)), 4),
    }
    if naive_sum_daily_p90 is not None:
        ns = np.asarray(naive_sum_daily_p90, dtype=np.float64)
        out["naive_sum_daily_p90_coverage"] = round(float(np.mean(y_c <= ns)), 5)
        out["naive_sum_daily_p90_mean"] = round(float(np.mean(ns)), 4)
    return out


def _apply_scenario_params(
    base_params: InventoryPolicyParams,
    scenario: StressScenario,
) -> InventoryPolicyParams:
    cap = base_params.max_storage_capacity
    if cap is not None and scenario.capacity_multiplier is not None:
        cap = cap * scenario.capacity_multiplier
    return InventoryPolicyParams(
        mode=base_params.mode,
        lead_time_days=base_params.lead_time_days + scenario.lead_time_delta_days,
        review_period_days=base_params.review_period_days,
        review_offset=base_params.review_offset,
        target_service_level=base_params.target_service_level,
        assumed_gross_margin=base_params.assumed_gross_margin,
        annual_holding_rate=base_params.annual_holding_rate * scenario.holding_cost_multiplier,
        unit_cost_override=base_params.unit_cost_override,
        holding_cost_per_unit_day_override=(
            None
            if base_params.holding_cost_per_unit_day_override is None
            else base_params.holding_cost_per_unit_day_override * scenario.holding_cost_multiplier
        ),
        lost_sale_penalty_override=(
            None
            if base_params.lost_sale_penalty_override is None
            else base_params.lost_sale_penalty_override * scenario.shortage_penalty_multiplier
        ),
        backorder_event_penalty_override=(
            None
            if base_params.backorder_event_penalty_override is None
            else base_params.backorder_event_penalty_override * scenario.shortage_penalty_multiplier
        ),
        backorder_holding_per_unit_day_override=(
            None
            if base_params.backorder_holding_per_unit_day_override is None
            else base_params.backorder_holding_per_unit_day_override * scenario.shortage_penalty_multiplier
        ),
        fixed_ordering_cost=base_params.fixed_ordering_cost,
        variable_ordering_cost=base_params.variable_ordering_cost,
        lost_margin_multiplier=base_params.lost_margin_multiplier * scenario.shortage_penalty_multiplier,
        extra_goodwill_penalty=base_params.extra_goodwill_penalty * scenario.shortage_penalty_multiplier,
        backorder_event_multiplier=base_params.backorder_event_multiplier * scenario.shortage_penalty_multiplier,
        backorder_daily_multiplier=base_params.backorder_daily_multiplier * scenario.shortage_penalty_multiplier,
        min_order_qty=base_params.min_order_qty,
        case_pack_size=base_params.case_pack_size,
        max_storage_capacity=cap,
        capacity_basis=base_params.capacity_basis,
        settle_same_day_backorder=base_params.settle_same_day_backorder,
        terminal_valuation=base_params.terminal_valuation,
        apply_terminal_backlog_liability=base_params.apply_terminal_backlog_liability,
        initial_days_of_supply=base_params.initial_days_of_supply,
        warm_up_days=base_params.warm_up_days,
    )


def run_mc_policy_comparison(
    policies: tuple[str, ...],
    yhat_daily: np.ndarray,
    retail_prices: np.ndarray,
    base_params: InventoryPolicyParams,
    hist_daily_mean: np.ndarray,
    hist_daily_std: np.ndarray,
    pool: CumulativeResidualPool,
    forecast_providers: dict[str, Callable[[int, int], np.ndarray]],
    n_paths: int = 100,
    batch_size: int = 25,
    block_length: int = 7,
    seed: int = 42,
    scenario: StressScenario | None = None,
    common_store_shocks: bool = True,
    initial_on_hand: np.ndarray | None = None,
    record_fan_sku_idx: int | None = None,
    reference_policy: str = "lgbm_uncertainty_aware",
    path_metrics: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Streamed batched Monte Carlo simulation comparing policies using Common Random Numbers (CRN)."""
    if n_paths < 1:
        raise ValueError("n_paths must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    for p in policies:
        if p not in POLICY_NAMES:
            raise ValueError(f"Unknown policy '{p}'")
    scen = scenario or DEFAULT_STRESS_SCENARIOS[0]
    eff_params = _apply_scenario_params(base_params, scen)
    t_len = yhat_daily.shape[1]
    n_skus = yhat_daily.shape[0]
    _ = derive_sku_costs(retail_prices, eff_params)

    # Enforce memory-bounded batch cap (~32 MB per float64 batch)
    mem_cap_paths = max(1, MAX_BATCH_ELEMENTS // max(1, n_skus * t_len))
    eff_batch_size = min(int(batch_size), int(n_paths), mem_cap_paths)

    # Pass current protection-period forecast sum so normalized fallback scaling uses live forecast!
    def _emp_ss_fn(t: int, p_days: int, sl: float) -> np.ndarray:
        yhat_cur = (
            compute_protection_forecast_sum(forecast_providers["lgbm"], t, p_days, n_skus)
            if "lgbm" in forecast_providers
            else None
        )
        return pool.empirical_safety_stock_quantile(p_days, sl, yhat_cum_current=yhat_cur)

    per_policy_costs: dict[str, list[float]] = {p: [] for p in policies}
    per_policy_hold: dict[str, list[float]] = {p: [] for p in policies}
    per_policy_short: dict[str, list[float]] = {p: [] for p in policies}
    per_policy_ord: dict[str, list[float]] = {p: [] for p in policies}
    per_policy_fill: dict[str, list[float]] = {p: [] for p in policies}
    per_policy_csl: dict[str, list[float]] = {p: [] for p in policies}
    per_policy_lost: dict[str, list[float]] = {p: [] for p in policies}
    per_policy_so_prob: dict[str, list[float]] = {p: [] for p in policies}
    fan_oh_ref: list[np.ndarray] = []

    done = 0
    batch_id = 0
    while done < n_paths:
        b = min(eff_batch_size, n_paths - done)
        demand_batch = pool.sample_daily_demand_paths(
            yhat_daily=yhat_daily,
            n_paths=b,
            block_length=block_length,
            seed=seed, path_offset=done,
            common_store_shocks=common_store_shocks,
        )
        # In-place synthetic demand scaling across ALL policies (CRN!)
        if scen.demand_multiplier != 1.0:
            demand_batch *= scen.demand_multiplier
        if scen.seasonal_spike_days is not None and scen.seasonal_spike_multiplier != 1.0:
            s0, s1 = scen.seasonal_spike_days
            demand_batch[:, :, s0 : min(s1, t_len)] *= scen.seasonal_spike_multiplier

        lt_batch: list[np.ndarray | None] = [None] * b
        if scen.variable_delay_probs is not None:
            extras = np.array([e for e, _ in scen.variable_delay_probs], dtype=np.int32)
            probs = np.array([pr for _, pr in scen.variable_delay_probs], dtype=np.float64)
            probs /= np.sum(probs)
            for m in range(b):
                rng_lt = np.random.default_rng([seed, done + m, 1])
                lt_batch[m] = eff_params.lead_time_days + rng_lt.choice(extras, size=t_len, p=probs).astype(np.int32)

        for m in range(b):
            d_m = demand_batch[m]
            lt_m = lt_batch[m]
            for pname in policies:
                res = run_policy_backtest(
                    policy_name=pname,
                    demand=d_m,
                    retail_prices=retail_prices,
                    params=eff_params,
                    hist_daily_mean=hist_daily_mean,
                    hist_daily_std=hist_daily_std,
                    forecast_providers=forecast_providers,
                    cum_error_quantile_fn=_emp_ss_fn,
                    initial_on_hand=initial_on_hand,
                    lead_time_schedule=lt_m,
                    decision_cfg=PolicyDecisionConfig(policy_name=pname),
                    record_sku_traces=(record_fan_sku_idx is not None and pname == reference_policy),
                    assert_conservation=(m == 0 and batch_id == 0),
                )
                met = res["metrics"]
                per_policy_costs[pname].append(float(met["total_relevant_cost"]))
                per_policy_hold[pname].append(float(met["holding_cost"]))
                per_policy_short[pname].append(float(met["stockout_cost"] + met["backorder_cost"] + met["terminal_backlog_liability"]))
                per_policy_ord[pname].append(float(met["ordering_cost"]))
                per_policy_fill[pname].append(float(met["fill_rate"]) if met["fill_rate"] is not None else np.nan)
                per_policy_csl[pname].append(float(met["cycle_service_level"]) if met["cycle_service_level"] is not None else np.nan)
                per_policy_lost[pname].append(float(met["units_short"]))
                per_policy_so_prob[pname].append(1.0 if met["units_short"] > 0.0 else 0.0)
                if record_fan_sku_idx is not None and pname == reference_policy and res["traces"] is not None:
                    fan_oh_ref.append(res["traces"]["closing_on_hand"][record_fan_sku_idx].copy())
        done += b
        batch_id += 1

    summaries: dict[str, dict[str, Any]] = {}
    for pname in policies:
        c_arr = np.asarray(per_policy_costs[pname], dtype=np.float64)
        fill = np.asarray(per_policy_fill[pname])
        csl = np.asarray(per_policy_csl[pname])
        if path_metrics is not None:
            path_metrics[pname] = {
                "relevant_cost": c_arr, "fill_rate": fill, "cycle_service_level": csl,
                "units_short": np.asarray(per_policy_lost[pname]),
                "stockout_probability": np.asarray(per_policy_so_prob[pname]),
            }
        n_c = len(c_arr)
        sd_val = float(np.std(c_arr, ddof=1)) if n_c > 1 else None
        se_val = float(np.std(c_arr, ddof=1) / np.sqrt(n_c)) if n_c > 1 else None
        summaries[pname] = {
            "n_paths": int(n_c),
            "mean_relevant_cost": float(np.mean(c_arr)),
            "std_relevant_cost": sd_val,
            "mc_standard_error": se_val,
            "p50_cost": float(np.quantile(c_arr, 0.50)),
            "p95_cost": float(np.quantile(c_arr, 0.95)),
            "mean_holding_cost": float(np.mean(per_policy_hold[pname])),
            "mean_ordering_cost": float(np.mean(per_policy_ord[pname])),
            "mean_shortage_cost": float(np.mean(per_policy_short[pname])),
            "mean_fill_rate": float(np.nanmean(fill)) if np.isfinite(fill).any() else None,
            "valid_fill_paths": int(np.isfinite(fill).sum()),
            "zero_demand_paths": int(np.isnan(fill).sum()),
            "mean_cycle_service_level": float(np.nanmean(csl)) if np.isfinite(csl).any() else None,
            "valid_cycle_paths": int(np.isfinite(csl).sum()),
            "expected_units_short": float(np.mean(per_policy_lost[pname])),
            "portfolio_stockout_prob": float(np.mean(per_policy_so_prob[pname])),
            "cost_samples": [float(x) for x in c_arr[:200]],
        }

    paired_diffs: dict[str, dict[str, Any]] = {}
    if reference_policy in policies:
        ref_c = np.asarray(per_policy_costs[reference_policy], dtype=np.float64)
        for pname in policies:
            if pname == reference_policy:
                continue
            oth_c = np.asarray(per_policy_costs[pname], dtype=np.float64)
            diff = ref_c - oth_c
            md = float(np.mean(diff))
            if len(diff) > 1:
                se_d = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
                ci_lo = md - 1.96 * se_d
                ci_hi = md + 1.96 * se_d
                se_out: float | None = se_d
            else:
                se_out, ci_lo, ci_hi = None, None, None
            paired_diffs[f"{reference_policy}_minus_{pname}"] = {
                "mean_diff": md,
                "mc_se_diff": se_out,
                "ci95_low_mc": ci_lo,
                "ci95_high_mc": ci_hi,
                "prob_ref_cheaper": float(np.mean(ref_c < oth_c)),
            }

    fan_chart: dict[str, list[float]] | None = None
    if fan_oh_ref:
        mat = np.vstack(fan_oh_ref)
        fan_chart = {
            f"p{q}": [round(float(x), 3) for x in np.quantile(mat, q / 100.0, axis=0)]
            for q in (10, 25, 50, 75, 90, 95)
        }

    return {
        "scenario": scen.to_dict(),
        "crn_scheme": "path_indexed_v1",
        "n_skus": n_skus,
        "horizon_days": t_len,
        "protection_period_days": compute_protection_days(eff_params.lead_time_days, eff_params.review_period_days),
        "n_paths": n_paths,
        "effective_batch_size": eff_batch_size,
        "block_length": block_length,
        "common_store_shocks": common_store_shocks,
        "seed": seed,
        "uncertainty_note": (
            "mc_standard_error measures finite-sample Monte Carlo variance over bootstrap paths ONLY, "
            "NOT historical out-of-sample backtest uncertainty across different calendar regimes."
        ),
        "policies": summaries,
        "paired_crn_diffs": paired_diffs,
        "fan_chart_on_hand": fan_chart,
    }


def paired_stat(baseline: np.ndarray, stress: np.ndarray) -> dict[str, Any]:
    """Preserve path indices until the joint validity mask is applied."""
    if baseline.shape != stress.shape:
        raise ValueError("Scenario path counts must agree.")
    valid = np.isfinite(baseline) & np.isfinite(stress)
    x, y = baseline[valid], stress[valid]
    diff = y - x
    n = len(diff)
    mean = float(diff.mean()) if n else None
    sd = float(diff.std(ddof=1)) if n > 1 else None
    se = float(sd / np.sqrt(n)) if sd is not None else None
    return {
        "n_pairs": n, "baseline_mean": float(x.mean()) if n else None,
        "stress_mean": float(y.mean()) if n else None, "mean_delta": mean,
        "sd_delta": sd, "mc_se_delta": se,
        "ci95_low_mc": mean - 1.96 * se if se is not None else None,
        "ci95_high_mc": mean + 1.96 * se if se is not None else None,
    }


def paired_policy_metrics(
    baseline: dict[str, np.ndarray], stress: dict[str, np.ndarray],
) -> dict[str, Any]:
    cost_b, cost_s = baseline["relevant_cost"], stress["relevant_cost"]
    p95_b, p95_s = float(np.quantile(cost_b, .95)), float(np.quantile(cost_s, .95))
    return {
        **{key: paired_stat(values, stress[key]) for key, values in baseline.items()},
        "baseline_p95_cost": p95_b, "stress_p95_cost": p95_s, "p95_cost_delta": p95_s - p95_b,
        "probability_stress_cost_higher": float(np.mean(cost_s > cost_b)),
        "probability_cost_tie": float(np.mean(cost_s == cost_b)),
        "zero_demand_paths_baseline": int(np.isnan(baseline["fill_rate"]).sum()),
        "zero_demand_paths_stress": int(np.isnan(stress["fill_rate"]).sum()),
    }
