"""Phase 7C: Inventory recommendations, simulation, MC & MILP optimization on custom datasets.

Strictly reuses existing engines under `src/optidemand/inventory/` with ZERO M5 hardcoding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from optidemand.api.errors import APIError
from optidemand.api.schemas.inventory import (
    CustomInventoryParams,
    CustomMonteCarloRequest,
    CustomOptimizeRequest,
    CustomSimulateRequest,
    SkuRecommendRequest,
)
from optidemand.api.services.forecasting import (
    CustomPanel,
    load_custom_panel,
    load_or_fallback_forecast,
)
from optidemand.inventory.config import (
    InventoryPolicyParams,
    apply_order_constraints,
    derive_sku_costs,
)
from optidemand.inventory.monte_carlo import (
    CumulativeResidualPool,
    StressScenario,
    compute_sku_protection_plan,
    run_mc_policy_comparison,
)
from optidemand.inventory.optimizer import build_candidate_grid, compare_allocation_methods
from optidemand.inventory.policies import (
    PolicyDecisionConfig,
    compute_protection_days,
    run_policy_backtest,
)


def _to_policy_params(
    p: CustomInventoryParams,
    warm_up_days: int = 0,
    init_dos: float = 14.0,
) -> InventoryPolicyParams:
    return InventoryPolicyParams(
        mode=p.mode,
        lead_time_days=p.lead_time_days,
        review_period_days=p.review_period_days,
        target_service_level=p.target_service_level,
        assumed_gross_margin=p.assumed_gross_margin,
        annual_holding_rate=p.annual_holding_rate,
        fixed_ordering_cost=p.fixed_ordering_cost,
        lost_margin_multiplier=p.lost_margin_multiplier,
        min_order_qty=p.min_order_qty,
        case_pack_size=p.case_pack_size,
        max_storage_capacity=p.max_storage_capacity,
        warm_up_days=warm_up_days,
        initial_days_of_supply=init_dos,
    )


def _hist_stats(panel: CustomPanel, end_t: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    n = panel.sales_wide.shape[0]
    cut = panel.sales_wide.shape[1] if end_t is None else max(1, min(end_t, panel.sales_wide.shape[1]))
    h_mean = np.zeros(n, dtype=np.float64)
    h_std = np.zeros(n, dtype=np.float64)
    for i in range(n):
        vals = panel.sales_wide[i, :cut][panel.active_wide[i, :cut]]
        if vals.size > 0:
            h_mean[i] = float(np.mean(vals))
            h_std[i] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return h_mean, h_std


def _origin_prices_at(panel: CustomPanel, end_t: int, default_price: float) -> np.ndarray:
    """Resolve latest observed price strictly <= end_t (no future price leakage!)."""
    p_hist = panel.price_wide[:, :end_t]
    fin_all = p_hist[np.isfinite(p_hist) & (p_hist > 0.0)]
    fb = float(np.median(fin_all)) if fin_all.size > 0 else float(default_price)
    out = np.empty(panel.sales_wide.shape[0], dtype=np.float64)
    for i in range(panel.sales_wide.shape[0]):
        fin = np.flatnonzero(np.isfinite(p_hist[i]) & (p_hist[i] > 0.0))
        out[i] = float(p_hist[i, fin[-1]]) if fin.size > 0 else fb
    return out


def _resolve_sku_idx(panel: CustomPanel, store_id: str | None, item_id: str | None) -> int:
    df = panel.meta_df
    if store_id is None and item_id is None:
        return 0
    mask = np.ones(len(df), dtype=bool)
    if store_id is not None:
        mask &= df["store_id"].to_numpy() == store_id
    if item_id is not None:
        mask &= df["item_id"].to_numpy() == item_id
    idxs = np.flatnonzero(mask)
    if idxs.size == 0:
        raise APIError(404, "sku_not_found", f"SKU ({store_id}, {item_id}) not found in uploaded dataset.")
    return int(idxs[0])


def _residual_pool_from_panel(panel: CustomPanel, end_t: int | None = None) -> CumulativeResidualPool:
    """Build strictly historical residual pool using ONLY observations < end_t (no future leakage!)."""
    t_cut = panel.sales_wide.shape[1] if end_t is None else max(1, min(end_t, panel.sales_wide.shape[1]))
    win = min(t_cut, 56)
    y_hist = panel.sales_wide[:, t_cut - win : t_cut]
    act = panel.active_wide[:, t_cut - win : t_cut]
    denom = np.maximum(np.sum(act, axis=1, keepdims=True), 1)
    base_mean = np.sum(np.where(act, y_hist, 0.0), axis=1, keepdims=True) / denom
    # Zero residual on inactive/missing calendar dates (never fabricate fake errors!)
    y_clean = np.where(act, y_hist, base_mean)
    yhat_hist = np.repeat(base_mean, win, axis=1)
    return CumulativeResidualPool(
        y_clean,
        yhat_hist,
        store_ids=panel.meta_df["store_id"].to_numpy().astype(str),
        regimes=np.full(len(panel.meta_df), "Custom", dtype=str),
    )


def _assumptions_note(has_price: bool) -> str:
    price_note = (
        "Retail prices from uploaded dataset converted to unit cost via assumed_gross_margin."
        if has_price
        else "No price column present; using configurable default_retail_price proxy."
    )
    return (
        f"Simulated under explicit assumptions ({price_note}). "
        "Uploaded datasets do not provide confirmed stockouts, lead times, or wholesale costs."
    )


def _forecast_provider_dict(
    fut: np.ndarray,
    panel: CustomPanel,
    eval_start_t: int,
) -> dict[str, Any]:
    def _model_prov(t: int, h: int) -> np.ndarray:
        _ = t
        if h <= fut.shape[1]:
            return fut[:, :h]
        reps = int(np.ceil(h / max(fut.shape[1], 1)))
        return np.tile(fut[:, -min(7, fut.shape[1]) :], (1, reps))[:, :h]

    def _sn7_prov(t: int, h: int) -> np.ndarray:
        cut = max(1, eval_start_t + t)
        tail = panel.sales_wide[:, max(0, cut - 7) : cut]
        if tail.shape[1] < 7:
            tail = np.pad(tail, ((0, 0), (7 - tail.shape[1], 0)), mode="edge")
        return np.tile(tail, (1, int(np.ceil(h / 7))))[:, :h]

    def _ma28_prov(t: int, h: int) -> np.ndarray:
        cut = max(1, eval_start_t + t)
        tail = panel.sales_wide[:, max(0, cut - 28) : cut]
        m = np.mean(tail, axis=1, keepdims=True)
        return np.repeat(m, h, axis=1)

    return {
        "lgbm": _model_prov,
        "seasonal_naive_7": _sn7_prov,
        "snaive7": _sn7_prov,
        "moving_average_28": _ma28_prov,
        "ma28": _ma28_prov,
        "tsb": _ma28_prov,
    }


def recommend_sku_order(
    parquet_path: Path,
    models_dir: Path,
    req: SkuRecommendRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    panel = load_custom_panel(parquet_path, default_price=req.params.default_retail_price)
    idx = _resolve_sku_idx(panel, req.store_id, req.item_id)
    inv_params = _to_policy_params(req.params)
    p_days = compute_protection_days(inv_params.lead_time_days, inv_params.review_period_days)
    fut, model_used, fallback_used = load_or_fallback_forecast(
        panel, models_dir, req.model_name, horizon_days=max(p_days, 14)
    )
    pool = _residual_pool_from_panel(panel)
    yhat_cum_all = np.sum(fut[:, :p_days], axis=1)
    samples_all = pool.sample_protection_demand(yhat_cum_all, p_days, n_paths=1000, seed=42)
    sku_samples = samples_all[idx]

    inv_pos = float(req.current_inventory + req.outstanding_orders)
    plan = compute_sku_protection_plan(
        demand_samples=sku_samples,
        inventory_position=inv_pos,
        target_cycle_sl=inv_params.target_service_level,
        target_fill_rate=req.params.target_fill_rate,
        min_order_qty=inv_params.min_order_qty,
        case_pack_size=inv_params.case_pack_size,
    )
    rec_pre_cap = float(plan["recommended_order_qty"])
    rec_post_cap = float(
        apply_order_constraints(
            np.array([rec_pre_cap]),
            np.array([req.current_inventory]),
            np.array([req.outstanding_orders]),
            np.array([0.0]),
            inv_params,
        )[0]
    )
    cap_clamped = abs(rec_post_cap - rec_pre_cap) > 1e-9
    end_pos = inv_pos + rec_post_cap
    plan["recommended_order_qty"] = round(rec_post_cap, 4)
    plan["capacity_clamped"] = cap_clamped
    plan["shortage_prob_after_order_pre_cap"] = plan["shortage_prob_after_order"]
    plan["expected_shortage_after_order_pre_cap"] = plan["expected_shortage_after_order"]
    plan["shortage_prob_after_order"] = round(float(np.mean(sku_samples > end_pos + 1e-9)), 4)
    plan["expected_shortage_after_order"] = round(float(np.mean(np.maximum(sku_samples - end_pos, 0.0))), 4)

    row = panel.meta_df.iloc[idx]
    price = float(row["origin_price"])
    return {
        "dataset_scope": "custom_upload",
        "store_id": str(row["store_id"]),
        "item_id": str(row["item_id"]),
        "category": str(row["category"]),
        "model_used": model_used,
        "fallback_used": fallback_used,
        "protection_days": p_days,
        "retail_price_used": round(price, 2),
        "plan": plan,
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }


def simulate_custom_inventory(
    parquet_path: Path,
    models_dir: Path,
    req: CustomSimulateRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    """Strictly causal historical inventory simulation (Review 016 B2).

    ALL origin stats (mean, std, prices, residual pool) are fit strictly on `t < start_t`.
    Forecast providers consume strictly history `< start_t + t` (never future-refit full-history models!).
    """
    panel = load_custom_panel(parquet_path, default_price=req.params.default_retail_price)
    n_skus, t_len = panel.sales_wide.shape
    eval_days = min(req.eval_days, max(t_len - 7, 7))
    if t_len <= eval_days:
        raise APIError(400, "insufficient_history", f"Need > {eval_days} days of history; dataset has {t_len}.")
    start_t = t_len - eval_days
    y_eval = panel.sales_wide[:, start_t:t_len]
    missing_eval_cells = int(np.sum(~panel.active_wide[:, start_t:t_len]))

    prices = _origin_prices_at(panel, start_t, req.params.default_retail_price)
    h_mean, h_std = _hist_stats(panel, end_t=start_t)
    pool = _residual_pool_from_panel(panel, end_t=start_t)
    inv_params = _to_policy_params(req.params, warm_up_days=0, init_dos=req.initial_days_of_supply)

    def _causal_sn7(t: int, h: int) -> np.ndarray:
        cut = max(1, start_t + t)
        tail = panel.sales_wide[:, max(0, cut - 7) : cut]
        if tail.shape[1] < 7:
            tail = np.pad(tail, ((0, 0), (7 - tail.shape[1], 0)), mode="edge")
        return np.tile(tail, (1, int(np.ceil(h / 7))))[:, :h]

    def _causal_ma28(t: int, h: int) -> np.ndarray:
        cut = max(1, start_t + t)
        s_w = panel.sales_wide[:, max(0, cut - 28) : cut]
        a_w = panel.active_wide[:, max(0, cut - 28) : cut]
        den = np.maximum(np.sum(a_w, axis=1, keepdims=True), 1)
        m = np.sum(np.where(a_w, s_w, 0.0), axis=1, keepdims=True) / den
        return np.repeat(m, h, axis=1)

    model_used = "moving_average_28_causal"
    fallback_used = True
    primary_prov = _causal_ma28
    if req.model_name:
        import json as _json

        vp = (models_dir / f"val_pred_{req.model_name}.npy").resolve()
        vm = (models_dir / f"val_pred_{req.model_name}_meta.json").resolve()
        try:
            vp.relative_to(models_dir.resolve())
            vm.relative_to(models_dir.resolve())
            if vp.exists() and vm.exists():
                meta_v = _json.loads(vm.read_text(encoding="utf-8"))
                if not isinstance(meta_v, dict):
                    raise ValueError("Validation metadata must be a JSON object.")
                origin_ok = start_t == 0 or meta_v.get("origin_date") == panel.dates[start_t - 1]
                dates_match = (
                    origin_ok
                    and meta_v.get("eval_start_date") == panel.dates[start_t]
                    and meta_v.get("eval_end_date") == panel.dates[t_len - 1]
                    and int(meta_v.get("eval_days")) == eval_days
                    and int(meta_v.get("n_skus")) == n_skus
                )
                arr = np.load(vp, allow_pickle=False).astype(np.float64)
                if dates_match and arr.shape == (n_skus, eval_days) and np.all(np.isfinite(arr)):
                    def _oof_prov(t: int, h: int, _arr=arr) -> np.ndarray:
                        if t + h <= _arr.shape[1]:
                            return np.maximum(_arr[:, t : t + h], 0.0)
                        rem = _arr[:, t:] if t < _arr.shape[1] else _arr[:, -1:]
                        need = h - rem.shape[1]
                        pad = np.repeat(rem[:, -1:], need, axis=1)
                        return np.maximum(np.concatenate([rem, pad], axis=1), 0.0)
                    primary_prov = _oof_prov
                    model_used = f"{req.model_name}_oof_val"
                    fallback_used = False
        except (ValueError, TypeError, AttributeError, OSError, EOFError):
            pass

    provs = {
        "lgbm": primary_prov,
        "seasonal_naive_7": _causal_sn7,
        "snaive7": _causal_sn7,
        "moving_average_28": _causal_ma28,
        "ma28": _causal_ma28,
        "tsb": _causal_ma28,
    }

    def _emp_ss(t: int, p_days: int, sl: float) -> np.ndarray:
        yh_cum = np.sum(primary_prov(t, p_days), axis=1)
        return pool.empirical_safety_stock_quantile(p_days, sl, yhat_cum_current=yh_cum)

    policies_out: dict[str, Any] = {}
    for pname in ("seasonal_naive_7", "lgbm_forecast_driven", "lgbm_uncertainty_aware", "ss_policy"):
        res = run_policy_backtest(
            policy_name=pname,
            demand=y_eval,
            retail_prices=prices,
            params=inv_params,
            hist_daily_mean=h_mean,
            hist_daily_std=h_std,
            forecast_providers=provs,
            cum_error_quantile_fn=_emp_ss,
            decision_cfg=PolicyDecisionConfig(policy_name=pname),
            assert_conservation=True,
        )
        policies_out[pname] = res["metrics"]

    return {
        "dataset_scope": "custom_upload",
        "n_skus": n_skus,
        "eval_days": eval_days,
        "eval_origin_index": start_t,
        "missing_calendar_cells_in_eval": missing_eval_cells,
        "model_used": model_used,
        "fallback_used": fallback_used,
        "policies": policies_out,
        "causality_note": (
            "Origin prices, demand mean/std, residual pool, and forecasts use strictly data prior to evaluation origin "
            "(rolling causal providers at each review step t)."
        ),
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }


def run_custom_monte_carlo(
    parquet_path: Path,
    models_dir: Path,
    req: CustomMonteCarloRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    panel = load_custom_panel(parquet_path, default_price=req.params.default_retail_price)
    idx = _resolve_sku_idx(panel, req.store_id, req.item_id)
    inv_params = _to_policy_params(req.params)
    max_lt = max(0, req.params.lead_time_days + req.lead_time_delta_days + (3 if req.variable_delay else 0))
    p_days = compute_protection_days(max_lt, req.params.review_period_days)
    if p_days > 28:
        raise APIError(422, "horizon_exceeded", f"Max protection period P={p_days} exceeds 28-day horizon.")

    fut, model_used, fallback_used = load_or_fallback_forecast(panel, models_dir, req.model_name, horizon_days=28)
    full_pool = _residual_pool_from_panel(panel)
    # Build 1-SKU pool matching the selected SKU cleanly
    sub_pool = CumulativeResidualPool(
        full_pool.resid_daily[idx : idx + 1] + full_pool.yhat_daily[idx : idx + 1],
        full_pool.yhat_daily[idx : idx + 1],
        store_ids=[str(panel.meta_df.iloc[idx]["store_id"])],
        regimes=["Custom"],
    )
    h_mean, h_std = _hist_stats(panel)
    row_fut = fut[idx : idx + 1, :28]
    price_arr = np.array([float(panel.meta_df.iloc[idx]["origin_price"])], dtype=np.float64)
    provs = {
        "lgbm": lambda t, h: row_fut[:, :h] if h <= row_fut.shape[1] else np.tile(row_fut[:, -7:], (1, int(np.ceil(h / 7))))[:, :h],
        "seasonal_naive_7": lambda t, h: row_fut[:, :h] if h <= row_fut.shape[1] else np.tile(row_fut[:, -7:], (1, int(np.ceil(h / 7))))[:, :h],
        "snaive7": lambda t, h: row_fut[:, :h] if h <= row_fut.shape[1] else np.tile(row_fut[:, -7:], (1, int(np.ceil(h / 7))))[:, :h],
        "moving_average_28": lambda t, h: np.repeat(np.array([[h_mean[idx]]]), h, axis=1),
        "ma28": lambda t, h: np.repeat(np.array([[h_mean[idx]]]), h, axis=1),
    }

    scen = StressScenario(
        name="custom_api_scenario",
        description="Custom API scenario with configured multipliers and lead time.",
        demand_multiplier=req.demand_multiplier,
        lead_time_delta_days=req.lead_time_delta_days,
        variable_delay_probs=((0, 0.5), (1, 0.25), (2, 0.15), (3, 0.10)) if req.variable_delay else None,
        holding_cost_multiplier=req.holding_cost_multiplier,
        shortage_penalty_multiplier=req.shortage_penalty_multiplier,
        synthetic_stress=(req.demand_multiplier != 1.0 or req.lead_time_delta_days != 0 or req.variable_delay),
    )

    mc = run_mc_policy_comparison(
        policies=("seasonal_naive_7", "lgbm_forecast_driven", "ss_policy"),
        yhat_daily=row_fut,
        retail_prices=price_arr,
        base_params=inv_params,
        hist_daily_mean=np.array([h_mean[idx]]),
        hist_daily_std=np.array([h_std[idx]]),
        pool=sub_pool,
        forecast_providers=provs,
        n_paths=req.n_paths,
        batch_size=min(50, req.n_paths),
        seed=req.seed,
        scenario=scen,
        initial_on_hand=np.array([req.current_inventory]),
        record_fan_sku_idx=0,
        reference_policy="ss_policy",
    )
    return {
        "dataset_scope": "custom_upload",
        "store_id": str(panel.meta_df.iloc[idx]["store_id"]),
        "item_id": str(panel.meta_df.iloc[idx]["item_id"]),
        "model_used": model_used,
        "fallback_used": fallback_used,
        "monte_carlo": mc,
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }


def run_custom_optimization(
    parquet_path: Path,
    models_dir: Path,
    req: CustomOptimizeRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    panel = load_custom_panel(parquet_path, default_price=req.params.default_retail_price)
    n_use = min(len(panel.meta_df), req.max_skus)
    inv_params = _to_policy_params(req.params)
    p_days = compute_protection_days(inv_params.lead_time_days, inv_params.review_period_days)
    fut, model_used, fallback_used = load_or_fallback_forecast(
        panel, models_dir, req.model_name, horizon_days=max(p_days, 14)
    )
    pool = _residual_pool_from_panel(panel)
    h_mean, _ = _hist_stats(panel)

    sub_prices = panel.meta_df["origin_price"].to_numpy(dtype=np.float64)[:n_use]
    sub_cats = panel.meta_df["category"].astype(str).tolist()[:n_use]
    opening = np.round(h_mean[:n_use] * req.initial_days_of_supply)
    yhat_cum_all = np.sum(fut[:, :p_days], axis=1)
    samples = pool.sample_protection_demand(yhat_cum_all, p_days, n_paths=150, seed=42)[:n_use]

    grid = build_candidate_grid(
        demand_samples=samples,
        inventory_positions=opening,
        on_hand_plus_order=opening,
        retail_prices=sub_prices,
        params=inv_params,
        categories=sub_cats,
        max_candidates_per_sku=10,
    )
    min_fill = (req.min_fill_rate_pct / 100.0) if req.min_fill_rate_pct is not None else None
    cmp_res = compare_allocation_methods(
        grid=grid,
        budget=req.budget,
        total_capacity=req.total_capacity,
        min_portfolio_fill_rate=min_fill,
        time_limit_sec=10.0,
        mip_rel_gap=0.005,
        include_tradeoff_curve=True,
    )
    unit_costs = derive_sku_costs(sub_prices, inv_params).unit_cost
    milp_sol = cmp_res["methods"].get("milp_highs", {})
    chosen_q = milp_sol.get("selected_quantities")
    if chosen_q is None or len(chosen_q) != n_use:
        chosen_q_list = [0.0] * n_use
    else:
        chosen_q_list = [float(x) for x in chosen_q]
    # Strip raw NumPy arrays from JSON-serializable response payload
    clean_methods = {
        k: {fk: (fv.tolist() if isinstance(fv, np.ndarray) else fv) for fk, fv in v.items()}
        for k, v in cmp_res["methods"].items()
    }
    cmp_clean = {**cmp_res, "methods": clean_methods}
    recs = [
        {
            "store_id": str(panel.meta_df.iloc[i]["store_id"]),
            "item_id": str(panel.meta_df.iloc[i]["item_id"]),
            "category": sub_cats[i],
            "opening_inventory": float(opening[i]),
            "expected_demand_p": round(float(grid.expected_demands[i]), 2),
            "order_qty": chosen_q_list[i],
            "estimated_spend": round(chosen_q_list[i] * float(unit_costs[i]), 2),
        }
        for i in range(n_use)
    ]

    return {
        "dataset_scope": "custom_upload",
        "n_skus": n_use,
        "model_used": model_used,
        "fallback_used": fallback_used,
        "protection_days": p_days,
        "optimization": cmp_clean,
        "recommendations": recs,
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }
