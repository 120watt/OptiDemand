"""Phase 7C: Inventory recommendations, simulation, MC & MILP optimization on custom datasets.

Strictly reuses existing engines under `src/optidemand/inventory/` with ZERO M5 hardcoding.
Phase 7G fixes:
  - Uses exact `raw_results['milp_highs']['selected_q']` (previously wrong key `selected_quantities`).
  - Never emits actionable recommendations when optimization is infeasible / lacks valid incumbent.
  - Independently verifies every returned allocation against budget, capacity, fill, MOQ & case-pack.
  - Propagates honest forecast horizon metadata, `strict_model`, `strict_horizon`, and aligned eval windows.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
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
    _masked_active_weekday_tail,
    load_custom_panel,
    load_forecast_with_metadata,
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


LEADING_SKU_RULE = "highest_observed_volume_tiebreak_store_item"


def _observed_totals(panel: CustomPanel, end_t: int | None = None) -> np.ndarray:
    """Total genuinely observed sales strictly prior to `end_t` (zero future leakage!)."""
    cut = panel.sales_wide.shape[1] if end_t is None else max(0, min(end_t, panel.sales_wide.shape[1]))
    if cut == 0:
        return np.zeros(panel.sales_wide.shape[0], dtype=np.float64)
    return np.sum(np.where(panel.active_wide[:, :cut], panel.sales_wide[:, :cut], 0.0), axis=1)


def _rank_indices_by_volume(panel: CustomPanel, indices: np.ndarray, end_t: int | None = None) -> np.ndarray:
    """Sort SKU indices by (-observed_total_volume, store_id ASC, item_id ASC)."""
    totals = _observed_totals(panel, end_t=end_t)
    stores = panel.meta_df["store_id"].astype(str).to_numpy()
    items = panel.meta_df["item_id"].astype(str).to_numpy()
    ordered = sorted(
        (int(i) for i in indices),
        key=lambda i: (-float(totals[i]), str(stores[i]), str(items[i])),
    )
    return np.asarray(ordered, dtype=np.int64)


def _resolve_sku_idx(
    panel: CustomPanel,
    store_id: str | None,
    item_id: str | None,
    *,
    end_t: int | None = None,
) -> tuple[int, str]:
    """Resolve store/SKU deterministically.

    - Both provided: exact match (404 if absent).
    - Either or both omitted: highest total observed volume within the matching slice
      (strictly <= `end_t`), deterministic tie-break `(store_id ASC, item_id ASC)`.
    """
    df = panel.meta_df
    mask = np.ones(len(df), dtype=bool)
    if store_id is not None:
        mask &= df["store_id"].to_numpy() == store_id
    if item_id is not None:
        mask &= df["item_id"].to_numpy() == item_id
    idxs = np.flatnonzero(mask)
    if idxs.size == 0:
        raise APIError(404, "sku_not_found", f"SKU ({store_id}, {item_id}) not found in uploaded dataset.")
    if store_id is not None and item_id is not None:
        return int(idxs[0]), "explicit_selection"
    ranked = _rank_indices_by_volume(panel, idxs, end_t=end_t)
    return int(ranked[0]), LEADING_SKU_RULE


def _residual_pool_from_panel(panel: CustomPanel, end_t: int | None = None) -> CumulativeResidualPool:
    """Build strictly historical residual pool using ONLY observations < end_t (no future leakage!)."""
    t_cut = panel.sales_wide.shape[1] if end_t is None else max(1, min(end_t, panel.sales_wide.shape[1]))
    win = min(t_cut, 56)
    y_hist = panel.sales_wide[:, t_cut - win : t_cut]
    act = panel.active_wide[:, t_cut - win : t_cut]
    denom = np.maximum(np.sum(act, axis=1, keepdims=True), 1)
    base_mean = np.sum(np.where(act, y_hist, 0.0), axis=1, keepdims=True) / denom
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
        else "No valid price column present; using configurable default_retail_price proxy."
    )
    return (
        f"Simulated under explicit assumptions ({price_note}). "
        "Uploaded datasets do not provide confirmed stockouts, lead times, or wholesale costs."
    )


def _list_supported_eval_windows(models_dir: Path, panel: CustomPanel) -> list[dict[str, Any]]:
    """List valid saved validation-prediction windows matching this dataset's SKU count and tail dates."""
    if not models_dir.exists():
        return []
    n_skus = len(panel.meta_df)
    end_date = panel.dates[-1] if panel.dates else None
    out: list[dict[str, Any]] = []
    for meta_file in sorted(models_dir.glob("val_pred_*_meta.json")):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                continue
            mname = str(meta.get("model_name") or meta_file.stem.removeprefix("val_pred_").removesuffix("_meta"))
            if int(meta.get("n_skus", -1)) == n_skus and meta.get("eval_end_date") == end_date:
                out.append({
                    "model_name": mname,
                    "origin_date": meta.get("origin_date"),
                    "eval_start_date": meta.get("eval_start_date"),
                    "eval_end_date": meta.get("eval_end_date"),
                    "eval_days": int(meta.get("eval_days", 0)),
                })
        except (ValueError, TypeError, OSError):
            continue
    return out


def _verify_allocation(
    *,
    chosen_q: np.ndarray,
    chosen_k: list[int] | None,
    grid: Any,
    unit_costs: np.ndarray,
    budget: float,
    total_capacity: float | None,
    min_fill_rate: float | None,
    params: CustomInventoryParams,
) -> tuple[bool, list[str]]:
    """Independent post-solver feasibility verification of every returned order plan.

    Strictly verifies candidate indices, quantity-to-candidate consistency, budget,
    portfolio & per-SKU capacity, MOQ, case-pack, and minimum portfolio fill rate.
    """
    errs: list[str] = []
    if len(chosen_q) != grid.n_skus:
        return False, ["allocation_length_mismatch"]
    if not np.all(np.isfinite(chosen_q)) or np.any(chosen_q < -1e-9):
        return False, ["negative_or_nonfinite_quantity"]
    if chosen_k is None or len(chosen_k) != grid.n_skus:
        return False, ["missing_or_mismatched_candidate_indices"]

    for i in range(grid.n_skus):
        ki = chosen_k[i]
        if isinstance(ki, bool) or not isinstance(ki, (int, np.integer)):
            return False, [f"sku_{i}_invalid_candidate_index_type"]
        ki_int = int(ki)
        q_opts = grid.quantities[i]
        if ki_int < 0 or ki_int >= len(q_opts):
            return False, [f"sku_{i}_candidate_index_out_of_range"]
        if abs(float(chosen_q[i]) - float(q_opts[ki_int])) > 1e-6:
            errs.append(f"sku_{i}_quantity_candidate_mismatch")

    total_spend = float(np.sum(np.maximum(chosen_q, 0.0) * unit_costs))
    if total_spend > float(budget) + 1e-6:
        errs.append(f"spend_exceeds_budget ({total_spend:.2f} > {float(budget):.2f})")

    if total_capacity is not None:
        total_units = float(np.sum(grid.on_hand_plus_order) + np.sum(chosen_q))
        if total_units > float(total_capacity) + 1e-6:
            errs.append(f"units_exceed_capacity ({total_units:.2f} > {float(total_capacity):.2f})")

    for i in range(grid.n_skus):
        qi = float(chosen_q[i])
        if qi > 1e-9:
            if params.min_order_qty > 0 and qi + 1e-6 < params.min_order_qty:
                errs.append(f"sku_{i}_below_moq")
            if params.case_pack_size > 1:
                rem = abs(qi / params.case_pack_size - round(qi / params.case_pack_size))
                if rem > 1e-6:
                    errs.append(f"sku_{i}_violates_case_pack")
        if params.max_storage_capacity is not None:
            if float(grid.on_hand_plus_order[i]) + qi > params.max_storage_capacity + 1e-6:
                errs.append(f"sku_{i}_exceeds_max_storage_capacity")

    if min_fill_rate is not None:
        tot_d = float(np.sum(grid.expected_demands))
        if tot_d > 0.0:
            tot_short = float(sum(grid.expected_shortages[i][int(chosen_k[i])] for i in range(grid.n_skus)))
            fill_actual = max(0.0, 1.0 - tot_short / tot_d)
            if fill_actual + 1e-6 < min_fill_rate:
                errs.append(f"fill_below_minimum ({fill_actual * 100:.2f}% < {min_fill_rate * 100:.2f}%)")
    return len(errs) == 0, errs


def recommend_sku_order(
    parquet_path: Path,
    models_dir: Path,
    req: SkuRecommendRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    panel = load_custom_panel(parquet_path, default_price=req.params.default_retail_price)
    idx, selection_rule = _resolve_sku_idx(panel, req.store_id, req.item_id)
    inv_params = _to_policy_params(req.params)
    p_days = compute_protection_days(inv_params.lead_time_days, inv_params.review_period_days)
    fc_res = load_forecast_with_metadata(
        panel,
        models_dir,
        req.model_name,
        horizon_days=max(p_days, 14),
        strict_model=req.strict_model,
        strict_horizon=req.strict_horizon,
    )
    pool = _residual_pool_from_panel(panel)
    yhat_cum_all = np.sum(fc_res.preds[:, :p_days], axis=1)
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
    # Compute transparent backend-derived intermediate constraint steps (pure Python math)
    raw_target = float(plan.get("target_order_up_to", plan.get("order_up_to", 0.0)))
    raw_prelim = max(0.0, raw_target - inv_pos)
    after_moq = float(
        apply_order_constraints(
            np.array([raw_prelim]),
            np.array([req.current_inventory]),
            np.array([req.outstanding_orders]),
            np.array([0.0]),
            InventoryPolicyParams(**{**inv_params.__dict__, "case_pack_size": 1, "max_storage_capacity": None}),
        )[0]
    )
    after_pack = float(
        apply_order_constraints(
            np.array([raw_prelim]),
            np.array([req.current_inventory]),
            np.array([req.outstanding_orders]),
            np.array([0.0]),
            InventoryPolicyParams(**{**inv_params.__dict__, "max_storage_capacity": None}),
        )[0]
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
    row = panel.meta_df.iloc[idx]
    price = float(row["origin_price"])
    unit_cost = float(derive_sku_costs(np.array([price]), inv_params).unit_cost[0])
    binding_parts: list[str] = []
    if cap_clamped:
        binding_parts.append("max_storage_capacity")
    if after_moq > raw_prelim + 1e-9:
        binding_parts.append("min_order_qty")
    if abs(after_pack - after_moq) > 1e-9:
        binding_parts.append("case_pack_size")
    if not binding_parts:
        binding_parts.append("service_target" if rec_post_cap > 0 else "adequate_inventory_position")

    plan["recommended_order_qty"] = round(rec_post_cap, 4)
    plan["capacity_clamped"] = cap_clamped
    plan["shortage_prob_after_order_pre_cap"] = plan["shortage_prob_after_order"]
    plan["expected_shortage_after_order_pre_cap"] = plan["expected_shortage_after_order"]
    plan["shortage_prob_after_order"] = round(float(np.mean(sku_samples > end_pos + 1e-9)), 4)
    plan["expected_shortage_after_order"] = round(float(np.mean(np.maximum(sku_samples - end_pos, 0.0))), 4)
    plan["estimated_unit_cost"] = round(unit_cost, 4)
    plan["estimated_procurement_spend"] = round(rec_post_cap * unit_cost, 2)
    plan["calculation_steps"] = {
        "expected_protection_demand": round(float(plan.get("expected_protection_demand", 0.0)), 4),
        "safety_stock": round(float(plan.get("safety_stock", 0.0)), 4),
        "target_order_up_to": round(raw_target, 4),
        "inventory_position": round(inv_pos, 4),
        "preliminary_order_qty": round(raw_prelim, 4),
        "after_moq_qty": round(after_moq, 4),
        "after_case_pack_qty": round(after_pack, 4),
        "after_capacity_qty": round(rec_post_cap, 4),
        "recommended_order_qty": round(rec_post_cap, 4),
        "binding_constraints": binding_parts,
        "estimated_unit_cost": round(unit_cost, 4),
        "estimated_procurement_spend": round(rec_post_cap * unit_cost, 2),
        "observed_total_volume": round(float(_observed_totals(panel)[idx]), 2),
    }

    return {
        "dataset_scope": "custom_upload",
        "store_id": str(row["store_id"]),
        "item_id": str(row["item_id"]),
        "category": str(row["category"]),
        "selection_rule": selection_rule,
        "model_used": fc_res.model_used,
        "fallback_used": fc_res.fallback_used,
        "forecast_metadata": fc_res.as_meta(),
        "protection_days": p_days,
        "retail_price_used": round(price, 2),
        "calculated_at": datetime.now(UTC).isoformat(),
        "plan": plan,
        "effective_config": req.model_dump(mode="json"),
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }


def simulate_custom_inventory(
    parquet_path: Path,
    models_dir: Path,
    req: CustomSimulateRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    """Strictly causal historical inventory simulation (Review 016 B2 / Phase 7G consistency).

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
    origin_date = panel.dates[start_t - 1]
    eval_start_date = panel.dates[start_t]
    eval_end_date = panel.dates[t_len - 1]
    supported_windows = _list_supported_eval_windows(models_dir, panel)

    prices = _origin_prices_at(panel, start_t, req.params.default_retail_price)
    h_mean, h_std = _hist_stats(panel, end_t=start_t)
    pool = _residual_pool_from_panel(panel, end_t=start_t)
    inv_params = _to_policy_params(req.params, warm_up_days=0, init_dos=req.initial_days_of_supply)

    def _causal_sn7(t: int, h: int) -> np.ndarray:
        cut = max(1, start_t + t)
        return _masked_active_weekday_tail(panel.sales_wide[:, :cut], panel.active_wide[:, :cut], h)

    def _causal_ma28(t: int, h: int) -> np.ndarray:
        cut = max(1, start_t + t)
        s_w = panel.sales_wide[:, max(0, cut - 28) : cut]
        a_w = panel.active_wide[:, max(0, cut - 28) : cut]
        den = np.maximum(np.sum(a_w, axis=1, keepdims=True), 1)
        m = np.sum(np.where(a_w, s_w, 0.0), axis=1, keepdims=True) / den
        return np.repeat(m, h, axis=1)

    model_used = "moving_average_28_causal"
    fallback_used = True
    fallback_reason: str | None = (
        "No model_name requested; using causal moving_average_28_causal baseline."
        if not req.model_name
        else f"No date-aligned validation predictions found for '{req.model_name}' over {eval_start_date}..{eval_end_date} ({eval_days}d)."
    )
    primary_prov = _causal_ma28

    oof_pad_state = {"padded": False, "max_padded_days": 0}
    if req.model_name:
        vp = (models_dir / f"val_pred_{req.model_name}.npy").resolve()
        vm = (models_dir / f"val_pred_{req.model_name}_meta.json").resolve()
        try:
            vp.relative_to(models_dir.resolve())
            vm.relative_to(models_dir.resolve())
            if vp.exists() and vm.exists():
                meta_v = json.loads(vm.read_text(encoding="utf-8"))
                if not isinstance(meta_v, dict):
                    raise ValueError("Validation metadata must be a JSON object.")
                origin_ok = start_t == 0 or meta_v.get("origin_date") == origin_date
                dates_match = (
                    origin_ok
                    and meta_v.get("eval_start_date") == eval_start_date
                    and meta_v.get("eval_end_date") == eval_end_date
                    and int(meta_v.get("eval_days")) == eval_days
                    and int(meta_v.get("n_skus")) == n_skus
                )
                if not dates_match:
                    fallback_reason = (
                        f"Saved validation window for '{req.model_name}' "
                        f"({meta_v.get('eval_start_date')}..{meta_v.get('eval_end_date')}, {meta_v.get('eval_days')}d) "
                        f"does not match requested window ({eval_start_date}..{eval_end_date}, {eval_days}d)."
                    )
                else:
                    arr = np.load(vp, allow_pickle=False).astype(np.float64)
                    if arr.shape == (n_skus, eval_days) and np.all(np.isfinite(arr)):
                        def _oof_prov(t: int, h: int, _arr=arr, _ps=oof_pad_state) -> np.ndarray:
                            if t + h <= _arr.shape[1]:
                                return np.maximum(_arr[:, t : t + h], 0.0)
                            rem = _arr[:, t:] if t < _arr.shape[1] else _arr[:, -1:]
                            need = h - rem.shape[1]
                            _ps["padded"] = True
                            _ps["max_padded_days"] = max(_ps["max_padded_days"], int(need))
                            pad = np.repeat(rem[:, -1:], need, axis=1)
                            return np.maximum(np.concatenate([rem, pad], axis=1), 0.0)
                        primary_prov = _oof_prov
                        model_used = f"{req.model_name}_oof_val"
                        fallback_used = False
                        fallback_reason = None
                    else:
                        fallback_reason = f"Validation array shape/finiteness mismatch for '{req.model_name}'."
        except (ValueError, TypeError, AttributeError, OSError, EOFError):
            fallback_reason = f"Validation metadata or array unreadable for '{req.model_name}'."

    if req.strict_model and fallback_used:
        raise APIError(
            422,
            "model_window_unavailable",
            fallback_reason or "Requested model validation window is unavailable.",
            {
                "model_requested": req.model_name,
                "requested_eval_days": eval_days,
                "requested_window": f"{eval_start_date}..{eval_end_date}",
                "supported_evaluation_windows": supported_windows,
                "suggestion": "Retrain with matching validation_days & horizon_days, or pass strict_model=false.",
            },
        )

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
        "prediction_origin": origin_date,
        "eval_start_date": eval_start_date,
        "eval_end_date": eval_end_date,
        "missing_calendar_cells_in_eval": missing_eval_cells,
        "model_requested": req.model_name,
        "model_used": model_used,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "prediction_boundary_padded": bool(oof_pad_state["padded"]),
        "prediction_boundary_max_padded_days": int(oof_pad_state["max_padded_days"]),
        "prediction_boundary_extension_method": "repeat_final_day" if oof_pad_state["padded"] else "none",
        "prediction_boundary_note": (
            f"Protection period P exceeded remaining saved validation days near the evaluation boundary; "
            f"up to {oof_pad_state['max_padded_days']} day(s) repeated the final validation prediction."
            if oof_pad_state["padded"]
            else None
        ),
        "supported_evaluation_windows": supported_windows,
        "policies": policies_out,
        "effective_config": req.model_dump(mode="json"),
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
    idx, selection_rule = _resolve_sku_idx(panel, req.store_id, req.item_id)
    inv_params = _to_policy_params(req.params)
    max_lt = max(0, req.params.lead_time_days + req.lead_time_delta_days + (3 if req.variable_delay else 0))
    p_days = compute_protection_days(max_lt, req.params.review_period_days)
    if p_days > 28:
        raise APIError(422, "horizon_exceeded", f"Max protection period P={p_days} exceeds 28-day horizon.")

    fc_res = load_forecast_with_metadata(
        panel,
        models_dir,
        req.model_name,
        horizon_days=max(p_days, 14),
        strict_model=req.strict_model,
        strict_horizon=req.strict_horizon,
    )
    full_pool = _residual_pool_from_panel(panel)
    sub_pool = CumulativeResidualPool(
        full_pool.resid_daily[idx : idx + 1] + full_pool.yhat_daily[idx : idx + 1],
        full_pool.yhat_daily[idx : idx + 1],
        store_ids=[str(panel.meta_df.iloc[idx]["store_id"])],
        regimes=["Custom"],
    )
    h_mean, h_std = _hist_stats(panel)
    row_fut = fc_res.preds[idx : idx + 1]
    price_arr = np.array([float(panel.meta_df.iloc[idx]["origin_price"])], dtype=np.float64)

    def _mc_sn7(_t: int, h: int) -> np.ndarray:
        return _masked_active_weekday_tail(
            panel.sales_wide[idx : idx + 1], panel.active_wide[idx : idx + 1], h
        )

    provs = {
        "lgbm": lambda _t, h: row_fut[:, :h] if h <= row_fut.shape[1] else np.tile(row_fut[:, -min(7, row_fut.shape[1]) :], (1, int(np.ceil(h / min(7, row_fut.shape[1])))))[:, :h],
        "seasonal_naive_7": _mc_sn7,
        "snaive7": _mc_sn7,
        "moving_average_28": lambda _t, h: np.repeat(np.array([[h_mean[idx]]]), h, axis=1),
        "ma28": lambda _t, h: np.repeat(np.array([[h_mean[idx]]]), h, axis=1),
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
        "selection_rule": selection_rule,
        "model_used": fc_res.model_used,
        "fallback_used": fc_res.fallback_used,
        "forecast_metadata": fc_res.as_meta(),
        "calculated_at": datetime.now(UTC).isoformat(),
        "monte_carlo": mc,
        "effective_config": req.model_dump(mode="json"),
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }


def run_custom_optimization(
    parquet_path: Path,
    models_dir: Path,
    req: CustomOptimizeRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    panel = load_custom_panel(parquet_path, default_price=req.params.default_retail_price)
    all_ranked = _rank_indices_by_volume(panel, np.arange(len(panel.meta_df)))
    n_use = min(len(all_ranked), req.max_skus)
    sel_idx = all_ranked[:n_use]
    inv_params = _to_policy_params(req.params)
    p_days = compute_protection_days(inv_params.lead_time_days, inv_params.review_period_days)
    fc_res = load_forecast_with_metadata(
        panel,
        models_dir,
        req.model_name,
        horizon_days=max(p_days, 14),
        strict_model=req.strict_model,
        strict_horizon=req.strict_horizon,
    )
    pool = _residual_pool_from_panel(panel)
    h_mean, _ = _hist_stats(panel)

    sub_meta = panel.meta_df.iloc[sel_idx].reset_index(drop=True)
    sub_prices = sub_meta["origin_price"].to_numpy(dtype=np.float64)
    sub_cats = sub_meta["category"].astype(str).tolist()
    opening = np.round(h_mean[sel_idx] * req.initial_days_of_supply)
    yhat_cum_all = np.sum(fc_res.preds[:, :p_days], axis=1)
    samples = pool.sample_protection_demand(yhat_cum_all, p_days, n_paths=150, seed=42)[sel_idx]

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
        time_limit_sec=req.time_limit_sec,
        mip_rel_gap=req.mip_rel_gap,
        include_tradeoff_curve=True,
    )
    unit_costs = derive_sku_costs(sub_prices, inv_params).unit_cost

    # Phase 7G CRITICAL FIX: read exact `selected_q` / `selected_k` from `raw_results`, NEVER `methods`!
    raw_milp = cmp_res.get("raw_results", {}).get("milp_highs", {})
    milp_sol = cmp_res["methods"].get("milp_highs", {})
    raw_status = str(milp_sol.get("status", "infeasible"))
    milp_is_feasible = bool(milp_sol.get("is_feasible"))
    raw_q = raw_milp.get("selected_q")
    raw_k = raw_milp.get("selected_k")

    verified_ok = False
    verify_errors: list[str] = []
    chosen_q_list: list[float] = []
    if milp_is_feasible and raw_q is not None:
        q_arr = np.asarray(raw_q, dtype=np.float64)
        verified_ok, verify_errors = _verify_allocation(
            chosen_q=q_arr,
            chosen_k=list(raw_k) if raw_k is not None else None,
            grid=grid,
            unit_costs=unit_costs,
            budget=req.budget,
            total_capacity=req.total_capacity,
            min_fill_rate=min_fill,
            params=req.params,
        )
        if verified_ok:
            chosen_q_list = [round(float(x), 4) for x in q_arr]

    solution_available = bool(milp_is_feasible and verified_ok)
    if solution_available:
        is_zero_order_plan = all(q == 0.0 for q in chosen_q_list)
        if milp_sol.get("is_proven_optimal_on_grid"):
            feasibility_status = "feasible_optimal_on_grid"
        elif "timeout" in raw_status or "time_limit" in raw_status:
            feasibility_status = "feasible_incumbent_timeout"
        else:
            feasibility_status = "feasible_tolerance_on_grid"
        recs = []
        for i in range(n_use):
            q_alloc = chosen_q_list[i]
            max_cand_q = float(max(grid.quantities[i])) if len(grid.quantities[i]) > 0 else q_alloc
            exp_d = float(grid.expected_demands[i])
            req_gap = max(0.0, exp_d - float(opening[i]))
            deferred_qty = max(0.0, req_gap - q_alloc)
            reason = (
                "Adequate opening stock"
                if req_gap <= 1e-6 and q_alloc <= 1e-6
                else "Deferred (budget / constraint trade-off)"
                if q_alloc <= 1e-6 and req_gap > 1e-6
                else "Allocated at max grid candidate"
                if q_alloc >= max_cand_q - 1e-6
                else "Optimal marginal-cost allocation"
            )
            recs.append({
                "store_id": str(sub_meta.iloc[i]["store_id"]),
                "item_id": str(sub_meta.iloc[i]["item_id"]),
                "category": sub_cats[i],
                "opening_inventory": float(opening[i]),
                "expected_demand_p": round(exp_d, 2),
                "unit_cost": round(float(unit_costs[i]), 4),
                "order_qty": q_alloc,
                "deferred_qty": round(deferred_qty, 2),
                "estimated_spend": round(q_alloc * float(unit_costs[i]), 2),
                "allocation_reason": reason,
            })
        actionable_export_allowed = True
    else:
        is_zero_order_plan = False
        if not verified_ok and milp_is_feasible:
            feasibility_status = "verification_failed"
        elif "grid_limited" in raw_status:
            feasibility_status = "grid_limited_infeasible"
        elif "timeout" in raw_status or "time_limit" in raw_status:
            feasibility_status = "timeout_no_incumbent"
        else:
            feasibility_status = "infeasible"
        # NEVER emit fake zero-quantity actionable recommendations when infeasible!
        recs = []
        actionable_export_allowed = False

    # Strip raw NumPy arrays & raw_results from JSON-serializable response payload
    clean_methods = {
        k: {fk: (fv.tolist() if isinstance(fv, np.ndarray) else fv) for fk, fv in v.items()}
        for k, v in cmp_res["methods"].items()
    }
    cmp_clean = {k: v for k, v in cmp_res.items() if k != "raw_results"}
    cmp_clean["methods"] = clean_methods

    inf_diag = cmp_clean.get("infeasibility_diagnostics")
    diagnostics: dict[str, Any] = {
        "solver_status": raw_status,
        "independent_verification_passed": verified_ok if milp_is_feasible else False,
        "verification_errors": verify_errors,
        "violated_constraints": list(milp_sol.get("violated_constraints") or []),
        "reason": milp_sol.get("reason"),
        "zero_procurement_explanation": cmp_clean.get("zero_procurement_explanation"),
    }
    if not solution_available and isinstance(inf_diag, dict):
        diagnostics["infeasibility_class"] = inf_diag.get("infeasibility_class")
        diagnostics["max_attainable_fill_rate_within_limits"] = inf_diag.get("max_attainable_fill_rate_within_limits")
        diagnostics["min_required_budget_for_requested_fill"] = inf_diag.get("min_required_budget_for_requested_fill")
        diagnostics["existing_stock_on_hand_plus_order"] = inf_diag.get("existing_stock_on_hand_plus_order")
        diagnostics["capacity_excess_units"] = inf_diag.get("capacity_excess_units")
        diagnostics["moq_case_pack_notes"] = inf_diag.get("moq_case_pack_notes")

    return {
        "dataset_scope": "custom_upload",
        "n_skus": n_use,
        "model_used": fc_res.model_used,
        "fallback_used": fc_res.fallback_used,
        "forecast_metadata": fc_res.as_meta(),
        "protection_days": p_days,
        "solution_available": solution_available,
        "feasibility_status": feasibility_status,
        "is_zero_order_plan": is_zero_order_plan,
        "actionable_export_allowed": actionable_export_allowed,
        "diagnostics": diagnostics,
        "optimization": cmp_clean,
        "recommendations": recs,
        "effective_config": req.model_dump(mode="json"),
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }
