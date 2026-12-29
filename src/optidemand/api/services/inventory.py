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
    POLICY_IDS,
    ComparisonRequest,
    CustomInventoryParams,
    CustomMonteCarloRequest,
    CustomOptimizeRequest,
    CustomSimulateRequest,
    ScenarioStress,
    SkuRecommendRequest,
)
from optidemand.api.services.analytics import SKU_KEYS, _rank_volume, resolve_sku_idx
from optidemand.api.services.forecasting import (
    ArtifactBundle,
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
    paired_policy_metrics,
    run_mc_policy_comparison,
)
from optidemand.inventory.optimizer import (
    allocation_status,
    build_candidate_grid,
    compare_allocation_methods,
)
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
    cut = (
        panel.sales_wide.shape[1]
        if end_t is None
        else max(1, min(end_t, panel.sales_wide.shape[1]))
    )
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


def _resolve_sku_idx(
    panel: CustomPanel, store_id: str | None, item_id: str | None
) -> tuple[int, str]:
    # load_custom_panel already populated meta_df through canonical_sku_aggregate.
    idx = resolve_sku_idx(panel.meta_df, store_id, item_id)
    return (
        idx,
        "explicit_selection" if store_id is not None and item_id is not None else LEADING_SKU_RULE,
    )


def _forecast(panel, source, req, days):
    bundle = source if isinstance(source, ArtifactBundle) else None
    if req.model_artifact_id and bundle is None:
        raise APIError(
            422, "artifact_not_resolved", "Pinned model requires a verified artifact bundle."
        )
    return load_forecast_with_metadata(
        panel,
        None if bundle else source,
        req.model_name,
        horizon_days=days,
        bundle=bundle,
        strict_model=req.strict_model,
        strict_horizon=req.strict_horizon,
    )


def _residual_disclosure(pool: CumulativeResidualPool, p: int, selected=None) -> dict[str, Any]:
    counts = pool.observed_counts if selected is None else pool.observed_counts[selected]
    return {
        "method": "historical_mean_proxy",
        "history_days": pool.t_oof,
        "minimum_observed_days": int(np.min(counts)),
        "limited_support_skus": int(np.sum(counts - p + 1 < pool.min_own_blocks)),
        "note": (
            "Residuals are deviations from the observed historical mean over up to 56 days. "
            "These are not out-of-fold forecast errors. Historical gaps use resampled observed deviations. "
            "Short histories use pooled donors or resampled days. Constant or single-observation "
            "histories can provide no variation. No observed history gives a zero own residual."
        ),
    }


def _residual_pool_from_panel(
    panel: CustomPanel, end_t: int | None = None, *, rows: np.ndarray | slice = slice(None)
) -> CumulativeResidualPool:
    """Build strictly historical residual pool using ONLY observations < end_t (no future leakage!)."""
    t_cut = (
        panel.sales_wide.shape[1]
        if end_t is None
        else max(1, min(end_t, panel.sales_wide.shape[1]))
    )
    win = min(t_cut, 56)
    y_hist = panel.sales_wide[rows, t_cut - win : t_cut]
    act = panel.active_wide[rows, t_cut - win : t_cut]
    denom = np.maximum(np.sum(act, axis=1, keepdims=True), 1)
    base_mean = np.sum(np.where(act, y_hist, 0.0), axis=1, keepdims=True) / denom
    y_clean = y_hist.copy()
    rng = np.random.default_rng(42)
    for i in np.flatnonzero(~act.all(axis=1)):
        values = y_hist[i, act[i]]
        y_clean[i, ~act[i]] = rng.choice(values, size=int((~act[i]).sum())) if values.size else 0.0
    yhat_hist = np.repeat(base_mean, win, axis=1)
    return CumulativeResidualPool(
        y_clean,
        yhat_hist,
        store_ids=panel.meta_df["store_id"].to_numpy()[rows].astype(str),
        regimes=np.full(len(y_hist), "Custom", dtype=object),
        observed_counts=act.sum(axis=1),
    )


def _protection_samples(
    panel: CustomPanel, preds: np.ndarray, selected: np.ndarray, p: int, n_paths: int
):
    """Keep just the requested series and the donors needed for sparse histories."""
    mask = panel.active_wide[:, -56:]
    counts = mask.sum(axis=1)
    sparse = selected[counts[selected] - p + 1 < 20]
    rows = selected
    if sparse.size:
        stores = panel.meta_df["store_id"].to_numpy()
        eligible = counts >= 2
        local = eligible & np.isin(stores, stores[sparse])
        # Preserve the store -> regime fallback when the local pool is too small.
        blocks = max(1, mask.shape[1] - p + 1)
        keys, sizes = np.unique(stores[local], return_counts=True)
        if len(keys) < len(np.unique(stores[sparse])) or np.any(sizes * blocks < 20):
            local = eligible
        rows = np.union1d(selected, np.flatnonzero(local))
    indices = np.searchsorted(rows, selected) if sparse.size else np.arange(len(rows))
    pool = _residual_pool_from_panel(panel, rows=rows)
    demand = np.sum(preds[rows, :p], axis=1)
    samples = pool.sample_protection_demand(
        demand, p, n_paths=n_paths, seed=42, sku_indices=indices
    )
    return samples, _residual_disclosure(pool, p, indices)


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
            mname = str(
                meta.get("model_name")
                or meta_file.stem.removeprefix("val_pred_").removesuffix("_meta")
            )
            if int(meta.get("n_skus", -1)) == n_skus and meta.get("eval_end_date") == end_date:
                out.append(
                    {
                        "model_name": mname,
                        "origin_date": meta.get("origin_date"),
                        "eval_start_date": meta.get("eval_start_date"),
                        "eval_end_date": meta.get("eval_end_date"),
                        "eval_days": int(meta.get("eval_days", 0)),
                    }
                )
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
            tot_short = float(
                sum(grid.expected_shortages[i][int(chosen_k[i])] for i in range(grid.n_skus))
            )
            fill_actual = max(0.0, 1.0 - tot_short / tot_d)
            if fill_actual + 1e-6 < min_fill_rate:
                errs.append(
                    f"fill_below_minimum ({fill_actual * 100:.2f}% < {min_fill_rate * 100:.2f}%)"
                )
    return len(errs) == 0, errs


def recommend_sku_order(
    parquet_path: Path,
    models_dir: Path | ArtifactBundle | None,
    req: SkuRecommendRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    panel = load_custom_panel(parquet_path, default_price=req.params.default_retail_price)
    idx, selection_rule = _resolve_sku_idx(panel, req.store_id, req.item_id)
    inv_params = _to_policy_params(req.params)
    p_days = compute_protection_days(inv_params.lead_time_days, inv_params.review_period_days)
    fc_res = _forecast(panel, models_dir, req, p_days)
    samples, residual_sampling = _protection_samples(
        panel, fc_res.preds, np.array([idx]), p_days, 1000
    )
    sku_samples = samples[0]

    inv_pos = float(req.current_inventory + req.outstanding_orders)
    plan = compute_sku_protection_plan(
        demand_samples=sku_samples,
        inventory_position=inv_pos,
        target_cycle_sl=inv_params.target_service_level,
        target_fill_rate=req.params.target_fill_rate,
        min_order_qty=inv_params.min_order_qty,
        case_pack_size=inv_params.case_pack_size,
        round_shortage_display=False,
    )
    # Compute transparent backend-derived intermediate constraint steps (pure Python math)
    raw_target = float(plan["order_up_to_selected"])
    raw_prelim = float(plan["raw_recommended_order_qty"])
    after_moq = (
        max(raw_prelim, float(inv_params.min_order_qty))
        if raw_prelim > 1e-12 and inv_params.min_order_qty > 0
        else raw_prelim
    )
    after_pack = float(plan["recommended_order_qty"])
    rec_pre_cap = after_pack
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
        binding_parts.append(
            "service_target" if rec_post_cap > 0 else "adequate_inventory_position"
        )

    plan["recommended_order_qty"] = rec_post_cap
    plan["capacity_clamped"] = cap_clamped
    plan["shortage_prob_after_order_pre_cap"] = plan["shortage_prob_after_order"]
    plan["expected_shortage_after_order_pre_cap"] = plan["expected_shortage_after_order"]
    plan["shortage_prob_after_order"] = float(np.mean(sku_samples > end_pos + 1e-9))
    plan["expected_shortage_after_order"] = float(np.mean(np.maximum(sku_samples - end_pos, 0.0)))
    plan["estimated_unit_cost"] = unit_cost
    plan["estimated_procurement_spend"] = rec_post_cap * unit_cost
    plan["calculation_steps"] = {
        "signed_target_adjustment": plan["signed_target_adjustment"],
        "selected_target_source": plan["selected_target_source"],
        "order_up_to_cycle_sl": plan["order_up_to_cycle_sl"],
        "order_up_to_fill_rate": plan["order_up_to_fill_rate"],
        "expected_protection_demand": float(plan.get("expected_protection_demand", 0.0)),
        "safety_stock": float(plan.get("safety_stock", 0.0)),
        "target_order_up_to": raw_target,
        "inventory_position": inv_pos,
        "preliminary_order_qty": raw_prelim,
        "after_moq_qty": after_moq,
        "after_case_pack_qty": after_pack,
        "after_capacity_qty": rec_post_cap,
        "recommended_order_qty": rec_post_cap,
        "binding_constraints": binding_parts,
        "estimated_unit_cost": unit_cost,
        "estimated_procurement_spend": rec_post_cap * unit_cost,
        "observed_total_volume": float(row["total_quantity"]),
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
        "residual_sampling": residual_sampling,
        "effective_config": req.model_dump(mode="json"),
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }


def simulate_custom_inventory(
    parquet_path: Path,
    models_dir: Path | ArtifactBundle | None,
    req: CustomSimulateRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    """Strictly causal historical inventory simulation (Review 016 B2 / Phase 7G consistency).

    ALL origin stats (mean, std, prices, residual pool) are fit strictly on `t < start_t`.
    Rolling forecast providers consume history through `start_t + t` (never future-refit full-history models!).
    """
    panel = load_custom_panel(parquet_path, default_price=req.params.default_retail_price)
    n_skus, t_len = panel.sales_wide.shape
    eval_days = min(req.eval_days, max(t_len - 7, 7))
    if t_len <= eval_days:
        raise APIError(
            400, "insufficient_history", f"Need > {eval_days} days of history; dataset has {t_len}."
        )
    start_t = t_len - eval_days
    y_eval = panel.sales_wide[:, start_t:t_len]
    missing_eval_cells = int(np.sum(~panel.active_wide[:, start_t:t_len]))
    if missing_eval_cells:
        raise APIError(
            422,
            "incomplete_evaluation_panel",
            f"Evaluation window has {missing_eval_cells} missing SKU-days. Select a complete window.",
            {"missing_calendar_cells_in_eval": missing_eval_cells, "eval_days": eval_days},
        )
    origin_date = panel.dates[start_t - 1]
    eval_start_date = panel.dates[start_t]
    eval_end_date = panel.dates[t_len - 1]
    bundle = models_dir if isinstance(models_dir, ArtifactBundle) else None
    if req.model_artifact_id and not bundle:
        raise APIError(
            422, "artifact_not_resolved", "Pinned model requires a verified artifact bundle."
        )
    if bundle:
        req = req.model_copy(update={"model_name": bundle.row.model_name})
        supported_windows = [
            {
                "model_name": req.model_name,
                "origin_date": bundle.meta["validation_origin_date"],
                "eval_start_date": bundle.meta["validation_start_date"],
                "eval_end_date": bundle.meta["validation_end_date"],
                "eval_days": bundle.meta["validation_days"],
            }
        ]
    else:
        supported_windows = _list_supported_eval_windows(models_dir, panel) if models_dir else []

    prices = _origin_prices_at(panel, start_t, req.params.default_retail_price)
    h_mean, h_std = _hist_stats(panel, end_t=start_t)
    pool = _residual_pool_from_panel(panel, end_t=start_t)
    inv_params = _to_policy_params(req.params, warm_up_days=0, init_dos=req.initial_days_of_supply)

    def _causal_sn7(t: int, h: int) -> np.ndarray:
        cut = start_t + t + 1
        return _masked_active_weekday_tail(panel.sales_wide[:, :cut], panel.active_wide[:, :cut], h)

    def _causal_ma28(t: int, h: int) -> np.ndarray:
        cut = start_t + t + 1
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
    arr = None
    if bundle:
        if (
            bundle.meta["validation_origin_date"] == origin_date
            and bundle.meta["validation_days"] == eval_days
        ):
            arr = bundle.validation
    elif req.model_name and models_dir:
        # Compatibility for uncommitted, fenced workflow attempts.
        vp = (models_dir / f"val_pred_{req.model_name}.npy").resolve()
        vm = (models_dir / f"val_pred_{req.model_name}_meta.json").resolve()
        try:
            vp.relative_to(models_dir.resolve())
            vm.relative_to(models_dir.resolve())
            meta = json.loads(vm.read_text(encoding="utf-8"))
            if (
                isinstance(meta, dict)
                and meta.get("origin_date") == origin_date
                and meta.get("eval_start_date") == eval_start_date
                and meta.get("eval_end_date") == eval_end_date
                and meta.get("eval_days") == eval_days
                and meta.get("n_skus") == n_skus
            ):
                saved = np.load(vp, allow_pickle=False, mmap_mode="r")
                if saved.shape == (n_skus, eval_days) and np.isfinite(saved).all():
                    arr = saved
        except (ValueError, OSError, TypeError, EOFError):
            fallback_reason = "Validation metadata or array unavailable."

    if arr is not None:

        def _oof_prov(t: int, h: int) -> np.ndarray:
            remaining = arr[:, t + 1 : t + 1 + h]
            need = h - remaining.shape[1]
            if need:
                oof_pad_state["padded"] = True
                oof_pad_state["max_padded_days"] = max(oof_pad_state["max_padded_days"], need)
                remaining = np.concatenate(
                    [remaining, np.repeat(arr[:, -1:], need, axis=1)], axis=1
                )
            return np.maximum(remaining.astype(np.float64), 0.0)

        primary_prov = _oof_prov
        model_used = f"{req.model_name}_oof_val"
        fallback_used = False
        fallback_reason = None

    if (req.strict_model or req.model_artifact_id) and fallback_used:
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
    for pname in (
        "seasonal_naive_7",
        "lgbm_forecast_driven",
        "lgbm_uncertainty_aware",
        "ss_policy",
    ):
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
        "review_forecast_offset_days": 1,
        "residual_sampling": _residual_disclosure(
            pool, compute_protection_days(inv_params.lead_time_days, inv_params.review_period_days)
        ),
        "eval_start_date": eval_start_date,
        "eval_end_date": eval_end_date,
        "missing_calendar_cells_in_eval": missing_eval_cells,
        "model_requested": req.model_name,
        "model_used": model_used,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "prediction_boundary_padded": bool(oof_pad_state["padded"]),
        "prediction_boundary_max_padded_days": int(oof_pad_state["max_padded_days"]),
        "prediction_boundary_extension_method": "repeat_final_day"
        if oof_pad_state["padded"]
        else "none",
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
            "Origin prices, demand mean/std and residuals use pre-evaluation data. "
            "Rolling providers use observations through review day t and forecast from t+1."
        ),
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }


def _scenario(shock: ScenarioStress, name: str) -> StressScenario:
    return StressScenario(
        name=name,
        description="Custom historical-mean residual proxy with configured stress.",
        synthetic_stress=any(
            getattr(shock, k) != v for k, v in ScenarioStress().model_dump().items()
        ),
        demand_multiplier=shock.demand_multiplier,
        lead_time_delta_days=shock.lead_time_delta_days,
        variable_delay_probs=((0, 0.5), (1, 0.25), (2, 0.15), (3, 0.10))
        if shock.variable_delay
        else None,
        holding_cost_multiplier=shock.holding_cost_multiplier,
        shortage_penalty_multiplier=shock.shortage_penalty_multiplier,
    )


def _sku_mc_pool(panel: CustomPanel, idx: int) -> CumulativeResidualPool:
    """Use only observed deviations. Borrow a same-store donor per path for sparse histories."""
    hist = panel.sales_wide[:, -56:]
    mask = panel.active_wide[:, -56:]
    own = hist[idx, mask[idx]]
    donors = []
    if len(own) < 20:
        stores = panel.meta_df.store_id.to_numpy()
        eligible = mask.sum(axis=1) >= 2
        local = eligible & (stores == stores[idx])
        for i in np.flatnonzero(local if local.any() else eligible):
            y = hist[i, mask[i]]
            donors.append((y - y.mean()) / np.sqrt(max(y.mean(), 0.25)))
    y = own if len(own) else np.zeros(1)
    return CumulativeResidualPool(
        y[None, :],
        np.full((1, len(y)), y.mean()),
        daily_donors=donors,
        observed_counts=np.array([len(own)]),
    )


def run_custom_monte_carlo(
    parquet_path: Path,
    models_dir: Path | ArtifactBundle | None,
    req: CustomMonteCarloRequest | ComparisonRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    compare = isinstance(req, ComparisonRequest)
    shock = req.stress if compare else req
    policies = tuple(req.policy_ids) if compare else POLICY_IDS
    panel = load_custom_panel(parquet_path, default_price=req.params.default_retail_price)
    idx, selection_rule = _resolve_sku_idx(panel, req.store_id, req.item_id)
    row = panel.meta_df.iloc[idx]
    params = _to_policy_params(req.params)
    r = params.review_period_days
    max_lead = (
        params.lead_time_days + shock.lead_time_delta_days + (3 if shock.variable_delay else 0)
    )
    if compare:
        max_lead = max(params.lead_time_days, max_lead)
    max_p = compute_protection_days(max_lead, r)
    last_review = (req.horizon_days - 1) // r * r
    # Day 0 is the first future demand. The EOD review at t needs points t+1 through t+P.
    support = max(req.horizon_days, last_review + 1 + max_p)
    fc = _forecast(panel, models_dir, req, support)
    forecast = fc.preds[idx : idx + 1]
    sn7 = _masked_active_weekday_tail(
        panel.sales_wide[idx : idx + 1], panel.active_wide[idx : idx + 1], support
    )
    providers = {
        "lgbm": lambda t, h: forecast[:, t + 1 : t + 1 + h],
        "snaive7": lambda t, h: sn7[:, t + 1 : t + 1 + h],
    }
    pool = _sku_mc_pool(panel, idx)
    residuals = _residual_disclosure(pool, max_p)
    residuals["daily_donor_count"] = len(pool.daily_donors or [])
    residuals["daily_history_basis"] = "observed_days_only"
    residuals["limited_support_skus"] = int(pool.observed_counts[0] < 20)
    residuals["note"] = (
        "Daily deviations from the observed historical mean over the last 56 calendar days. "
        "Missing days are excluded. With fewer than 20 observations, each path samples a "
        "normalized donor from the same store or the wider catalog when available. "
        "Constant histories or insufficient donor support can give zero variation."
    )
    own = panel.sales_wide[idx, panel.active_wide[idx]]
    config = {
        **req.model_dump(mode="json"),
        "last_review_index": last_review,
        "max_protection_days": max_p,
        "required_forecast_days": support,
        "forecast_metadata": fc.as_meta(),
        "residual_sampling": residuals,
        "review_forecast_offset_days": 1,
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }

    def run(scenario, metrics=None):
        return run_mc_policy_comparison(
            policies=policies,
            yhat_daily=forecast[:, : req.horizon_days],
            retail_prices=np.array([float(row.origin_price)]),
            base_params=params,
            hist_daily_mean=np.array([own.mean()]),
            hist_daily_std=np.array([own.std(ddof=1) if len(own) > 1 else 0.0]),
            pool=pool,
            forecast_providers=providers,
            n_paths=req.n_paths,
            batch_size=req.batch_size,
            seed=req.seed,
            scenario=scenario,
            initial_on_hand=np.array([req.current_inventory]),
            record_fan_sku_idx=None if compare else 0,
            reference_policy="ss_policy",
            path_metrics=metrics,
        )

    common = {
        "store_id": str(row.store_id),
        "item_id": str(row.item_id),
        "effective_config": config,
    }
    scenario = _scenario(shock, "stress" if compare else "custom_api_scenario")
    if not compare:
        return {
            **common,
            "dataset_scope": "custom_upload",
            "selection_rule": selection_rule,
            "model_used": fc.model_used,
            "fallback_used": fc.fallback_used,
            "forecast_metadata": fc.as_meta(),
            "calculated_at": datetime.now(UTC).isoformat(),
            "monte_carlo": run(scenario),
            "residual_sampling": residuals,
            "assumptions_disclosure": _assumptions_note(has_price_col),
        }
    baseline = _scenario(ScenarioStress(), "baseline")
    base_paths, stress_paths = {}, {}
    run(baseline, base_paths)
    run(scenario, stress_paths)
    return {
        **common,
        "seed": req.seed,
        "n_paths": req.n_paths,
        "horizon_days": req.horizon_days,
        "crn_scheme": "path_indexed_v1",
        "delta_direction": "stress_minus_baseline",
        "paired": True,
        "baseline_scenario": {**baseline.to_dict(), "variable_delay": False},
        "stress_scenario": {**scenario.to_dict(), "variable_delay": shock.variable_delay},
        "policies": {
            p: {
                "policy_id": p,
                "forecast_model_used": p if p == "seasonal_naive_7" else fc.model_used,
                **paired_policy_metrics(base_paths[p], stress_paths[p]),
            }
            for p in policies
        },
    }


def run_custom_optimization(
    parquet_path: Path,
    models_dir: Path | ArtifactBundle | None,
    req: CustomOptimizeRequest,
    has_price_col: bool,
) -> dict[str, Any]:
    panel = load_custom_panel(parquet_path, default_price=req.params.default_retail_price)
    all_ranked = _rank_volume(panel.meta_df, SKU_KEYS)["series_idx"].to_numpy()
    n_use = min(len(all_ranked), req.max_skus)
    sel_idx = all_ranked[:n_use]
    inv_params = _to_policy_params(req.params)
    p_days = compute_protection_days(inv_params.lead_time_days, inv_params.review_period_days)
    fc_res = _forecast(panel, models_dir, req, p_days)
    h_mean, _ = _hist_stats(panel)

    sub_meta = panel.meta_df.iloc[sel_idx].reset_index(drop=True)
    sub_prices = sub_meta["origin_price"].to_numpy(dtype=np.float64)
    sub_cats = sub_meta["category"].astype(str).tolist()
    opening = np.round(h_mean[sel_idx] * req.initial_days_of_supply)
    samples, residual_sampling = _protection_samples(panel, fc_res.preds, sel_idx, p_days, 150)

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
    raw_status = str(milp_sol.get("status", "solver_error"))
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
            exp_d = float(grid.expected_demands[i])
            status, target = allocation_status(grid, i, q_alloc)
            deferred_qty = max(0.0, target - q_alloc)
            reason = {
                "partial": "Below the least-cost standalone SKU quantity",
                "funded": "Meets or exceeds the least-cost standalone SKU quantity",
                "deferred": "No positive order fits MOQ, pack and capacity"
                if i in grid.zero_only_blocked_by_moq_cap
                else "Positive standalone quantity left unfunded",
                "no_order_needed": "Adequate opening stock"
                if i in grid.zero_only_adequate_stock
                else "Zero is the least-cost standalone SKU quantity",
            }[status]
            recs.append(
                {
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
                    "allocation_status": status,
                    "standalone_order_qty": target,
                }
            )
        actionable_export_allowed = True
    else:
        is_zero_order_plan = False
        if not verified_ok and milp_is_feasible:
            feasibility_status = "verification_failed"
        elif "grid_limited" in raw_status:
            feasibility_status = "grid_limited_infeasible"
        elif "timeout" in raw_status or "time_limit" in raw_status:
            feasibility_status = "timeout_no_incumbent"
        elif raw_status == "infeasible":
            feasibility_status = "infeasible"
        elif raw_status == "invalid_incumbent" or raw_status.endswith("_constraint_violated"):
            feasibility_status = "verification_failed"
        else:
            feasibility_status = "solver_error"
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
        diagnostics.update(inf_diag)
    if not solution_available:
        diagnostics["zero_procurement_explanation"] = None
        cmp_clean["zero_procurement_explanation"] = None

    return {
        "dataset_scope": "custom_upload",
        "n_skus": n_use,
        "model_used": fc_res.model_used,
        "fallback_used": fc_res.fallback_used,
        "forecast_metadata": fc_res.as_meta(),
        "protection_days": p_days,
        "solution_available": solution_available,
        "residual_sampling": residual_sampling,
        "feasibility_status": feasibility_status,
        "is_zero_order_plan": is_zero_order_plan,
        "actionable_export_allowed": actionable_export_allowed,
        "diagnostics": diagnostics,
        "optimization": cmp_clean,
        "recommendations": recs,
        "effective_config": req.model_dump(mode="json"),
        "assumptions_disclosure": _assumptions_note(has_price_col),
    }
