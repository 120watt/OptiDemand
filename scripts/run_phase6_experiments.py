"""Execute Phase 6A, 6B, and 6C reproducible experiments and save JSON benchmarks.

Strict temporal & scientific rules:
  - Primary multi-cycle benchmark: CA_1, TX_2, WI_2 (9,147 SKUs), 168 total days (d_1746..d_1913):
      * Warm-up + initial OOF residual accumulation: d_1746..d_1801 (56 days)
      * Evaluation window: d_1802..d_1913 (112 days = 4 monthly retrains / 16 weekly refreshes)
      * Zero holdout data (d_1914+) ever enters training, residual pools, or policy selection!
  - Full-scale Fold 4 pre-holdout replay: all 30,490 SKUs, d_1886..d_1913 (28 days).
  - Continuity reference on d_1914..d_1941 is explicitly stamped ALREADY_EXAMINED_NOT_UNSEEN.
  - All M5 inventory costs/results are explicitly labeled simulated under stated assumptions.
"""

from __future__ import annotations

import gc
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from optidemand.data.config import load_data_config
from optidemand.evaluation.metrics import (
    compute_demand_regimes_origin,
    load_store_meta_and_wide,
)
from optidemand.evaluation.registry import current_git_commit
from optidemand.features.splits import HOLDOUT_END_D, HOLDOUT_START_D, TRAIN_END_D
from optidemand.forecasting.baselines import predict_baseline
from optidemand.forecasting.hurdle import seasonal_tsb_7
from optidemand.inventory.config import InventoryPolicyParams
from optidemand.inventory.monte_carlo import (
    DEFAULT_STRESS_SCENARIOS,
    CumulativeResidualPool,
    compute_sku_protection_plan,
    run_mc_policy_comparison,
    validate_ltd_distribution,
)
from optidemand.inventory.optimizer import (
    build_candidate_grid,
    compare_allocation_methods,
    solve_greedy_marginal_benefit,
)
from optidemand.inventory.policies import (
    POLICY_NAMES,
    PolicyDecisionConfig,
    compute_protection_days,
    run_policy_backtest,
)
from optidemand.inventory.simulator import simulate_single_sku
from optidemand.utils.logging_config import configure_logging
from optidemand.utils.resources import ResourceMonitor

SUB3_STORES = ("CA_1", "TX_2", "WI_2")
WARMUP_DAYS = 56
SIM_START_D = 1746


def _make_weekly_provider(weekly_arr: np.ndarray):
    """Map day index t in [0..167] -> weekly refresh forecast `(N, >=h)` strictly <= t."""
    n_weeks = weekly_arr.shape[0]

    def _prov(t: int, h: int) -> np.ndarray:
        w = min(max(t // 7, 0), n_weeks - 1)
        mat = weekly_arr[w]
        if h <= mat.shape[1]:
            return mat[:, :h]
        # Repeat final weekday cyclically only if h > 28 (never happens for standard P<=28)
        reps = int(np.ceil(h / 7))
        return np.tile(mat[:, -7:], (1, reps))[:, :h]

    return _prov


def _make_single_origin_provider(arr: np.ndarray):
    """Single-origin 28-day forecast slice provider advancing along t cleanly."""
    n_skus, h_max = arr.shape

    def _prov(t: int, h: int) -> np.ndarray:
        rem = h_max - t
        if rem >= h:
            return arr[:, t : t + h]
        parts = []
        if rem > 0:
            parts.append(arr[:, t:])
        need = h - max(rem, 0)
        reps = int(np.ceil(need / 7))
        tail = np.tile(arr[:, -7:], (1, reps))[:, :need]
        parts.append(tail)
        return np.concatenate(parts, axis=1)

    return _prov


def _compact_metrics(m: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "mode",
        "total_demand",
        "fulfilled_immediate",
        "lost_sales",
        "new_backorders",
        "units_short",
        "fill_rate",
        "eventual_fill_rate",
        "cycle_service_level",
        "cycle_service_level_pos_demand",
        "cycle_service_level_incl_partial",
        "eval_cycles_count",
        "eval_pos_cycles_count",
        "eval_partial_cycles_count",
        "stockout_day_rate",
        "stockout_rate_on_pos_demand_days",
        "avg_on_hand_inventory",
        "avg_inventory_position",
        "days_of_inventory",
        "inventory_turnover_annualized",
        "order_count",
        "total_order_qty",
        "avg_order_size",
        "holding_cost",
        "ordering_cost",
        "stockout_cost",
        "backorder_cost",
        "terminal_backlog_liability",
        "total_relevant_cost",
        "simulated_revenue",
        "cogs_fulfilled_diagnostic",
        "simulated_gross_profit",
        "simulated_net_operating_profit",
        "terminal_inventory_value",
        "terminal_pipeline_value",
        "ending_backorder",
        "products_with_stockout",
    )
    return {k: m.get(k) for k in keep}


def _pct_change(new_val: float, base_val: float) -> float | None:
    if base_val <= 0.0:
        return None
    return round((new_val - base_val) / base_val * 100.0, 2)


def main() -> None:
    cfg = load_data_config()
    logger = configure_logging("run_phase6_experiments")
    roll_dir = cfg.root / "data" / "interim" / "phase6_rolling"
    pred_dir = cfg.root / "artifacts" / "predictions"
    bench_dir = cfg.benchmarks_dir
    bench_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = cfg.root / "artifacts" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    t_global = time.perf_counter()
    with ResourceMonitor("phase6_full_experiments", sample_interval_sec=0.5) as mon:
        # 1. Load assembled 168-day strictly-causal rolling forecasts (CA_1, TX_2, WI_2)
        meta_sub3 = pd.read_parquet(roll_dir / "meta_sub3.parquet")
        y_sim = np.load(roll_dir / "y_sim_168.npy").astype(np.float64)
        prices = np.load(roll_dir / "origin_prices_d1745.npy").astype(np.float64)
        w_lgbm = np.load(roll_dir / "weekly_lgbm.npy").astype(np.float64)
        w_ma28 = np.load(roll_dir / "weekly_ma28.npy").astype(np.float64)
        w_sn7 = np.load(roll_dir / "weekly_snaive7.npy").astype(np.float64)
        w_tsb = np.load(roll_dir / "weekly_tsb.npy").astype(np.float64)
        w_stsb = np.load(roll_dir / "weekly_stsb7.npy").astype(np.float64)
        oof_lgbm_168 = np.load(roll_dir / "oof_lgbm_168.npy").astype(np.float64)

        n_skus = len(meta_sub3)
        store_ids = meta_sub3["store_id"].to_numpy()
        cats = meta_sub3["cat_id"].to_list()

        # Pre-simulation history strictly <= d_1745 (zero overlap with eval!)
        _, sales_pre, _, active_pre = load_store_meta_and_wide(
            cfg.dataset.sales_parquet_dir,
            cfg.dataset.dim_items_parquet,
            cfg.dataset.dim_stores_parquet,
            max_d_num=SIM_START_D - 1,
            store_ids=list(SUB3_STORES),
        )
        # Trailing 90-day active daily mean & std strictly ending d_1745
        tail_s = sales_pre[:, -90:].astype(np.float64)
        tail_m = active_pre[:, -90:]
        cnt = np.sum(tail_m, axis=1)
        hist_mean = np.where(cnt > 0, np.sum(np.where(tail_m, tail_s, 0.0), axis=1) / np.maximum(cnt, 1), 0.0)
        hist_var = np.where(
            cnt > 1,
            np.sum(np.where(tail_m, (tail_s - hist_mean[:, None]) ** 2, 0.0), axis=1) / np.maximum(cnt - 1, 1),
            0.0,
        )
        hist_std = np.sqrt(np.maximum(hist_var, 0.0))
        regimes_d1745 = compute_demand_regimes_origin(sales_pre, active_pre)
        del sales_pre, active_pre
        gc.collect()

        # Save compact pre-eval stats & regimes for live FastAPI lab
        np.save(roll_dir / "hist_mean_d1745.npy", hist_mean.astype(np.float32))
        np.save(roll_dir / "hist_std_d1745.npy", hist_std.astype(np.float32))
        np.save(roll_dir / "regimes_d1745.npy", regimes_d1745.astype(str))

        # Strictly expanding causal OOF residual pools updated at monthly boundaries!
        # At t in [0..55]: warm-up fallback uses first 28d? No! Before t=56, use pool(0..28) only if t>=28
        # Actually during warm-up we use normal safety stock inside O_0; starting t>=56 (eval start!)
        # pools strictly contain ONLY completed past origins <= current monthly boundary!
        pool_56 = CumulativeResidualPool(y_sim[:, :56], oof_lgbm_168[:, :56], store_ids=store_ids, regimes=regimes_d1745)
        pool_84 = CumulativeResidualPool(y_sim[:, :84], oof_lgbm_168[:, :84], store_ids=store_ids, regimes=regimes_d1745)
        pool_112 = CumulativeResidualPool(y_sim[:, :112], oof_lgbm_168[:, :112], store_ids=store_ids, regimes=regimes_d1745)
        pool_140 = CumulativeResidualPool(y_sim[:, :140], oof_lgbm_168[:, :140], store_ids=store_ids, regimes=regimes_d1745)

        providers = {
            "ma28": _make_weekly_provider(w_ma28),
            "snaive7": _make_weekly_provider(w_sn7),
            "lgbm": _make_weekly_provider(w_lgbm),
            "tsb": _make_weekly_provider(w_tsb),
            "stsb7": _make_weekly_provider(w_stsb),
        }

        def _expanding_emp_ss(t: int, p_days: int, sl: float) -> np.ndarray:
            yh_cur = np.sum(np.maximum(providers["lgbm"](t, p_days), 0.0), axis=1)
            if t < 56:
                # Warm-up (before 56d OOF accumulated): normal std fallback strictly from pre-d1745 history
                from scipy.stats import norm
                return np.maximum(float(norm.ppf(sl)) * hist_std * np.sqrt(max(p_days, 1)), 0.0)
            if t < 84:
                return pool_56.empirical_safety_stock_quantile(p_days, sl, yh_cur)
            if t < 112:
                return pool_84.empirical_safety_stock_quantile(p_days, sl, yh_cur)
            if t < 140:
                return pool_112.empirical_safety_stock_quantile(p_days, sl, yh_cur)
            return pool_140.empirical_safety_stock_quantile(p_days, sl, yh_cur)

        # Strictly causal store-level shrinkage factor computed over warm-up [0..56) ONLY
        # Activated strictly at t >= 56 so warm-up inventory is NOT retrospectively altered!
        store_shrink_mult = np.ones(n_skus, dtype=np.float64)
        for sid in SUB3_STORES:
            sm = store_ids == sid
            act_s = float(np.sum(y_sim[sm, :WARMUP_DAYS]))
            prd_s = float(np.sum(oof_lgbm_168[sm, :WARMUP_DAYS]))
            if prd_s > 0:
                raw_r = act_s / prd_s
                store_shrink_mult[sm] = np.clip(1.0 + 0.5 * (raw_r - 1.0), 0.90, 1.15)
        raw_lgbm_prov = _make_weekly_provider(w_lgbm)

        def _shrunk_lgbm_prov(t: int, h: int) -> np.ndarray:
            mat = raw_lgbm_prov(t, h)
            return mat if t < WARMUP_DAYS else (mat * store_shrink_mult[:, None])

        providers_shrunk = dict(providers)
        providers_shrunk["lgbm"] = _shrunk_lgbm_prov

        def _expanding_emp_ss_shrunk(t: int, p_days: int, sl: float) -> np.ndarray:
            yh_cur = np.sum(np.maximum(providers_shrunk["lgbm"](t, p_days), 0.0), axis=1)
            if t < 56:
                from scipy.stats import norm
                return np.maximum(float(norm.ppf(sl)) * hist_std * np.sqrt(max(p_days, 1)), 0.0)
            if t < 84:
                return pool_56.empirical_safety_stock_quantile(p_days, sl, yh_cur)
            if t < 112:
                return pool_84.empirical_safety_stock_quantile(p_days, sl, yh_cur)
            if t < 140:
                return pool_112.empirical_safety_stock_quantile(p_days, sl, yh_cur)
            return pool_140.empirical_safety_stock_quantile(p_days, sl, yh_cur)

        # =====================================================================
        # PHASE 6A: Multi-cycle 112-day eval (lost_sales & backorder modes)
        # =====================================================================
        logger.info("Running Phase 6A multi-cycle 9,147-SKU backtests (lost_sales + backorder)...")
        base_ls = InventoryPolicyParams(
            mode="lost_sales",
            lead_time_days=7,
            review_period_days=7,
            review_offset=6,  # reviews at day 6,13,20,...,167 -> 16 complete 7-day eval cycles!
            target_service_level=0.90,
            assumed_gross_margin=0.30,
            annual_holding_rate=0.25,
            fixed_ordering_cost=2.00,
            warm_up_days=WARMUP_DAYS,
            initial_days_of_supply=14.0,
        )
        base_bo = InventoryPolicyParams(**{**base_ls.to_dict(), "mode": "backorder"})

        multi_ls: dict[str, Any] = {}
        multi_bo: dict[str, Any] = {}
        per_store_ls: dict[str, dict[str, Any]] = {s: {} for s in SUB3_STORES}
        per_regime_ls: dict[str, dict[str, Any]] = {}
        daily_totals_ls: dict[str, Any] = {}

        for pname in POLICY_NAMES:
            r_ls = run_policy_backtest(
                pname, y_sim, prices, base_ls, hist_mean, hist_std, providers,
                cum_error_quantile_fn=_expanding_emp_ss, record_daily_totals=True,
            )
            multi_ls[pname] = _compact_metrics(r_ls["metrics"])
            if pname in ("fixed_rop_q", "seasonal_naive_7", "lgbm_forecast_driven", "lgbm_uncertainty_aware", "ss_policy"):
                daily_totals_ls[pname] = r_ls["daily_totals"]

            # Store & regime slices for key policies
            if pname in ("fixed_rop_q", "seasonal_naive_7", "moving_average_28", "periodic_order_up_to_rs", "lgbm_forecast_driven", "lgbm_uncertainty_aware", "ss_policy"):
                ps = r_ls["per_sku"]
                for sid in SUB3_STORES:
                    sm = store_ids == sid
                    sd_tot = float(np.sum(ps["demand"][sm]))
                    sf_tot = float(np.sum(ps["fulfilled_immediate"][sm]))
                    per_store_ls[sid][pname] = {
                        "total_relevant_cost": round(float(np.sum(ps["holding_cost"][sm] + ps["ordering_cost"][sm] + ps["shortage_cost"][sm])), 2),
                        "holding_cost": round(float(np.sum(ps["holding_cost"][sm])), 2),
                        "shortage_cost": round(float(np.sum(ps["shortage_cost"][sm])), 2),
                        "fill_rate": round(sf_tot / sd_tot, 5) if sd_tot > 0 else None,
                        "lost_sales": round(float(np.sum(ps["lost_sales"][sm])), 2),
                    }
                if pname == "lgbm_uncertainty_aware":
                    for reg in sorted(set(str(x) for x in regimes_d1745)):
                        rm = regimes_d1745 == reg
                        rd = float(np.sum(ps["demand"][rm]))
                        rf = float(np.sum(ps["fulfilled_immediate"][rm]))
                        per_regime_ls[reg] = {
                            "n_skus": int(np.sum(rm)),
                            "total_relevant_cost": round(float(np.sum(ps["holding_cost"][rm] + ps["ordering_cost"][rm] + ps["shortage_cost"][rm])), 2),
                            "fill_rate": round(rf / rd, 5) if rd > 0 else None,
                            "avg_on_hand": round(float(np.sum(ps["avg_on_hand"][rm])), 2),
                            "products_with_stockout": int(np.sum(ps["stockout_days"][rm] > 0)),
                        }

            r_bo = run_policy_backtest(
                pname, y_sim, prices, base_bo, hist_mean, hist_std, providers,
                cum_error_quantile_fn=_expanding_emp_ss,
            )
            multi_bo[pname] = _compact_metrics(r_bo["metrics"])

        # Sensitivity: shrinkage-calibrated LightGBM (shrinkage activated strictly at t >= 56!)
        r_shr = run_policy_backtest(
            "lgbm_uncertainty_aware", y_sim, prices, base_ls, hist_mean, hist_std, providers_shrunk,
            cum_error_quantile_fn=_expanding_emp_ss_shrunk,
        )
        multi_ls["lgbm_shrinkage_calibrated_sensitivity"] = _compact_metrics(r_shr["metrics"])

        # Cost improvement table vs baselines (honest: positive or negative reported faithfully!)
        sn_cost = multi_ls["seasonal_naive_7"]["total_relevant_cost"]
        ma_cost = multi_ls["moving_average_28"]["total_relevant_cost"]
        fx_cost = multi_ls["fixed_rop_q"]["total_relevant_cost"]
        comparisons_vs_baselines = {
            pname: {
                "vs_fixed_rop_q_pct": _pct_change(multi_ls[pname]["total_relevant_cost"], fx_cost),
                "vs_moving_average_28_pct": _pct_change(multi_ls[pname]["total_relevant_cost"], ma_cost),
                "vs_seasonal_naive_7_pct": _pct_change(multi_ls[pname]["total_relevant_cost"], sn_cost),
                "fill_rate_pp_vs_snaive7": (
                    round((multi_ls[pname]["fill_rate"] - multi_ls["seasonal_naive_7"]["fill_rate"]) * 100.0, 3)
                    if multi_ls[pname]["fill_rate"] is not None and multi_ls["seasonal_naive_7"]["fill_rate"] is not None
                    else None
                ),
            }
            for pname in list(POLICY_NAMES) + ["lgbm_shrinkage_calibrated_sensitivity"]
        }

        # Cost-vs-Service Pareto Frontier
        logger.info("Computing cost-vs-service Pareto frontier...")
        sl_sweep = (0.75, 0.80, 0.85, 0.90, 0.95, 0.98)
        pareto_policies = ("fixed_rop_q", "moving_average_28", "seasonal_naive_7", "periodic_order_up_to_rs", "lgbm_forecast_driven", "lgbm_uncertainty_aware", "ss_policy")
        pareto_points: list[dict[str, Any]] = []
        for sl in sl_sweep:
            psl = InventoryPolicyParams(**{**base_ls.to_dict(), "target_service_level": sl})
            for pname in pareto_policies:
                rr = run_policy_backtest(
                    pname, y_sim, prices, psl, hist_mean, hist_std, providers,
                    cum_error_quantile_fn=_expanding_emp_ss, assert_conservation=False,
                )
                mm = rr["metrics"]
                pareto_points.append({
                    "policy": pname,
                    "target_service_level": sl,
                    "total_relevant_cost": mm["total_relevant_cost"],
                    "holding_cost": mm["holding_cost"],
                    "ordering_cost": mm["ordering_cost"],
                    "stockout_cost": mm["stockout_cost"],
                    "fill_rate": mm["fill_rate"],
                    "cycle_service_level": mm["cycle_service_level"],
                    "avg_on_hand_inventory": mm["avg_on_hand_inventory"],
                    "lost_sales": mm["lost_sales"],
                })

        # Compute exact nondominated Pareto mask (minimize total_relevant_cost, maximize fill_rate)
        for i, pt in enumerate(pareto_points):
            dominated = False
            for j, oth in enumerate(pareto_points):
                if i == j:
                    continue
                if oth["total_relevant_cost"] <= pt["total_relevant_cost"] and oth["fill_rate"] >= pt["fill_rate"]:
                    if oth["total_relevant_cost"] < pt["total_relevant_cost"] or oth["fill_rate"] > pt["fill_rate"]:
                        dominated = True
                        break
            pt["is_pareto_nondominated"] = not dominated

        # Margin sensitivity (retail-to-wholesale assumption NOT silently fixed!)
        margin_sensitivity: dict[str, dict[str, Any]] = {}
        for mg in (0.15, 0.30, 0.45):
            pm = InventoryPolicyParams(**{**base_ls.to_dict(), "assumed_gross_margin": mg})
            margin_sensitivity[f"margin_{int(mg * 100)}pct"] = {}
            for pname in ("fixed_rop_q", "seasonal_naive_7", "lgbm_forecast_driven", "lgbm_uncertainty_aware", "ss_policy"):
                rm = run_policy_backtest(
                    pname, y_sim, prices, pm, hist_mean, hist_std, providers,
                    cum_error_quantile_fn=_expanding_emp_ss, assert_conservation=False,
                )
                margin_sensitivity[f"margin_{int(mg * 100)}pct"][pname] = {
                    "total_relevant_cost": rm["metrics"]["total_relevant_cost"],
                    "fill_rate": rm["metrics"]["fill_rate"],
                    "holding_cost": rm["metrics"]["holding_cost"],
                    "stockout_cost": rm["metrics"]["stockout_cost"],
                }

        # Pick 1 concrete representative hand-calculable SKU example (CA_1 FOODS mid-high volume)
        ca1_foods = np.flatnonzero((store_ids == "CA_1") & (meta_sub3["cat_id"].to_numpy() == "FOODS") & (hist_mean >= 3.0) & (hist_mean <= 8.0))
        rep_idx = int(ca1_foods[0]) if len(ca1_foods) > 0 else 0
        rep_row = meta_sub3.iloc[rep_idx]
        rep_p_days = compute_protection_days(7, 7)
        rep_yhat_p = float(np.sum(w_lgbm[20, rep_idx, :rep_p_days]))  # origin d_1885 (Fold 4 start)
        rep_samples = pool_140.sample_protection_demand(
            yhat_cum=np.sum(w_lgbm[20, :, :rep_p_days], axis=1), protection_days=rep_p_days, n_paths=1000, seed=42
        )[rep_idx]
        rep_plan = compute_sku_protection_plan(rep_samples, inventory_position=25.0, target_cycle_sl=0.90, target_fill_rate=0.95)
        # Build causal SKU-specific sample for representative example
        rep_sim = simulate_single_sku(
            demand=y_sim[rep_idx, 140:168],
            retail_price=float(prices[rep_idx]),
            params=InventoryPolicyParams(**{**base_ls.to_dict(), "warm_up_days": 0, "review_offset": 0}),
            order_fn=lambda t, oh, oo, bo, pos: max(0.0, float(np.sum(w_lgbm[min(20 + t // 7, 23), rep_idx, :rep_p_days])) + float(pool_140.empirical_safety_stock_quantile(rep_p_days, 0.90)[rep_idx]) - pos),
            initial_on_hand=25.0,
        )
        rep_example = {
            "sku_global_idx": rep_idx,
            "store_id": str(rep_row["store_id"]),
            "item_id": str(rep_row["item_id"]),
            "dept_id": str(rep_row["dept_id"]),
            "cat_id": str(rep_row["cat_id"]),
            "regime_d1745": str(regimes_d1745[rep_idx]),
            "origin_d": 1885,
            "retail_price_d1745": round(float(prices[rep_idx]), 2),
            "assumed_unit_cost_30pct_margin": round(float(prices[rep_idx]) * 0.70, 2),
            "protection_period_days": rep_p_days,
            "lgbm_protection_forecast_sum": round(rep_yhat_p, 4),
            "starting_inventory_position": 25.0,
            "empirical_plan": rep_plan,
            "empirical_plan_rule": "max(CSL=0.90, fill_rate=0.95) on 1,000 moving-block bootstrap samples at origin d_1885",
            "replay_policy_rule": "lgbm_uncertainty_aware (empirical P90 block SS, CSL-only 0.90, weekly refresh d_1886..d_1913)",
            "sim_28d_metrics": _compact_metrics(rep_sim["metrics"]),
            "first_7_ledger_days": rep_sim["ledger"][:7],
        }

        # =====================================================================
        # Full-Scale 30,490-SKU Fold 4 Pre-Holdout Replay (d_1886..d_1913)
        # =====================================================================
        logger.info("Running full-scale 30,490-SKU Fold 4 pre-holdout policy replay...")
        meta_full, sales_f4_all, price_f4_all, active_f4_all = load_store_meta_and_wide(
            cfg.dataset.sales_parquet_dir,
            cfg.dataset.dim_items_parquet,
            cfg.dataset.dim_stores_parquet,
            max_d_num=TRAIN_END_D,
        )
        y_f4 = sales_f4_all[:, 1885:1913].astype(np.float64)
        s_hist_1885 = sales_f4_all[:, :1885]
        a_hist_1885 = active_f4_all[:, :1885]
        p_full_1885 = np.empty(len(meta_full), dtype=np.float64)
        for i in range(len(meta_full)):
            row_p = price_f4_all[i, :1885]
            fin = np.flatnonzero(np.isfinite(row_p) & (row_p > 0.0))
            p_full_1885[i] = float(row_p[fin[-1]]) if fin.size > 0 else 2.50
        tail_s4 = s_hist_1885[:, -90:].astype(np.float64)
        tail_m4 = a_hist_1885[:, -90:]
        cnt4 = np.sum(tail_m4, axis=1)
        mu4 = np.where(cnt4 > 0, np.sum(np.where(tail_m4, tail_s4, 0.0), axis=1) / np.maximum(cnt4, 1), 0.0)
        sd4 = np.sqrt(np.where(cnt4 > 1, np.sum(np.where(tail_m4, (tail_s4 - mu4[:, None]) ** 2, 0.0), axis=1) / np.maximum(cnt4 - 1, 1), 0.0))

        grp4 = meta_full[["store_id", "cat_id"]].astype(str).agg("|".join, axis=1).astype("category").cat.codes.to_numpy()
        lgbm_f4 = np.load(pred_dir / "lgbm_direct_fold4_point.npy").astype(np.float64)
        sn7_f4 = predict_baseline("seasonal_naive_7", s_hist_1885, a_hist_1885, horizon=28).astype(np.float64)
        ma28_f4 = predict_baseline("moving_average_28", s_hist_1885, a_hist_1885, horizon=28).astype(np.float64)
        stsb_f4 = seasonal_tsb_7(s_hist_1885, a_hist_1885, grp4, horizon=28).astype(np.float64)
        del sales_f4_all, price_f4_all, active_f4_all, s_hist_1885, a_hist_1885
        gc.collect()

        f4_params = InventoryPolicyParams(
            mode="lost_sales", lead_time_days=7, review_period_days=7, review_offset=6,
            target_service_level=0.90, assumed_gross_margin=0.30, annual_holding_rate=0.25,
            fixed_ordering_cost=2.00, warm_up_days=0, initial_days_of_supply=14.0,
        )
        f4_prov = {
            "ma28": _make_single_origin_provider(ma28_f4),
            "snaive7": _make_single_origin_provider(sn7_f4),
            "lgbm": _make_single_origin_provider(lgbm_f4),
            "stsb7": _make_single_origin_provider(stsb_f4),
        }
        full_30k_f4: dict[str, Any] = {}
        for pname in ("fixed_rop_q", "moving_average_28", "seasonal_naive_7", "periodic_order_up_to_rs", "lgbm_forecast_driven", "ss_policy"):
            rf = run_policy_backtest(
                pname, y_f4, p_full_1885, f4_params, mu4, sd4, f4_prov,
                decision_cfg=PolicyDecisionConfig(pname, allow_normal_fallback_for_uncertainty=True),
                assert_conservation=True,
            )
            full_30k_f4[pname] = _compact_metrics(rf["metrics"])
        del lgbm_f4, sn7_f4, ma28_f4, stsb_f4, y_f4
        gc.collect()

        # Already-examined holdout continuity reference (d_1914..d_1941 — explicitly stamped!)
        logger.info("Running already-examined holdout continuity check (d_1914..d_1941, NOT unseen research)...")
        _, sales_ho_all, price_ho_all, active_ho_all = load_store_meta_and_wide(
            cfg.dataset.sales_parquet_dir, cfg.dataset.dim_items_parquet, cfg.dataset.dim_stores_parquet,
            max_d_num=HOLDOUT_END_D,
        )
        y_ho = sales_ho_all[:, HOLDOUT_START_D - 1 : HOLDOUT_END_D].astype(np.float64)
        tail_sh = sales_ho_all[:, TRAIN_END_D - 90 : TRAIN_END_D].astype(np.float64)
        tail_mh = active_ho_all[:, TRAIN_END_D - 90 : TRAIN_END_D]
        cnth = np.sum(tail_mh, axis=1)
        muh = np.where(cnth > 0, np.sum(np.where(tail_mh, tail_sh, 0.0), axis=1) / np.maximum(cnth, 1), 0.0)
        sdh = np.sqrt(np.where(cnth > 1, np.sum(np.where(tail_mh, (tail_sh - muh[:, None]) ** 2, 0.0), axis=1) / np.maximum(cnth - 1, 1), 0.0))
        ph = np.empty(len(meta_full), dtype=np.float64)
        for i in range(len(meta_full)):
            rp_i = price_ho_all[i, :TRAIN_END_D]
            fin = np.flatnonzero(np.isfinite(rp_i) & (rp_i > 0.0))
            ph[i] = float(rp_i[fin[-1]]) if fin.size > 0 else 2.50
        ho_prov = {
            "ma28": _make_single_origin_provider(np.load(pred_dir / "phase5b_ma28_holdout.npy").astype(np.float64)),
            "snaive7": _make_single_origin_provider(np.load(pred_dir / "snaive7_holdout.npy").astype(np.float64)),
            "lgbm": _make_single_origin_provider(np.load(pred_dir / "lgbm_direct_holdout_point.npy").astype(np.float64)),
            "stsb7": _make_single_origin_provider(np.load(pred_dir / "tsb_holdout.npy").astype(np.float64)),
        }
        del sales_ho_all, price_ho_all, active_ho_all
        gc.collect()
        holdout_continuity: dict[str, Any] = {}
        for pname in ("fixed_rop_q", "moving_average_28", "seasonal_naive_7", "periodic_order_up_to_rs", "lgbm_forecast_driven"):
            rh = run_policy_backtest(
                pname, y_ho, ph, f4_params, muh, sdh, ho_prov,
                decision_cfg=PolicyDecisionConfig(pname), assert_conservation=True,
            )
            holdout_continuity[pname] = _compact_metrics(rh["metrics"])
        del y_ho, ho_prov
        gc.collect()

        phase6a_report = {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": current_git_commit(),
            "simulation_disclaimer": (
                "M5 provides recorded sales and retail sell_price only. All inventory costs, "
                "lead times, wholesale margins (default 30% gross margin -> 0.70*sell_price), "
                "holding rates (25%/yr), ordering costs ($2.00/order), and lost-sale penalties "
                "are explicit simulation assumptions — NOT confirmed commercial savings or stockout ground truth."
            ),
            "primary_multi_cycle_pre_holdout": {
                "stores": list(SUB3_STORES),
                "n_skus": n_skus,
                "full_window_d": [SIM_START_D, TRAIN_END_D],
                "warm_up_d": [SIM_START_D, SIM_START_D + WARMUP_DAYS - 1],
                "eval_window_d": [SIM_START_D + WARMUP_DAYS, TRAIN_END_D],
                "eval_days": 112,
                "eval_sku_days": n_skus * 112,
                "monthly_retrains": 6,
                "weekly_refreshes": 24,
                "protection_period_days": compute_protection_days(7, 7),
                "params": base_ls.to_dict(),
                "lost_sales": multi_ls,
                "backorder": multi_bo,
                "comparisons_vs_baselines_lost_sales": comparisons_vs_baselines,
                "per_store_lost_sales": per_store_ls,
                "per_regime_lgbm_uncertainty_aware": per_regime_ls,
                "daily_totals_lost_sales": daily_totals_ls,
            },
            "pareto_frontier_lost_sales": pareto_points,
            "margin_sensitivity_lost_sales": margin_sensitivity,
            "representative_sku_example": rep_example,
            "full_30490_fold4_pre_holdout": {
                "n_skus": 30490,
                "eval_window_d": [1886, 1913],
                "eval_days": 28,
                "eval_sku_days": 30490 * 28,
                "note": "Single 28-day cycle validating full 30,490-SKU scale & cross-store consistency; uses normal SS fallback for non-pooled 30k replay.",
                "policies_lost_sales": full_30k_f4,
            },
            "holdout_continuity_reference": {
                "label": "ALREADY_EXAMINED_HOLDOUT_NOT_UNSEEN_RESEARCH",
                "n_skus": 30490,
                "eval_window_d": [HOLDOUT_START_D, HOLDOUT_END_D],
                "eval_days": 28,
                "note": "Phase 5 holdout was previously evaluated; shown for continuity only, NOT used for tuning or policy selection.",
                "policies_lost_sales": holdout_continuity,
            },
        }
        (bench_dir / "phase6a_inventory_simulation.json").write_text(json.dumps(phase6a_report, indent=2), encoding="utf-8")
        logger.info("Saved phase6a_inventory_simulation.json")

        # =====================================================================
        # PHASE 6B: LTD Distribution Validation + Monte Carlo CRN Stress Tests
        # =====================================================================
        logger.info("Running Phase 6B LTD distribution validation & Monte Carlo CRN stress tests...")
        # Genuine held-out Fold 4 cumulative P=13 demand (pool strictly <= d_1885 = 140 OOF days!)
        p_days = compute_protection_days(7, 7)
        y_f4_cum13 = np.sum(y_sim[:, 140 : 140 + p_days], axis=1)
        yh_f4_cum13 = np.sum(w_lgbm[20, :, :p_days], axis=1)

        # Compute naive sum of daily P90 quantiles on CA_1/TX_2/WI_2 from saved Fold 4 quantile array!
        q_f4_all = np.load(pred_dir / "lgbm_h28_fold4_quantiles_raw.npy").astype(np.float64)
        # Map CA_1 (store_idx=0), TX_2 (store_idx=5), WI_2 (store_idx=8)
        n_items = 3049
        s_map = {"CA_1": 0, "TX_2": 5, "WI_2": 8}
        q_sub3 = np.concatenate([q_f4_all[s_map[s] * n_items : (s_map[s] + 1) * n_items] for s in SUB3_STORES], axis=0)
        # Exact index 2 after clipping >= 0 and sorting ascending across 4 quantiles (P10, P50, P90, P95)
        q_sub3_fixed = np.sort(np.maximum(q_sub3, 0.0), axis=2)
        q_p90_daily = q_sub3_fixed[:, :p_days, 2]
        naive_sum_daily_p90 = np.sum(q_p90_daily, axis=1)
        del q_f4_all, q_sub3, q_sub3_fixed
        gc.collect()

        ltd_val = validate_ltd_distribution(
            y_future_cum=y_f4_cum13,
            yhat_future_cum=yh_f4_cum13,
            pool=pool_140,
            protection_days=p_days,
            daily_std_baseline=hist_std,
            naive_sum_daily_p90=naive_sum_daily_p90,
        )

        # Stratified 300-SKU portfolio (100 per store across demand deciles) for MC convergence & stress tests
        rng = np.random.default_rng(42)
        sample_300: list[int] = []
        for sid in SUB3_STORES:
            idx_s = np.flatnonzero(store_ids == sid)
            ord_s = idx_s[np.argsort(hist_mean[idx_s])]
            picks = ord_s[np.linspace(0, len(ord_s) - 1, 100, dtype=int)]
            sample_300.extend(picks.tolist())
        sample_300_arr = np.asarray(sample_300, dtype=np.int32)
        np.save(roll_dir / "mc_sample_300_idx.npy", sample_300_arr)

        pool_300 = CumulativeResidualPool(
            y_sim[sample_300_arr, :140], oof_lgbm_168[sample_300_arr, :140],
            store_ids=store_ids[sample_300_arr], regimes=regimes_d1745[sample_300_arr],
        )
        mc_params = InventoryPolicyParams(**{**base_ls.to_dict(), "warm_up_days": 0, "review_offset": 6})
        yhat_300_f4 = w_lgbm[20, sample_300_arr, :28]
        sn_300_f4 = w_sn7[20, sample_300_arr, :28]
        ma_300_f4 = w_ma28[20, sample_300_arr, :28]
        stsb_300_f4 = w_stsb[20, sample_300_arr, :28]
        prov_300 = {
            "ma28": _make_single_origin_provider(ma_300_f4),
            "snaive7": _make_single_origin_provider(sn_300_f4),
            "lgbm": _make_single_origin_provider(yhat_300_f4),
            "stsb7": _make_single_origin_provider(stsb_300_f4),
        }

        convergence: dict[str, Any] = {}
        for np_cnt in (100, 500, 1000, 2000):
            rc = run_mc_policy_comparison(
                policies=("seasonal_naive_7", "lgbm_forecast_driven", "lgbm_uncertainty_aware"),
                yhat_daily=yhat_300_f4, retail_prices=prices[sample_300_arr],
                base_params=mc_params, hist_daily_mean=hist_mean[sample_300_arr],
                hist_daily_std=hist_std[sample_300_arr], pool=pool_300,
                forecast_providers=prov_300, n_paths=np_cnt, batch_size=100, seed=42,
            )
            convergence[str(np_cnt)] = {
                "policies": {k: {fk: v[fk] for fk in ("mean_relevant_cost", "mc_standard_error", "p50_cost", "p95_cost", "mean_fill_rate")} for k, v in rc["policies"].items()},
                "paired_crn_diffs": rc["paired_crn_diffs"],
            }

        stress_results: dict[str, Any] = {}
        for scen in DEFAULT_STRESS_SCENARIOS:
            rs = run_mc_policy_comparison(
                policies=("seasonal_naive_7", "lgbm_forecast_driven", "lgbm_uncertainty_aware"),
                yhat_daily=yhat_300_f4, retail_prices=prices[sample_300_arr],
                base_params=mc_params, hist_daily_mean=hist_mean[sample_300_arr],
                hist_daily_std=hist_std[sample_300_arr], pool=pool_300,
                forecast_providers=prov_300, n_paths=300, batch_size=100, seed=42,
                scenario=scen, record_fan_sku_idx=90 if scen.name == "baseline" else None,
            )
            stress_results[scen.name] = rs

        phase6b_report = {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": current_git_commit(),
            "ltd_validation_held_out_fold4": ltd_val,
            "portfolio_sample_size": 300,
            "portfolio_stores": list(SUB3_STORES),
            "convergence_study_crn": convergence,
            "stress_scenarios_crn_300paths": stress_results,
            "uncertainty_disclosure": (
                "Monte Carlo paths are generated via moving-block bootstrap of strictly pre-Fold-4 "
                "out-of-fold residuals (d_1746..d_1885) with store-level common shocks. Synthetic stress "
                "scenarios are explicitly tagged synthetic_stress=True."
            ),
        }
        (bench_dir / "phase6b_monte_carlo.json").write_text(json.dumps(phase6b_report, indent=2), encoding="utf-8")
        logger.info("Saved phase6b_monte_carlo.json")

        # =====================================================================
        # PHASE 6C: Budget-Constrained HiGHS MILP Optimization + Scaling
        # =====================================================================
        logger.info("Running Phase 6C budget-constrained MILP optimization & scaling benchmarks...")
        yh_cum_f4_all = np.sum(w_lgbm[20, :, :p_days], axis=1)
        d_samp_all = pool_140.sample_protection_demand(yh_cum_f4_all, p_days, n_paths=150, seed=42)
        # Simulated opening stock at Fold 4 start (half protection demand, capped realistically)
        ip_all = np.round(hist_mean * 7.0)
        opt_params = InventoryPolicyParams(
            mode="lost_sales", lead_time_days=7, review_period_days=7,
            target_service_level=0.90, assumed_gross_margin=0.30, annual_holding_rate=0.25,
            fixed_ordering_cost=2.00, min_order_qty=2, case_pack_size=2,
        )

        # Scaling benchmark: 10, 100, 1000 SKUs (MILP) + 9,147 SKUs (greedy + category-decomposed check)
        scaling_results: dict[str, Any] = {}
        active_order = np.argsort(-hist_mean)
        for n_sz in (10, 100, 1000):
            idx_sz = active_order[:n_sz]
            g_sz = build_candidate_grid(
                d_samp_all[idx_sz], ip_all[idx_sz], ip_all[idx_sz], prices[idx_sz],
                opt_params, categories=[cats[i] for i in idx_sz], max_candidates_per_sku=10,
            )
            unc_sp = sum(float(g_sz.spends[i][int(np.argmin(g_sz.expected_costs[i]))]) for i in range(n_sz))
            bud_60 = max(10.0, unc_sp * 0.60)
            comp = compare_allocation_methods(g_sz, budget=bud_60, time_limit_sec=20.0, mip_rel_gap=0.001)
            scaling_results[f"n_{n_sz}"] = {
                "n_skus": n_sz,
                "unconstrained_spend": round(unc_sp, 2),
                "budget_60pct": round(bud_60, 2),
                "methods": comp["methods"],
            }

        # Budget sweep on 1,000 top SKUs (40%, 60%, 80%, 100% of unconstrained spend)
        idx_1k = active_order[:1000]
        g_1k = build_candidate_grid(
            d_samp_all[idx_1k], ip_all[idx_1k], ip_all[idx_1k], prices[idx_1k],
            opt_params, categories=[cats[i] for i in idx_1k], max_candidates_per_sku=10,
        )
        unc_sp_1k = sum(float(g_1k.spends[i][int(np.argmin(g_1k.expected_costs[i]))]) for i in range(1000))
        budget_sweep: list[dict[str, Any]] = []
        for frac in (0.40, 0.60, 0.80, 1.00):
            comp_f = compare_allocation_methods(g_1k, budget=unc_sp_1k * frac, time_limit_sec=20.0, mip_rel_gap=0.001)
            budget_sweep.append({
                "budget_fraction": frac,
                "budget": round(unc_sp_1k * frac, 2),
                "methods": comp_f["methods"],
            })

        # Full 9,147-SKU 3-store panel greedy fallback + HiGHS timing test
        g_all = build_candidate_grid(
            d_samp_all, ip_all, ip_all, prices, opt_params, categories=cats, max_candidates_per_sku=8
        )
        unc_sp_all = sum(float(g_all.spends[i][int(np.argmin(g_all.expected_costs[i]))]) for i in range(n_skus))
        grd_all = solve_greedy_marginal_benefit(g_all, budget=unc_sp_all * 0.60)
        grd_all_summary = {k: v for k, v in grd_all.items() if k not in ("selected_k", "selected_q")}
        # Also test HiGHS MILP directly on full 9,147 SKUs (with 25s limit)
        from optidemand.inventory.optimizer import solve_milp_highs
        milp_all = solve_milp_highs(g_all, budget=unc_sp_all * 0.60, time_limit_sec=25.0, mip_rel_gap=0.005)
        milp_all_summary = {k: v for k, v in milp_all.items() if k not in ("selected_k", "selected_q")}
        scaling_results["n_9147_full_3store"] = {
            "n_skus": n_skus,
            "unconstrained_spend": round(unc_sp_all, 2),
            "budget_60pct": round(unc_sp_all * 0.60, 2),
            "greedy_marginal_benefit": grd_all_summary,
            "milp_highs": milp_all_summary,
        }

        phase6c_report = {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": current_git_commit(),
            "optimality_scope": "discrete_candidate_grid",
            "params": opt_params.to_dict(),
            "scaling_benchmarks": scaling_results,
            "budget_sweep_1000_skus": budget_sweep,
        }
        (bench_dir / "phase6c_budget_optimization.json").write_text(json.dumps(phase6c_report, indent=2), encoding="utf-8")
        logger.info("Saved phase6c_budget_optimization.json")

        # Keep unused rng check clean
        _ = rng

    # Record consolidated Phase 6 resource report
    res_report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_duration_sec": round(time.perf_counter() - t_global, 2),
        "monitor": mon.metrics.to_dict(),
    }
    (bench_dir / "phase6_resources.json").write_text(json.dumps(res_report, indent=2), encoding="utf-8")
    logger.info(
        "ALL Phase 6A/6B/6C experiments complete in %.1fs | Peak RSS %.1f MB",
        res_report["total_duration_sec"],
        mon.metrics.process_rss_peak_mb,
    )


if __name__ == "__main__":
    main()
