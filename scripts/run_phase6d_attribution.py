"""Phase 6D.4: Controlled Inventory Policy Attribution Study.

Separates forecast quality, policy structure ((R,S) vs (R,s,S)), safety-stock method
(none vs normal vs empirical block), and EOQ lot-sizing using an identical matched design:
  - 9,147 SKUs (CA_1, TX_2, WI_2)
  - 56-day warm-up (d_1746..d_1801) + 112-day evaluation (d_1802..d_1913)
  - L=7, R=7 (P = 13 days), SL=0.90, 30% gross margin, 25%/yr holding, $2.00 fixed order fee
  - Identical opening inventory (14 days of pre-d1745 mean)
  - Each forecaster uses its OWN strictly causal expanding OOF residual pool (no borrowing!)
  - Paired uncertainty uses 1,000 moving-block bootstrap resamples of 7-day calendar blocks
    (preserves BOTH temporal error correlation AND cross-SKU store correlation!).
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from optidemand.data.config import load_data_config
from optidemand.evaluation.registry import current_git_commit
from optidemand.inventory.config import InventoryPolicyParams, derive_sku_costs
from optidemand.inventory.monte_carlo import CumulativeResidualPool
from optidemand.inventory.policies import (
    compute_eoq_order_qty,
    compute_normal_safety_stock,
    compute_protection_days,
)
from optidemand.inventory.simulator import simulate_panel_vectorized
from optidemand.utils.logging_config import configure_logging

SUB3_STORES = ("CA_1", "TX_2", "WI_2")
WARMUP_DAYS = 56
SIM_START_D = 1746


def _make_weekly_provider(weekly_arr: np.ndarray):
    n_weeks = weekly_arr.shape[0]

    def _prov(t: int, h: int) -> np.ndarray:
        w = min(max(t // 7, 0), n_weeks - 1)
        mat = weekly_arr[w]
        if h <= mat.shape[1]:
            return mat[:, :h]
        return np.tile(mat[:, -7:], (1, int(np.ceil(h / 7))))[:, :h]

    return _prov


def _paired_block_ci(daily_a: np.ndarray, daily_b: np.ndarray, block_len: int = 7, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Paired OVERLAPPING moving-block bootstrap CI (Kunsch 1989) for sum(daily_a) - sum(daily_b)."""
    diff = np.asarray(daily_a, dtype=np.float64) - np.asarray(daily_b, dtype=np.float64)
    t_len = len(diff)
    if t_len < block_len:
        raise ValueError(f"Series length ({t_len}) must be >= block_len ({block_len}).")
    obs_diff = float(np.sum(diff))
    # Build all overlapping contiguous blocks of length block_len
    windows = np.lib.stride_tricks.sliding_window_view(diff, window_shape=block_len)
    n_windows = windows.shape[0]
    n_draw = int(np.ceil(t_len / block_len))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_windows, size=(n_boot, n_draw))
    # Concatenate sampled overlapping windows and trim to exact t_len days
    boot_paths = windows[idx].reshape(n_boot, n_draw * block_len)[:, :t_len]
    boot_sums = np.sum(boot_paths, axis=1)
    return {
        "observed_diff_dollars": round(obs_diff, 2),
        "block_len_days": block_len,
        "block_scheme": "overlapping_moving_block",
        "n_overlapping_windows": int(n_windows),
        "n_draws_per_replicate": n_draw,
        "n_boot": n_boot,
        "ci95_low_dollars": round(float(np.quantile(boot_sums, 0.025)), 2),
        "ci95_high_dollars": round(float(np.quantile(boot_sums, 0.975)), 2),
        "prob_a_cheaper": round(float(np.mean(boot_sums < 0.0)), 4),
    }


def _run_cell(
    y_sim: np.ndarray,
    prices: np.ndarray,
    params: InventoryPolicyParams,
    hist_mean: np.ndarray,
    hist_std: np.ndarray,
    forecast_prov,
    pools_by_cutoff: dict[int, CumulativeResidualPool],
    policy_type: str,  # "rs" | "rss_eoq" | "rss_no_eoq" | "fixed_rop_eoq"
    ss_mode: str,  # "none" | "normal" | "empirical_block"
    resid_daily_std_by_cutoff: dict[int, np.ndarray],
) -> tuple[dict[str, Any], np.ndarray]:
    """Execute one exact factorial cell and return compact metrics + 112d daily relevant cost vector."""
    n_skus = y_sim.shape[0]
    p_days = compute_protection_days(params.lead_time_days, params.review_period_days)
    costs = derive_sku_costs(prices, params)
    max_ss = np.maximum(hist_mean * 45.0, hist_std * 6.0)
    eoq_q = compute_eoq_order_qty(hist_mean, costs.fixed_ordering_cost, costs.holding_per_day, 7.0, 28.0)
    cycle_no_eoq = hist_mean * float(params.review_period_days)

    def _get_ss(t: int, mu_p: np.ndarray) -> np.ndarray:
        if ss_mode == "none":
            return np.zeros(n_skus, dtype=np.float64)
        cutoff = 56 if t < 84 else (84 if t < 112 else (112 if t < 140 else 140))
        if ss_mode == "normal":
            sd = hist_std if t < 56 else resid_daily_std_by_cutoff[cutoff]
            return compute_normal_safety_stock(sd, p_days, params.target_service_level, max_ss)
        # empirical_block (strictly causal expanding pool; normal fallback during t < 56 warm-up)
        if t < 56:
            return np.maximum(float(norm.ppf(params.target_service_level)) * hist_std * np.sqrt(max(p_days, 1)), 0.0)
        return np.minimum(pools_by_cutoff[cutoff].empirical_safety_stock_quantile(p_days, params.target_service_level, mu_p), max_ss)

    def _order_fn(t: int, oh, oo, bo, inv_pos):
        if policy_type == "fixed_rop_eoq":
            ss = _get_ss(t, hist_mean * p_days)
            rop = hist_mean * p_days + ss
            return np.where(inv_pos <= rop, np.maximum(eoq_q, cycle_no_eoq), 0.0)
        mu_p = np.sum(np.maximum(forecast_prov(t, p_days), 0.0), axis=1)
        ss = _get_ss(t, mu_p)
        s_level = mu_p + ss
        if policy_type == "rs":
            return np.maximum(s_level - inv_pos, 0.0)
        lot = eoq_q if policy_type == "rss_eoq" else cycle_no_eoq
        return np.where(inv_pos <= s_level, np.maximum(s_level + lot - inv_pos, 0.0), 0.0)

    res = simulate_panel_vectorized(
        demand=y_sim,
        retail_prices=prices,
        params=params,
        order_fn=_order_fn,
        initial_on_hand=np.round(hist_mean * params.initial_days_of_supply),
        record_daily_totals=True,
        assert_conservation=False,
    )
    dt = res["daily_totals"]
    daily_rel_cost = np.array([r["holding_cost"] + r["ordering_cost"] + r["shortage_cost"] for r in dt], dtype=np.float64)
    m = res["metrics"]
    out = {
        "total_relevant_cost": m["total_relevant_cost"],
        "holding_cost": m["holding_cost"],
        "ordering_cost": m["ordering_cost"],
        "stockout_cost": m["stockout_cost"],
        "hold_plus_short_cost": round(m["holding_cost"] + m["stockout_cost"], 2),
        "fill_rate": m["fill_rate"],
        "cycle_service_level": m["cycle_service_level"],
        "avg_on_hand_inventory": m["avg_on_hand_inventory"],
        "order_count": m["order_count"],
        "total_order_qty": m["total_order_qty"],
        "units_short": m["units_short"],
        "stockout_day_rate": m["stockout_day_rate"],
    }
    return out, daily_rel_cost


def _exact_shapley_3(v: dict[tuple[int, int, int], float], names: tuple[str, str, str]) -> dict[str, Any]:
    """Exact order-independent 3-player Shapley values from a COMPLETE 2^3=8 experimental cube.

    Weights for player i's marginal contribution when subset S has size |S|:
      |S|=0 -> 2/6 (1/3), |S|=1 -> 1/6, |S|=2 -> 2/6 (1/3).
    """
    needed = {(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)}
    if set(v.keys()) != needed:
        raise ValueError(f"Incomplete 2^3 cube for Shapley attribution: missing {needed - set(v.keys())}")
    total = v[(1, 1, 1)] - v[(0, 0, 0)]
    phi: dict[str, float] = {}
    for p_idx, p_name in enumerate(names):
        acc = 0.0
        for s_bits in needed:
            if s_bits[p_idx] == 1:
                continue
            s_size = sum(s_bits)
            w = 1.0 / 3.0 if s_size in (0, 2) else 1.0 / 6.0
            s_with = list(s_bits)
            s_with[p_idx] = 1
            acc += w * (v[tuple(s_with)] - v[s_bits])
        phi[p_name] = round(acc, 2)
    phi_sum = round(sum(phi.values()), 2)
    if not math.isfinite(phi_sum) or not math.isfinite(total) or abs(phi_sum - total) > 0.05:
        raise ValueError(f"Shapley efficiency check failed: {phi_sum} != {total}")
    return {
        "players": list(names),
        "total_delta_dollars": round(total, 2),
        "shapley_values_dollars": phi,
        "shapley_sum_dollars": phi_sum,
        "shapley_share_of_abs_sum_pct": {
            k: round(abs(val) / max(sum(abs(x) for x in phi.values()), 1e-9) * 100.0, 2)
            for k, val in phi.items()
        },
        "efficiency_verified": True,
        "method": "exact_3player_shapley_complete_2x2x2_cube",
    }


def main() -> None:
    cfg = load_data_config()
    logger = configure_logging("run_phase6d_attribution")
    t0 = time.perf_counter()
    roll_dir = cfg.root / "data" / "interim" / "phase6_rolling"

    meta_sub3 = pd.read_parquet(roll_dir / "meta_sub3.parquet")
    y_sim = np.load(roll_dir / "y_sim_168.npy").astype(np.float64)
    prices = np.load(roll_dir / "origin_prices_d1745.npy").astype(np.float64)
    hist_mean = np.load(roll_dir / "hist_mean_d1745.npy").astype(np.float64)
    hist_std = np.load(roll_dir / "hist_std_d1745.npy").astype(np.float64)
    regimes = np.load(roll_dir / "regimes_d1745.npy", allow_pickle=False).astype(str)
    store_ids = meta_sub3["store_id"].to_numpy()

    forecasters = {
        "seasonal_naive_7": (np.load(roll_dir / "weekly_snaive7.npy").astype(np.float64), np.load(roll_dir / "oof_snaive7_168.npy").astype(np.float64)),
        "moving_average_28": (np.load(roll_dir / "weekly_ma28.npy").astype(np.float64), np.load(roll_dir / "oof_ma28_168.npy").astype(np.float64)),
        "seasonal_tsb_7": (np.load(roll_dir / "weekly_stsb7.npy").astype(np.float64), np.load(roll_dir / "oof_stsb7_168.npy").astype(np.float64)),
        "lgbm_direct_3bucket": (np.load(roll_dir / "weekly_lgbm.npy").astype(np.float64), np.load(roll_dir / "oof_lgbm_168.npy").astype(np.float64)),
    }

    base_params = InventoryPolicyParams(
        mode="lost_sales",
        lead_time_days=7,
        review_period_days=7,
        review_offset=6,
        target_service_level=0.90,
        assumed_gross_margin=0.30,
        annual_holding_rate=0.25,
        fixed_ordering_cost=2.00,
        warm_up_days=WARMUP_DAYS,
        initial_days_of_supply=14.0,
    )

    matrix: list[dict[str, Any]] = []
    daily_series: dict[str, np.ndarray] = {}

    for fname, (w_arr, oof_arr) in forecasters.items():
        logger.info("Running attribution cells for forecast=%s ...", fname)
        prov = _make_weekly_provider(w_arr)
        pools = {
            c: CumulativeResidualPool(y_sim[:, :c], oof_arr[:, :c], store_ids=store_ids, regimes=regimes)
            for c in (56, 84, 112, 140)
        }
        resid_sds = {
            c: np.std(y_sim[:, :c] - oof_arr[:, :c], axis=1, ddof=1)
            for c in (56, 84, 112, 140)
        }
        for pol in ("rs", "rss_no_eoq", "rss_eoq"):
            for ssm in ("none", "normal", "empirical_block"):
                key = f"{fname}|{pol}|{ssm}"
                met, dc = _run_cell(y_sim, prices, base_params, hist_mean, hist_std, prov, pools, pol, ssm, resid_sds)
                matrix.append({"forecast": fname, "policy_type": pol, "safety_stock": ssm, "fixed_order_fee": 2.00, **met})
                daily_series[key] = dc

    # Fixed ROP/EOQ anchor using static historical mean
    empty_pools: dict[int, CumulativeResidualPool] = {}
    empty_sds = {c: hist_std for c in (56, 84, 112, 140)}
    for ssm in ("none", "normal"):
        key = f"static_hist_mean|fixed_rop_eoq|{ssm}"
        met, dc = _run_cell(y_sim, prices, base_params, hist_mean, hist_std, None, empty_pools, "fixed_rop_eoq", ssm, empty_sds)
        matrix.append({"forecast": "static_hist_mean", "policy_type": "fixed_rop_eoq", "safety_stock": ssm, "fixed_order_fee": 2.00, **met})
        daily_series[key] = dc

    # Fixed order fee sensitivity ($0.00, $0.25, $2.00) with paired moving-block CIs!
    fee_sensitivity: list[dict[str, Any]] = []
    fee_daily_series: dict[str, np.ndarray] = {}
    for fee in (0.0, 0.25, 2.00):
        fp = InventoryPolicyParams(**{**base_params.to_dict(), "fixed_ordering_cost": fee})
        for fname in ("seasonal_naive_7", "seasonal_tsb_7", "lgbm_direct_3bucket"):
            w_arr, oof_arr = forecasters[fname]
            prov = _make_weekly_provider(w_arr)
            pools = {c: CumulativeResidualPool(y_sim[:, :c], oof_arr[:, :c], store_ids=store_ids, regimes=regimes) for c in (56, 84, 112, 140)}
            resid_sds = {c: np.std(y_sim[:, :c] - oof_arr[:, :c], axis=1, ddof=1) for c in (56, 84, 112, 140)}
            for pol in ("rs", "rss_eoq"):
                met, dc = _run_cell(y_sim, prices, fp, hist_mean, hist_std, prov, pools, pol, "empirical_block", resid_sds)
                fee_sensitivity.append({"fixed_order_fee": fee, "forecast": fname, "policy_type": pol, **met})
                fee_daily_series[f"{fee:.2f}|{fname}|{pol}"] = dc

    fee_sensitivity_cis: dict[str, dict[str, Any]] = {}
    for fee in (0.0, 0.25, 2.00):
        for pol in ("rs", "rss_eoq"):
            lg = fee_daily_series[f"{fee:.2f}|lgbm_direct_3bucket|{pol}"]
            for base_f in ("seasonal_naive_7", "seasonal_tsb_7"):
                bs = fee_daily_series[f"{fee:.2f}|{base_f}|{pol}"]
                ci = _paired_block_ci(lg, bs)
                base_tot = float(np.sum(bs))
                ci["observed_diff_pct"] = round(ci["observed_diff_dollars"] / base_tot * 100.0, 2) if base_tot > 0 else 0.0
                fee_sensitivity_cis[f"fee_{fee:.2f}|{pol}|lgbm_minus_{base_f}"] = ci

    # Headline decomposition: SN7 | (R,S) | normal  ->  LGBM | (R,s,S)+EOQ | empirical_block
    by_key = {f"{r['forecast']}|{r['policy_type']}|{r['safety_stock']}": r for r in matrix}
    effects = {
        "forecast_effect_under_rs_normal_lgbm_minus_sn7": _paired_block_ci(
            daily_series["lgbm_direct_3bucket|rs|normal"], daily_series["seasonal_naive_7|rs|normal"]
        ),
        "forecast_effect_under_rss_eoq_block_lgbm_minus_sn7": _paired_block_ci(
            daily_series["lgbm_direct_3bucket|rss_eoq|empirical_block"], daily_series["seasonal_naive_7|rss_eoq|empirical_block"]
        ),
        "forecast_effect_under_rss_eoq_block_lgbm_minus_ma28": _paired_block_ci(
            daily_series["lgbm_direct_3bucket|rss_eoq|empirical_block"], daily_series["moving_average_28|rss_eoq|empirical_block"]
        ),
        "forecast_effect_under_rss_eoq_block_lgbm_minus_stsb7": _paired_block_ci(
            daily_series["lgbm_direct_3bucket|rss_eoq|empirical_block"], daily_series["seasonal_tsb_7|rss_eoq|empirical_block"]
        ),
        "policy_batching_effect_lgbm_rss_eoq_minus_rs_block": _paired_block_ci(
            daily_series["lgbm_direct_3bucket|rss_eoq|empirical_block"], daily_series["lgbm_direct_3bucket|rs|empirical_block"]
        ),
        "eoq_effect_lgbm_rss_eoq_minus_rss_no_eoq_block": _paired_block_ci(
            daily_series["lgbm_direct_3bucket|rss_eoq|empirical_block"], daily_series["lgbm_direct_3bucket|rss_no_eoq|empirical_block"]
        ),
        "safety_stock_effect_lgbm_rss_eoq_block_minus_none": _paired_block_ci(
            daily_series["lgbm_direct_3bucket|rss_eoq|empirical_block"], daily_series["lgbm_direct_3bucket|rss_eoq|none"]
        ),
        "safety_stock_effect_lgbm_rss_eoq_block_minus_normal": _paired_block_ci(
            daily_series["lgbm_direct_3bucket|rss_eoq|empirical_block"], daily_series["lgbm_direct_3bucket|rss_eoq|normal"]
        ),
        "total_combined_lgbm_rss_eoq_block_minus_sn7_rs_normal": _paired_block_ci(
            daily_series["lgbm_direct_3bucket|rss_eoq|empirical_block"], daily_series["seasonal_naive_7|rs|normal"]
        ),
    }

    # Path attribution summing cleanly to total delta (SN7|rs|normal -> LGBM|rss_eoq|block)
    c_start = by_key["seasonal_naive_7|rs|normal"]["total_relevant_cost"]
    c_pol = by_key["seasonal_naive_7|rss_eoq|normal"]["total_relevant_cost"]
    c_ss = by_key["seasonal_naive_7|rss_eoq|empirical_block"]["total_relevant_cost"]
    c_end = by_key["lgbm_direct_3bucket|rss_eoq|empirical_block"]["total_relevant_cost"]
    total_delta = c_end - c_start

    # Reverse path (forecast first, then policy, then SS) to expose interaction effects!
    c_r_fc = by_key["lgbm_direct_3bucket|rs|normal"]["total_relevant_cost"]
    c_r_pol = by_key["lgbm_direct_3bucket|rss_eoq|normal"]["total_relevant_cost"]

    step1_pol_sn7 = round(c_pol - c_start, 2)
    step2_ss_fwd = round(c_ss - c_pol, 2)
    step3_fc_fwd = round(c_end - c_ss, 2)
    step1_fc_rev = round(c_r_fc - c_start, 2)
    step2_pol_rev = round(c_r_pol - c_r_fc, 2)
    step3_ss_rev = round(c_end - c_r_pol, 2)
    ci_200_sn7 = effects["forecast_effect_under_rss_eoq_block_lgbm_minus_sn7"]
    ci_000_sn7 = fee_sensitivity_cis["fee_0.00|rss_eoq|lgbm_minus_seasonal_naive_7"]
    ci_025_sn7 = fee_sensitivity_cis["fee_0.25|rss_eoq|lgbm_minus_seasonal_naive_7"]
    ci_000_stsb = fee_sensitivity_cis["fee_0.00|rss_eoq|lgbm_minus_seasonal_tsb_7"]
    ci_025_stsb = fee_sensitivity_cis["fee_0.25|rss_eoq|lgbm_minus_seasonal_tsb_7"]

    fwd_abs = {"policy_eoq": abs(step1_pol_sn7), "safety_stock": abs(step2_ss_fwd), "forecast": abs(step3_fc_fwd)}
    rev_abs = {"policy_eoq": abs(step2_pol_rev), "safety_stock": abs(step3_ss_rev), "forecast": abs(step1_fc_rev)}
    fwd_top_val = max(fwd_abs.values())
    rev_top_val = max(rev_abs.values())
    fwd_winners = [k for k, v in fwd_abs.items() if abs(v - fwd_top_val) <= 1e-2]
    rev_winners = [k for k, v in rev_abs.items() if abs(v - rev_top_val) <= 1e-2]
    factor_labels = {
        "policy_eoq": "Inventory policy / EOQ batching",
        "safety_stock": "Safety-stock method",
        "forecast": "Forecast quality",
    }
    if len(fwd_winners) == 1 and fwd_winners == rev_winners:
        driver_label = f"{factor_labels[fwd_winners[0]]} is the PRIMARY driver"
    else:
        driver_label = (
            f"Attribution is mixed/order-dependent (forward top: {', '.join(factor_labels[k] for k in fwd_winners)}; "
            f"reverse top: {', '.join(factor_labels[k] for k in rev_winners)})"
        )
    ci_200_sig = "statistically distinguishable" if (ci_200_sn7["ci95_low_dollars"] > 0 or ci_200_sn7["ci95_high_dollars"] < 0) else "statistically indistinguishable"
    dynamic_conclusion = (
        f"{driver_label} of the {total_delta / c_start * 100.0:+.2f}% headline cost delta at $2.00/line fee "
        f"(policy/EOQ: ${step1_pol_sn7:,.2f} fwd / ${step2_pol_rev:,.2f} rev; "
        f"safety stock: ${step2_ss_fwd:,.2f} fwd / ${step3_ss_rev:,.2f} rev; "
        f"forecast: ${step3_fc_fwd:,.2f} fwd / ${step1_fc_rev:,.2f} rev). "
        f"At $2.00/line under (R,s,S)+EOQ, LightGBM minus SN7 is ${ci_200_sn7['observed_diff_dollars']:+,.2f} "
        f"(95% MBB CI [${ci_200_sn7['ci95_low_dollars']:,.2f}, ${ci_200_sn7['ci95_high_dollars']:,.2f}], "
        f"P<0={ci_200_sn7['prob_a_cheaper']:.3f}; {ci_200_sig}). "
        f"At lower per-line fees under (R,s,S)+EOQ: $0.00 LGBM vs SN7 {ci_000_sn7['observed_diff_pct']:+.2f}% "
        f"(CI [${ci_000_sn7['ci95_low_dollars']:,.2f}, ${ci_000_sn7['ci95_high_dollars']:,.2f}]), "
        f"vs STSB-7 {ci_000_stsb['observed_diff_pct']:+.2f}% "
        f"(CI [${ci_000_stsb['ci95_low_dollars']:,.2f}, ${ci_000_stsb['ci95_high_dollars']:,.2f}]); "
        f"$0.25 LGBM vs SN7 {ci_025_sn7['observed_diff_pct']:+.2f}% "
        f"(CI [${ci_025_sn7['ci95_low_dollars']:,.2f}, ${ci_025_sn7['ci95_high_dollars']:,.2f}]), "
        f"vs STSB-7 {ci_025_stsb['observed_diff_pct']:+.2f}% "
        f"(CI [${ci_025_stsb['ci95_low_dollars']:,.2f}, ${ci_025_stsb['ci95_high_dollars']:,.2f}])."
    )

    decomposition = {
        "start_policy": "seasonal_naive_7 | (R, S) | normal SS",
        "start_cost": c_start,
        "end_policy": "lgbm_direct_3bucket | (R, s, S) + EOQ | empirical block SS",
        "end_cost": c_end,
        "total_delta_dollars": round(total_delta, 2),
        "total_delta_pct": round(total_delta / c_start * 100.0, 2),
        "path_policy_then_ss_then_forecast": {
            "step1_policy_eoq_batching": step1_pol_sn7,
            "step2_empirical_block_ss": step2_ss_fwd,
            "step3_lgbm_forecast": step3_fc_fwd,
        },
        "path_forecast_then_policy_then_ss": {
            "step1_lgbm_forecast": step1_fc_rev,
            "step2_policy_eoq_batching": step2_pol_rev,
            "step3_empirical_block_ss": step3_ss_rev,
        },
        "primary_driver_conclusion": dynamic_conclusion,
    }

    # Exact order-independent 3-player Shapley attribution (COMPLETE 2^3=8 measured cubes ONLY!)
    # Cube 1: Headline decomposition (SN7->LGBM) x ((R,S)->(R,s,S)+EOQ) x (normal->empirical_block)
    cube_headline = {
        (0, 0, 0): by_key["seasonal_naive_7|rs|normal"]["total_relevant_cost"],
        (1, 0, 0): by_key["lgbm_direct_3bucket|rs|normal"]["total_relevant_cost"],
        (0, 1, 0): by_key["seasonal_naive_7|rss_eoq|normal"]["total_relevant_cost"],
        (0, 0, 1): by_key["seasonal_naive_7|rs|empirical_block"]["total_relevant_cost"],
        (1, 1, 0): by_key["lgbm_direct_3bucket|rss_eoq|normal"]["total_relevant_cost"],
        (1, 0, 1): by_key["lgbm_direct_3bucket|rs|empirical_block"]["total_relevant_cost"],
        (0, 1, 1): by_key["seasonal_naive_7|rss_eoq|empirical_block"]["total_relevant_cost"],
        (1, 1, 1): by_key["lgbm_direct_3bucket|rss_eoq|empirical_block"]["total_relevant_cost"],
    }
    shapley_headline = _exact_shapley_3(cube_headline, ("forecast_lgbm_vs_sn7", "policy_rss_eoq_vs_rs", "ss_block_vs_normal"))

    # Cube 2: EOQ vs safety-stock vs forecast inside (R,s,S)
    cube_eoq = {
        (0, 0, 0): by_key["seasonal_naive_7|rss_no_eoq|normal"]["total_relevant_cost"],
        (1, 0, 0): by_key["lgbm_direct_3bucket|rss_no_eoq|normal"]["total_relevant_cost"],
        (0, 1, 0): by_key["seasonal_naive_7|rss_eoq|normal"]["total_relevant_cost"],
        (0, 0, 1): by_key["seasonal_naive_7|rss_no_eoq|empirical_block"]["total_relevant_cost"],
        (1, 1, 0): by_key["lgbm_direct_3bucket|rss_eoq|normal"]["total_relevant_cost"],
        (1, 0, 1): by_key["lgbm_direct_3bucket|rss_no_eoq|empirical_block"]["total_relevant_cost"],
        (0, 1, 1): by_key["seasonal_naive_7|rss_eoq|empirical_block"]["total_relevant_cost"],
        (1, 1, 1): by_key["lgbm_direct_3bucket|rss_eoq|empirical_block"]["total_relevant_cost"],
    }
    shapley_eoq = _exact_shapley_3(cube_eoq, ("forecast_lgbm_vs_sn7", "eoq_on_vs_off", "ss_block_vs_normal"))

    # Cube 3: Order-fee interaction cube ($0.00 -> $2.00) x ((R,S)->(R,s,S)+EOQ) x (SN7->LGBM) under empirical_block
    fee_by_key = {(r["fixed_order_fee"], r["forecast"], r["policy_type"]): r["total_relevant_cost"] for r in fee_sensitivity}
    cube_fee = {
        (0, 0, 0): fee_by_key[(0.0, "seasonal_naive_7", "rs")],
        (1, 0, 0): fee_by_key[(0.0, "lgbm_direct_3bucket", "rs")],
        (0, 1, 0): fee_by_key[(0.0, "seasonal_naive_7", "rss_eoq")],
        (0, 0, 1): fee_by_key[(2.0, "seasonal_naive_7", "rs")],
        (1, 1, 0): fee_by_key[(0.0, "lgbm_direct_3bucket", "rss_eoq")],
        (1, 0, 1): fee_by_key[(2.0, "lgbm_direct_3bucket", "rs")],
        (0, 1, 1): fee_by_key[(2.0, "seasonal_naive_7", "rss_eoq")],
        (1, 1, 1): fee_by_key[(2.0, "lgbm_direct_3bucket", "rss_eoq")],
    }
    shapley_fee_interaction = _exact_shapley_3(cube_fee, ("forecast_lgbm_vs_sn7", "policy_rss_eoq_vs_rs", "order_fee_2_vs_0"))

    # Distinguish original Phase 6A benchmark (-47.15%) vs matched attribution (-44.52%)
    p6a_path = cfg.benchmarks_dir / "phase6a_inventory_simulation.json"
    baseline_reconciliation = None
    if p6a_path.exists():
        p6a = json.loads(p6a_path.read_text(encoding="utf-8"))
        p6a_sn7 = p6a["primary_multi_cycle_pre_holdout"]["lost_sales"]["seasonal_naive_7"]["total_relevant_cost"]
        p6a_ss = p6a["primary_multi_cycle_pre_holdout"]["lost_sales"]["ss_policy"]["total_relevant_cost"]
        baseline_reconciliation = {
            "phase6a_sn7_cost": p6a_sn7,
            "phase6a_ss_policy_cost": p6a_ss,
            "phase6a_reduction_pct": round((p6a_ss - p6a_sn7) / p6a_sn7 * 100.0, 2),
            "phase6a_baseline_note": "Original Phase 6A benchmark used historical sales std for SN7 safety stock (higher ordering & shortage cost).",
            "phase6d_matched_sn7_cost": c_start,
            "phase6d_ss_policy_cost": c_end,
            "phase6d_reduction_pct": round(total_delta / c_start * 100.0, 2),
            "phase6d_baseline_note": "Matched attribution gives SN7 its OWN expanding out-of-fold residual std (identical methodology to LightGBM).",
        }

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": current_git_commit(),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "design": {
            "stores": list(SUB3_STORES),
            "n_skus": int(y_sim.shape[0]),
            "warm_up_days": WARMUP_DAYS,
            "eval_days": 112,
            "eval_window_d": [1802, 1913],
            "params": base_params.to_dict(),
            "protection_period_days": 13,
            "bootstrap_method": "overlapping_moving_block_7d_1000_replicates",
            "note": "Each forecaster uses its OWN strictly causal expanding OOF residual pool (no cross-model residual borrowing).",
        },
        "baseline_reconciliation": baseline_reconciliation,
        "shapley_attribution": {
            "headline_cube": shapley_headline,
            "eoq_cube_within_rss": shapley_eoq,
            "order_fee_interaction_cube": shapley_fee_interaction,
        },
        "factorial_matrix": matrix,
        "fixed_order_fee_sensitivity": fee_sensitivity,
        "fee_sensitivity_paired_cis": fee_sensitivity_cis,
        "paired_block_bootstrap_effects": effects,
        "headline_decomposition": decomposition,
    }
    out = cfg.benchmarks_dir / "phase6d_policy_attribution.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved %s in %.2fs | total_delta=$%.2f", out.name, report["duration_sec"], total_delta)


if __name__ == "__main__":
    main()
