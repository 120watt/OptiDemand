"""RC2-C34: Independently verify & recompute corrected M5 Phase 6 inventory timing.

Does NOT modify any frozen `phase6*` script or artifact. Writes separately versioned:
  - `artifacts/benchmarks/rc2_c34_full30k_112d.json` (all 30,490 SKUs × 112d, 10 stores)
  - `artifacts/benchmarks/rc2_c34_attribution.json` (9,147 SKUs × 112d, 3-store factorial + exact Shapley)

Root cause of RC2-C34:
  In `build_phase6_rolling_forecasts.py`, `WEEKLY_ORIGINS = (1745, 1752, ..., 1906)` (`w_idx = 0..23`),
  where slice `wa[w_idx, :, :h]` predicts days `[origin+1 .. origin+h]`.
  In the frozen Phase 6 scripts (`run_phase6_experiments.py`, `run_phase6d_attribution.py`,
  `run_phase6d_full30k_112d.py`), review_offset=6 (end of `t=6, 13, 20, ..., 160`, i.e. `d_1752, d_1759,
  ..., d_1906`) indexed `w_i = t // 7` instead of `w_i = (t + 1) // 7` (with offset advancement if beyond `w=23`).
  Example at first eval review `t=62` (`d_1808`):
    - Frozen buggy index:    `62 // 7 = 8` -> origin `d_1801` -> window `d_1802..d_1814` (7 days early!)
    - Corrected index:       `(62+1) // 7 = 9` -> origin `d_1808` -> window `d_1809..d_1821` (exact!)
  Note: `oof_arr = concat(w_arr[w, :, :7])` starts at `w=0` (`d_1746..d_1752`) and was ALREADY aligned 1:1
  with `y_sim[:, 0..167]`. Zero future-target leakage occurred in either version; cached 30 shards are valid
  and strictly `<= d_1913`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

from optidemand.data.config import load_data_config
from optidemand.evaluation.metrics import compute_demand_regimes_origin, load_store_meta_and_wide
from optidemand.evaluation.registry import current_git_commit
from optidemand.features.splits import HORIZON_BUCKETS, TRAIN_END_D
from optidemand.forecasting.baselines import predict_baseline
from optidemand.forecasting.hurdle import seasonal_tsb_7
from optidemand.inventory.config import InventoryPolicyParams, derive_sku_costs
from optidemand.inventory.monte_carlo import CumulativeResidualPool
from optidemand.inventory.policies import (
    compute_eoq_order_qty,
    compute_normal_safety_stock,
    compute_protection_days,
)
from optidemand.inventory.simulator import simulate_panel_vectorized
from optidemand.utils.logging_config import configure_logging
from optidemand.utils.resources import ResourceMonitor, atomic_write_json, take_system_snapshot

ALL_STORES: tuple[str, ...] = ("CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3")
SUB3_STORES: tuple[str, ...] = ("CA_1", "TX_2", "WI_2")
WEEKLY_ORIGINS: tuple[int, ...] = tuple(1745 + 7 * w for w in range(24))
SIM_START_D = 1746
SIM_END_D = 1913
SIM_DAYS = SIM_END_D - SIM_START_D + 1  # 168
WARMUP_DAYS = 56
REQUIRED_POLICIES = (
    "snaive7_rs",
    "snaive7_rss_eoq",
    "stsb7_rss_eoq",
    "lgbm_rs_block",
    "lgbm_rss_eoq_block",
)
REQUIRED_METRIC_KEYS = (
    "total_demand",
    "fulfilled_immediate",
    "lost_sales",
    "units_short",
    "holding_cost",
    "ordering_cost",
    "stockout_cost",
    "total_relevant_cost",
    "fill_rate",
    "cycle_service_level",
    "eval_cycles_count",
    "stockout_day_rate",
    "order_count",
    "total_order_qty",
    "avg_on_hand_inventory",
)


def weekly_forecast_slice_corrected(weekly_arr: np.ndarray, t: int, h: int) -> np.ndarray:
    """Exact EOD-order forecast slice predicting `[SIM_START_D + t + 1 .. SIM_START_D + t + h]`.

    Uses the latest weekly origin `<= SIM_START_D + t` (which is `t` itself on review_offset=6!),
    and advances the column offset if `t + 1` extends past the final weekly origin (`w=23`, `d_1906`).
    """
    n_weeks, n_skus, h_max = weekly_arr.shape
    target_start_d = SIM_START_D + t + 1
    # Latest origin_d <= target_start_d - 1 (= SIM_START_D + t)
    w_idx = min(max((t + 1) // 7, 0), n_weeks - 1)
    origin_d = WEEKLY_ORIGINS[w_idx]
    offset = (target_start_d - (origin_d + 1))
    assert offset >= 0, f"Future leak: origin_d={origin_d} > decision_d={SIM_START_D + t}"
    assert origin_d <= TRAIN_END_D, f"Holdout origin leaked: {origin_d}"
    mat = weekly_arr[w_idx]
    if offset + h <= h_max:
        return mat[:, offset : offset + h]
    parts = []
    if offset < h_max:
        parts.append(mat[:, offset:])
    need = h - sum(p.shape[1] for p in parts)
    if need > 0:
        # Causal weekday repeat from this same origin's earliest available 7-day block
        tail = np.tile(mat[:, :7], (1, int(np.ceil(need / 7))))[:, :need]
        parts.append(tail)
    return np.concatenate(parts, axis=1)


def _paired_block_ci(
    daily_a: np.ndarray, daily_b: np.ndarray, block_len: int = 7, n_boot: int = 1000, seed: int = 42
) -> dict[str, Any]:
    diff = np.asarray(daily_a, dtype=np.float64) - np.asarray(daily_b, dtype=np.float64)
    t_len = len(diff)
    obs_diff = float(np.sum(diff))
    windows = np.lib.stride_tricks.sliding_window_view(diff, window_shape=block_len)
    n_draw = int(np.ceil(t_len / block_len))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, windows.shape[0], size=(n_boot, n_draw))
    boot_sums = np.sum(windows[idx].reshape(n_boot, n_draw * block_len)[:, :t_len], axis=1)
    base_tot = float(np.sum(daily_b))
    return {
        "observed_diff_dollars": round(obs_diff, 2),
        "observed_diff_pct": round(obs_diff / base_tot * 100.0, 2) if base_tot > 0 else None,
        "block_len_days": block_len,
        "block_scheme": "overlapping_moving_block",
        "n_overlapping_windows": int(windows.shape[0]),
        "n_boot": n_boot,
        "ci95_low_dollars": round(float(np.quantile(boot_sums, 0.025)), 2),
        "ci95_high_dollars": round(float(np.quantile(boot_sums, 0.975)), 2),
        "prob_a_cheaper": round(float(np.mean(boot_sums < 0.0)), 4),
    }


def _exact_shapley_3(cube: dict[tuple[int, int, int], float], names: tuple[str, str, str]) -> dict[str, Any]:
    """Exact 3-player Shapley decomposition over a complete 2^3=8 factorial cube."""
    vals = [0.0, 0.0, 0.0]
    for i in range(3):
        others = [j for j in range(3) if j != i]
        for mask in range(4):
            s_size = (mask & 1) + ((mask >> 1) & 1)
            weight = math.factorial(s_size) * math.factorial(3 - s_size - 1) / math.factorial(3)
            s_key = [0, 0, 0]
            s_key[others[0]] = mask & 1
            s_key[others[1]] = (mask >> 1) & 1
            v_without = cube[tuple(s_key)]
            s_key[i] = 1
            v_with = cube[tuple(s_key)]
            vals[i] += weight * (v_with - v_without)
    total_delta = cube[(1, 1, 1)] - cube[(0, 0, 0)]
    abs_sum = sum(abs(v) for v in vals)
    return {
        "total_delta_dollars": round(total_delta, 2),
        "efficiency_verified": abs(sum(vals) - total_delta) <= 0.05,
        "shapley_values_dollars": {names[i]: round(vals[i], 2) for i in range(3)},
        "shapley_share_of_abs_sum_pct": {
            names[i]: round(abs(vals[i]) / abs_sum * 100.0, 2) if abs_sum > 0 else 0.0 for i in range(3)
        },
    }


def _verify_timing_fixture() -> dict[str, Any]:
    """Deterministic date-coded ramp proving frozen t//7 was 7d early and (t+1)//7 is exact."""
    fake = np.zeros((24, 1, 28), dtype=np.float64)
    for w_idx, origin_d in enumerate(WEEKLY_ORIGINS):
        for h in range(1, 29):
            fake[w_idx, 0, h - 1] = float(origin_d + h)
    # First eval review: t=62 -> d_1808; required P=13 window is d_1809..d_1821
    buggy = fake[62 // 7, 0, :13]
    fixed = weekly_forecast_slice_corrected(fake, 62, 13)[0]
    expected = np.arange(1809.0, 1822.0)
    assert np.array_equal(buggy, np.arange(1802.0, 1815.0)), f"Unexpected buggy slice: {buggy}"
    assert np.array_equal(fixed, expected), f"Unexpected fixed slice: {fixed}"
    # Final non-boundary review: t=160 -> d_1906; required window d_1907..d_1919
    fixed_last = weekly_forecast_slice_corrected(fake, 160, 13)[0]
    assert np.array_equal(fixed_last, np.arange(1907.0, 1920.0))
    return {
        "review_d": 1808,
        "buggy_window": [int(buggy[0]), int(buggy[-1])],
        "corrected_window": [int(fixed[0]), int(fixed[-1])],
        "expected_window": [1809, 1821],
        "shift_days_fixed": 7,
        "fixture_passed": True,
    }


def _eval_store_corrected(sid: str, roll_dir: Path, cfg) -> dict[str, Any]:
    meta_s, sales_w, price_w, active_w = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir,
        cfg.dataset.dim_items_parquet,
        cfg.dataset.dim_stores_parquet,
        max_d_num=TRAIN_END_D,
        store_ids=[sid],
    )
    n_items = len(meta_s)
    y_sim = sales_w[:, SIM_START_D - 1 : SIM_END_D].astype(np.float64)
    p_hist = price_w[:, : SIM_START_D - 1]
    prices = np.empty(n_items, dtype=np.float64)
    for i in range(n_items):
        fin = np.flatnonzero(np.isfinite(p_hist[i]) & (p_hist[i] > 0.0))
        prices[i] = float(p_hist[i, fin[-1]]) if fin.size > 0 else 2.50
    valid_p = prices > 0
    if np.any(valid_p):
        med_p = float(np.median(prices[valid_p]))
        prices = np.where(valid_p, prices, med_p)

    tail_s = sales_w[:, SIM_START_D - 91 : SIM_START_D - 1].astype(np.float64)
    tail_m = active_w[:, SIM_START_D - 91 : SIM_START_D - 1]
    cnt = np.sum(tail_m, axis=1)
    hm = np.where(cnt > 0, np.sum(np.where(tail_m, tail_s, 0.0), axis=1) / np.maximum(cnt, 1), 0.0)
    hs = np.sqrt(np.where(cnt > 1, np.sum(np.where(tail_m, (tail_s - hm[:, None]) ** 2, 0.0), axis=1) / np.maximum(cnt - 1, 1), 0.0))
    regimes = compute_demand_regimes_origin(sales_w[:, : SIM_START_D - 1], active_w[:, : SIM_START_D - 1])

    w_lgbm = np.zeros((len(WEEKLY_ORIGINS), n_items, 28), dtype=np.float64)
    for b in HORIZON_BUCKETS:
        w_lgbm[:, :, b.h_min - 1 : b.h_max] = np.load(roll_dir / f"lgbm_{sid}_{b.name}.npy")
    for w_idx in range(len(WEEKLY_ORIGINS)):
        mat = w_lgbm[w_idx]
        for h_i in range(28):
            bad = ~np.isfinite(mat[:, h_i])
            if np.any(bad):
                mat[bad, h_i] = np.where(np.isfinite(mat[bad, h_i % 7]), mat[bad, h_i % 7], 0.0)
        w_lgbm[w_idx] = np.maximum(mat, 0.0)

    grp = meta_s["cat_id"].astype("category").cat.codes.to_numpy()
    w_sn7 = np.stack([predict_baseline("seasonal_naive_7", sales_w[:, :o], active_w[:, :o], 28) for o in WEEKLY_ORIGINS]).astype(np.float64)
    w_stsb = np.stack([seasonal_tsb_7(sales_w[:, :o], active_w[:, :o], grp, horizon=28) for o in WEEKLY_ORIGINS]).astype(np.float64)
    del sales_w, price_w, active_w
    gc.collect()

    oof_lgbm = np.concatenate([w_lgbm[w, :, :7] for w in range(len(WEEKLY_ORIGINS))], axis=1)
    oof_sn7 = np.concatenate([w_sn7[w, :, :7] for w in range(len(WEEKLY_ORIGINS))], axis=1)
    oof_stsb = np.concatenate([w_stsb[w, :, :7] for w in range(len(WEEKLY_ORIGINS))], axis=1)

    params = InventoryPolicyParams(
        mode="lost_sales", lead_time_days=7, review_period_days=7, review_offset=6,
        target_service_level=0.90, assumed_gross_margin=0.30, annual_holding_rate=0.25,
        fixed_ordering_cost=2.00, warm_up_days=WARMUP_DAYS, initial_days_of_supply=14.0,
    )
    p_days = compute_protection_days(7, 7)
    store_ids_arr = np.full(n_items, sid, dtype=object)
    costs = derive_sku_costs(prices, params)
    eoq = compute_eoq_order_qty(hm, costs.fixed_ordering_cost, costs.holding_per_day, 7.0, 28.0)
    max_ss = np.maximum(hm * 45.0, hs * 6.0)
    out: dict[str, Any] = {}

    # 1. Corrected 5-policy full-scale comparison (empirical block SS)
    for label, w_arr, oof_arr, pol in [
        ("snaive7_rs", w_sn7, oof_sn7, "rs"),
        ("snaive7_rss_eoq", w_sn7, oof_sn7, "rss"),
        ("stsb7_rss_eoq", w_stsb, oof_stsb, "rss"),
        ("lgbm_rs_block", w_lgbm, oof_lgbm, "rs"),
        ("lgbm_rss_eoq_block", w_lgbm, oof_lgbm, "rss"),
    ]:
        pools = {c: CumulativeResidualPool(y_sim[:, :c], oof_arr[:, :c], store_ids=store_ids_arr, regimes=regimes) for c in (56, 84, 112, 140)}

        def _ord(t: int, oh, oo, bo, pos, wa=w_arr, ps=pools, pt=pol):
            mu_p = np.sum(np.maximum(weekly_forecast_slice_corrected(wa, t, p_days), 0.0), axis=1)
            if t < 56:
                ss = compute_normal_safety_stock(hs, p_days, 0.90, max_ss)
            else:
                c = 56 if t < 84 else (84 if t < 112 else (112 if t < 140 else 140))
                ss = np.minimum(ps[c].empirical_safety_stock_quantile(p_days, 0.90, mu_p), max_ss)
            s_lvl = mu_p + ss
            return np.maximum(s_lvl - pos, 0.0) if pt == "rs" else np.where(pos <= s_lvl, np.maximum(s_lvl + eoq - pos, 0.0), 0.0)

        res = simulate_panel_vectorized(
            y_sim, prices, params, _ord, initial_on_hand=np.round(hm * 14.0),
            record_daily_totals=True, assert_conservation=True,
        )
        m = res["metrics"]
        dt = res["daily_totals"]
        daily_rel_cost = [float(r["holding_cost"] + r["ordering_cost"] + r["shortage_cost"]) for r in dt]
        out[label] = {
            **{k: m[k] for k in REQUIRED_METRIC_KEYS},
            "avg_order_size": m["avg_order_size"],
            "days_of_inventory": m["days_of_inventory"],
            "daily_relevant_cost": daily_rel_cost,
        }

    # 2. For 3-store attribution subset, compute the 8-cell exact Shapley cube (SN7/LGBM × RS/RSS+EOQ × Normal/Block)
    attr_cells: dict[str, Any] = {}
    if sid in SUB3_STORES:
        for f_name, w_arr, oof_arr in (("sn7", w_sn7, oof_sn7), ("lgbm", w_lgbm, oof_lgbm)):
            pools = {c: CumulativeResidualPool(y_sim[:, :c], oof_arr[:, :c], store_ids=store_ids_arr, regimes=regimes) for c in (56, 84, 112, 140)}
            r_std = {c: np.std(y_sim[:, :c] - oof_arr[:, :c], axis=1, ddof=1) for c in (56, 84, 112, 140)}
            for p_name in ("rs", "rss_eoq"):
                for s_name in ("normal", "empirical_block"):
                    def _ord_a(t: int, oh, oo, bo, pos, wa=w_arr, ps=pools, rs_d=r_std, pt=p_name, sm=s_name):
                        mu_p = np.sum(np.maximum(weekly_forecast_slice_corrected(wa, t, p_days), 0.0), axis=1)
                        if sm == "normal":
                            c = 56 if t < 84 else (84 if t < 112 else (112 if t < 140 else 140))
                            sd = hs if t < 56 else rs_d[c]
                            ss = compute_normal_safety_stock(sd, p_days, 0.90, max_ss)
                        elif t < 56:
                            ss = np.maximum(float(norm.ppf(0.90)) * hs * np.sqrt(max(p_days, 1)), 0.0)
                        else:
                            c = 56 if t < 84 else (84 if t < 112 else (112 if t < 140 else 140))
                            ss = np.minimum(ps[c].empirical_safety_stock_quantile(p_days, 0.90, mu_p), max_ss)
                        s_lvl = mu_p + ss
                        return np.maximum(s_lvl - pos, 0.0) if pt == "rs" else np.where(pos <= s_lvl, np.maximum(s_lvl + eoq - pos, 0.0), 0.0)

                    res_a = simulate_panel_vectorized(
                        y_sim, prices, params, _ord_a, initial_on_hand=np.round(hm * 14.0),
                        record_daily_totals=True, assert_conservation=False,
                    )
                    dt_a = res_a["daily_totals"]
                    attr_cells[f"{f_name}|{p_name}|{s_name}"] = {
                        "total_relevant_cost": float(res_a["metrics"]["total_relevant_cost"]),
                        "fill_rate": float(res_a["metrics"]["fill_rate"]),
                        "order_count": int(res_a["metrics"]["order_count"]),
                        "daily_relevant_cost": [float(r["holding_cost"] + r["ordering_cost"] + r["shortage_cost"]) for r in dt_a],
                    }

    return {"policies": out, "attribution_cells": attr_cells}


def _aggregate_subset(per_store: dict[str, Any], store_list: tuple[str, ...]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    agg: dict[str, Any] = {}
    daily_map: dict[str, np.ndarray] = {}
    for pol_k in REQUIRED_POLICIES:
        tot_d = sum(float(per_store[s]["policies"][pol_k]["total_demand"]) for s in store_list)
        tot_f = sum(float(per_store[s]["policies"][pol_k]["fulfilled_immediate"]) for s in store_list)
        tot_sh = sum(float(per_store[s]["policies"][pol_k]["units_short"]) for s in store_list)
        tot_cyc = sum(float(per_store[s]["policies"][pol_k]["eval_cycles_count"]) for s in store_list)
        w_csl = sum(
            float(per_store[s]["policies"][pol_k]["cycle_service_level"])
            * float(per_store[s]["policies"][pol_k]["eval_cycles_count"])
            for s in store_list
        )
        tot_ord = int(sum(int(per_store[s]["policies"][pol_k]["order_count"]) for s in store_list))
        tot_oqty = sum(float(per_store[s]["policies"][pol_k]["total_order_qty"]) for s in store_list)
        avg_oh = sum(float(per_store[s]["policies"][pol_k]["avg_on_hand_inventory"]) for s in store_list)
        mean_sod = sum(float(per_store[s]["policies"][pol_k]["stockout_day_rate"]) for s in store_list) / len(store_list)
        daily_sum = np.sum([np.asarray(per_store[s]["policies"][pol_k]["daily_relevant_cost"], dtype=np.float64) for s in store_list], axis=0)
        daily_map[pol_k] = daily_sum
        agg[pol_k] = {
            "total_demand": round(tot_d, 2),
            "fulfilled_immediate": round(tot_f, 2),
            "lost_sales": round(sum(float(per_store[s]["policies"][pol_k]["lost_sales"]) for s in store_list), 2),
            "units_short": round(tot_sh, 2),
            "holding_cost": round(sum(float(per_store[s]["policies"][pol_k]["holding_cost"]) for s in store_list), 2),
            "ordering_cost": round(sum(float(per_store[s]["policies"][pol_k]["ordering_cost"]) for s in store_list), 2),
            "stockout_cost": round(sum(float(per_store[s]["policies"][pol_k]["stockout_cost"]) for s in store_list), 2),
            "total_relevant_cost": round(sum(float(per_store[s]["policies"][pol_k]["total_relevant_cost"]) for s in store_list), 2),
            "fill_rate": round(tot_f / tot_d, 5) if tot_d > 0 else None,
            "cycle_service_level": round(w_csl / tot_cyc, 5) if tot_cyc > 0 else None,
            "eval_cycles_count": int(tot_cyc),
            "stockout_day_rate": round(mean_sod, 5),
            "order_count": tot_ord,
            "orders_per_sku": round(tot_ord / (len(store_list) * 3049), 3),
            "total_order_qty": round(tot_oqty, 2),
            "avg_order_size": round(tot_oqty / tot_ord, 2) if tot_ord > 0 else 0.0,
            "avg_on_hand_inventory": round(avg_oh, 2),
            "days_of_inventory": round(avg_oh / (tot_d / 112.0), 2) if tot_d > 0 else None,
        }
    return agg, daily_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Recompute corrected RC2-C34 M5 benchmarks (all 10 stores).")
    args = parser.parse_args()

    fixture = _verify_timing_fixture()
    print("RC2-C34 date-coded fixture:", json.dumps(fixture))
    if not args.run:
        return

    cfg = load_data_config()
    logger = configure_logging("rc2_c34_corrected")
    roll_dir = cfg.root / "data" / "interim" / "phase6_rolling"
    cache_dir = roll_dir / "rc2_c34_store_112d_eval"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Confirm all 30 rolling shards exist before running
    for sid in ALL_STORES:
        for b in HORIZON_BUCKETS:
            sp = roll_dir / f"lgbm_{sid}_{b.name}.npy"
            if not sp.exists():
                raise FileNotFoundError(f"Missing cached rolling shard: {sp}")

    snap_start = take_system_snapshot(cfg.root)
    t0 = time.perf_counter()
    per_store: dict[str, Any] = {}
    with ResourceMonitor("rc2_c34_full30k", sample_interval_sec=0.5, temp_dir=cache_dir) as mon:
        for sid in ALL_STORES:
            cp = cache_dir / f"{sid}_112d_rc2c34.json"
            if cp.exists():
                logger.info("Loading cached RC2-C34 store %s", sid)
                per_store[sid] = json.loads(cp.read_text(encoding="utf-8"))
                continue
            ts = time.perf_counter()
            logger.info("Evaluating corrected RC2-C34 timing for store %s ...", sid)
            data_s = _eval_store_corrected(sid, roll_dir, cfg)
            atomic_write_json(cp, data_s)
            per_store[sid] = data_s
            gc.collect()
            logger.info(
                "Store %s done in %.1fs | SN7(RS)=%.2f SN7(RSS+EOQ)=%.2f LGBM(RSS+EOQ)=%.2f",
                sid,
                time.perf_counter() - ts,
                data_s["policies"]["snaive7_rs"]["total_relevant_cost"],
                data_s["policies"]["snaive7_rss_eoq"]["total_relevant_cost"],
                data_s["policies"]["lgbm_rss_eoq_block"]["total_relevant_cost"],
            )

    agg10, daily10 = _aggregate_subset(per_store, ALL_STORES)
    agg3, daily3 = _aggregate_subset(per_store, SUB3_STORES)

    # Load frozen Phase 6D.6 report (read-only!) for exact side-by-side deltas
    orig10 = json.loads((cfg.benchmarks_dir / "phase6d_full30k_112d.json").read_text(encoding="utf-8"))["aggregated_lost_sales_112d"]
    delta_vs_orig = {}
    for k in REQUIRED_POLICIES:
        old_c = float(orig10[k]["total_relevant_cost"])
        new_c = float(agg10[k]["total_relevant_cost"])
        delta_vs_orig[k] = {
            "frozen_phase6d6_cost": old_c,
            "corrected_rc2c34_cost": new_c,
            "cost_diff_dollars": round(new_c - old_c, 2),
            "cost_diff_pct": round((new_c - old_c) / old_c * 100.0, 2) if old_c > 0 else None,
            "frozen_fill_rate": orig10[k]["fill_rate"],
            "corrected_fill_rate": agg10[k]["fill_rate"],
        }

    pairs_10 = {
        "lgbm_rss_eoq_vs_sn7_rs": _paired_block_ci(daily10["lgbm_rss_eoq_block"], daily10["snaive7_rs"]),
        "lgbm_rss_eoq_vs_sn7_rss_eoq": _paired_block_ci(daily10["lgbm_rss_eoq_block"], daily10["snaive7_rss_eoq"]),
        "lgbm_rss_eoq_vs_stsb7_rss_eoq": _paired_block_ci(daily10["lgbm_rss_eoq_block"], daily10["stsb7_rss_eoq"]),
        "lgbm_rss_eoq_vs_lgbm_rs": _paired_block_ci(daily10["lgbm_rss_eoq_block"], daily10["lgbm_rs_block"]),
        "lgbm_rs_vs_sn7_rs": _paired_block_ci(daily10["lgbm_rs_block"], daily10["snaive7_rs"]),
    }
    pairs_3 = {
        "lgbm_rss_eoq_vs_sn7_rs": _paired_block_ci(daily3["lgbm_rss_eoq_block"], daily3["snaive7_rs"]),
        "lgbm_rss_eoq_vs_sn7_rss_eoq": _paired_block_ci(daily3["lgbm_rss_eoq_block"], daily3["snaive7_rss_eoq"]),
        "lgbm_rss_eoq_vs_stsb7_rss_eoq": _paired_block_ci(daily3["lgbm_rss_eoq_block"], daily3["stsb7_rss_eoq"]),
        "lgbm_rss_eoq_vs_lgbm_rs": _paired_block_ci(daily3["lgbm_rss_eoq_block"], daily3["lgbm_rs_block"]),
        "lgbm_rs_vs_sn7_rs": _paired_block_ci(daily3["lgbm_rs_block"], daily3["snaive7_rs"]),
    }

    full_report = {
        "report_id": "rc2_c34_full30k_112d",
        "supersedes_timing_of": "artifacts/benchmarks/phase6d_full30k_112d.json (preserved unaltered)",
        "git_commit": current_git_commit(),
        "status": "complete",
        "n_skus": len(ALL_STORES) * 3049,
        "eval_days": 112,
        "eval_window_d": [1802, 1913],
        "eval_sku_days": len(ALL_STORES) * 3049 * 112,
        "timing_fix_verified": fixture,
        "reused_shards_note": "Reused all 30 verified leak-free cached rolling shards (d_num <= 1913); zero holdout access.",
        "duration_sec": round(time.perf_counter() - t0, 2),
        "resources": {
            "available_ram_start_gb": snap_start.available_ram_gb,
            "available_ram_min_gb": mon.metrics.available_ram_min_gb,
            "peak_rss_mb": mon.metrics.process_rss_peak_mb,
            "cpu_avg_percent": mon.metrics.cpu_avg_percent,
            "cpu_peak_percent": mon.metrics.cpu_peak_percent,
            "temp_disk_peak_mb": mon.metrics.temp_disk_peak_mb,
        },
        "aggregated_lost_sales_112d": agg10,
        "sub3_lost_sales_112d": agg3,
        "paired_7d_mbb_ci_10store": pairs_10,
        "paired_7d_mbb_ci_3store": pairs_3,
        "comparison_vs_frozen_phase6d6": delta_vs_orig,
    }
    atomic_write_json(cfg.benchmarks_dir / "rc2_c34_full30k_112d.json", full_report)

    # Exact 3-player Shapley on corrected 3-store cube (matched to Phase 6D headline cube!)
    cube_costs: dict[tuple[int, int, int], float] = {}
    cube_daily: dict[tuple[int, int, int], np.ndarray] = {}
    for fi, fn in enumerate(("sn7", "lgbm")):
        for pi, pn in enumerate(("rs", "rss_eoq")):
            for si, sn in enumerate(("normal", "empirical_block")):
                key = f"{fn}|{pn}|{sn}"
                tot_c = sum(float(per_store[s]["attribution_cells"][key]["total_relevant_cost"]) for s in SUB3_STORES)
                d_vec = np.sum([np.asarray(per_store[s]["attribution_cells"][key]["daily_relevant_cost"], dtype=np.float64) for s in SUB3_STORES], axis=0)
                cube_costs[(fi, pi, si)] = tot_c
                cube_daily[(fi, pi, si)] = d_vec
    shapley = _exact_shapley_3(cube_costs, ("forecast_lgbm_vs_sn7", "policy_rss_eoq_vs_rs", "ss_block_vs_normal"))
    orig_attr = json.loads((cfg.benchmarks_dir / "phase6d_policy_attribution.json").read_text(encoding="utf-8"))
    attr_report = {
        "report_id": "rc2_c34_attribution",
        "supersedes_timing_of": "artifacts/benchmarks/phase6d_policy_attribution.json (preserved unaltered)",
        "git_commit": current_git_commit(),
        "stores": list(SUB3_STORES),
        "n_skus": len(SUB3_STORES) * 3049,
        "timing_fix_verified": fixture,
        "cells": {
            f"{fn}|{pn}|{sn}": {
                "total_relevant_cost": round(cube_costs[(fi, pi, si)], 2),
                "order_count": int(sum(int(per_store[s]["attribution_cells"][f"{fn}|{pn}|{sn}"]["order_count"]) for s in SUB3_STORES)),
            }
            for fi, fn in enumerate(("sn7", "lgbm"))
            for pi, pn in enumerate(("rs", "rss_eoq"))
            for si, sn in enumerate(("normal", "empirical_block"))
        },
        "headline_cube_shapley": shapley,
        "headline_reduction_pct": round((cube_costs[(1, 1, 1)] - cube_costs[(0, 0, 0)]) / cube_costs[(0, 0, 0)] * 100.0, 2),
        "headline_ci95": _paired_block_ci(cube_daily[(1, 1, 1)], cube_daily[(0, 0, 0)]),
        "frozen_phase6d_headline_reduction_pct": orig_attr["baseline_reconciliation"]["phase6d_reduction_pct"],
        "frozen_phase6d_shapley": orig_attr["shapley_attribution"]["headline_cube"]["shapley_values_dollars"],
    }
    atomic_write_json(cfg.benchmarks_dir / "rc2_c34_attribution.json", attr_report)
    logger.info("Saved rc2_c34_full30k_112d.json and rc2_c34_attribution.json in %.1fs", time.perf_counter() - t0)
    print(json.dumps({"delta_vs_orig": delta_vs_orig, "shapley": shapley, "headline_reduction_pct": attr_report["headline_reduction_pct"]}, indent=2))


if __name__ == "__main__":
    main()
