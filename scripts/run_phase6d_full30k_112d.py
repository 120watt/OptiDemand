"""Phase 6D.6: Resumable, memory-bounded full 30,490-SKU 112-day rolling-origin evaluator.

Reuses the 3 already-computed store shards (`CA_1`, `TX_2`, `WI_2` in `data/interim/phase6_rolling/`)
and sequentially trains/scores the remaining 7 stores (`CA_2, CA_3, CA_4, TX_1, TX_3, WI_1, WI_3`)
with per-(store, bucket) atomic checkpoints and incremental per-store inventory simulation.

Usage:
  # Feasibility / status check only (default, zero heavy training):
  python scripts/run_phase6d_full30k_112d.py --check-only

  # Run full 10-store 112-day rolling-origin study (~44-49 min on 12C/24T CPU, ~6 GB peak RSS):
  python scripts/run_phase6d_full30k_112d.py --run
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from optidemand.data.config import load_data_config
from optidemand.evaluation.metrics import compute_demand_regimes_origin, load_store_meta_and_wide
from optidemand.evaluation.registry import current_git_commit
from optidemand.features.splits import HORIZON_BUCKETS, TRAIN_END_D
from optidemand.forecasting.baselines import predict_baseline
from optidemand.forecasting.hurdle import seasonal_tsb_7
from optidemand.inventory.config import InventoryPolicyParams
from optidemand.inventory.monte_carlo import CumulativeResidualPool
from optidemand.inventory.policies import (
    compute_eoq_order_qty,
    compute_normal_safety_stock,
    compute_protection_days,
)
from optidemand.inventory.simulator import simulate_panel_vectorized
from optidemand.utils.logging_config import configure_logging
from optidemand.utils.resources import (
    ResourceMonitor,
    atomic_write_json,
    estimate_worker_rss_gb,
    take_system_snapshot,
    wait_for_worker_admission,
)

ALL_STORES: tuple[str, ...] = ("CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3")
RETRAIN_ORIGINS: tuple[int, ...] = (1745, 1773, 1801, 1829, 1857, 1885)
WEEKLY_ORIGINS: tuple[int, ...] = tuple(1745 + 7 * w for w in range(24))
SIM_START_D = 1746
SIM_END_D = 1913
WARMUP_DAYS = 56
REQUIRED_POLICIES: tuple[str, ...] = ("snaive7_rs", "snaive7_rss_eoq", "stsb7_rss_eoq", "lgbm_rs_block", "lgbm_rss_eoq_block")
SUB3_STORES: tuple[str, ...] = ("CA_1", "TX_2", "WI_2")
REQUIRED_METRIC_KEYS: tuple[str, ...] = (
    "total_demand", "fulfilled_immediate", "lost_sales", "units_short",
    "cycle_service_level", "eval_cycles_count", "stockout_day_rate",
    "holding_cost", "ordering_cost", "stockout_cost", "total_relevant_cost",
    "order_count", "total_order_qty", "avg_on_hand_inventory",
)


def _config_fingerprint() -> str:
    payload = {
        "stores": list(ALL_STORES),
        "retrain_origins": list(RETRAIN_ORIGINS),
        "weekly_origins": list(WEEKLY_ORIGINS),
        "sim_start_d": SIM_START_D,
        "sim_end_d": SIM_END_D,
        "warmup_days": WARMUP_DAYS,
        "policies": list(REQUIRED_POLICIES),
        "lead_time_days": 7,
        "review_period_days": 7,
        "target_service_level": 0.90,
        "assumed_gross_margin": 0.30,
        "annual_holding_rate": 0.25,
        "fixed_ordering_cost": 2.00,
        "initial_days_of_supply": 14.0,
        "schema_version": "6e_v1",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _validate_shard_file(path: Path, h_min: int, h_max: int) -> bool:
    h_len = h_max - h_min + 1
    if not path.exists():
        return False
    try:
        arr = np.load(path, mmap_mode="r")
        if arr.shape != (len(WEEKLY_ORIGINS), 3049, h_len):
            return False
        if not np.issubdtype(arr.dtype, np.number):
            return False
        if np.any(np.isinf(arr)):
            return False
        # Require 100% finiteness strictly within pre-holdout window (target_d <= SIM_END_D=1913).
        # Target days > 1913 are intentionally NaN (locked final holdout boundary).
        for w_idx, orig_d in enumerate(WEEKLY_ORIGINS):
            for h_off in range(h_len):
                tgt_d = orig_d + h_min + h_off
                if tgt_d <= SIM_END_D:
                    if not np.all(np.isfinite(arr[w_idx, :, h_off])):
                        return False
                else:
                    if not np.all(np.isnan(arr[w_idx, :, h_off])):
                        return False
        return True
    except Exception:
        return False


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and bool(np.isfinite(val))


def _validate_store_checkpoint(path: Path, sid: str, cfg_fp: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj.get("store_id") != sid or obj.get("config_fingerprint") != cfg_fp:
            return None
        res = obj.get("policies")
        if not isinstance(res, dict) or not all(p in res for p in REQUIRED_POLICIES):
            return None
        for p in REQUIRED_POLICIES:
            if not isinstance(res[p], dict) or not all(k in res[p] for k in REQUIRED_METRIC_KEYS):
                return None
            if not all(_is_finite_real(res[p][k]) for k in REQUIRED_METRIC_KEYS):
                return None
            dc = res[p].get("daily_relevant_cost")
            if not isinstance(dc, list) or len(dc) != 112 or not all(_is_finite_real(x) for x in dc):
                return None
        return res
    except Exception:
        return None


def _estimate_resource_profile(benchmarks_dir: Path) -> tuple[float, float, str]:
    res_path = benchmarks_dir / "phase6_resources.json"
    if res_path.exists():
        try:
            rd = json.loads(res_path.read_text(encoding="utf-8"))
            rolling = rd.get("rolling_forecasts") or rd.get("rolling_forecast_build") or {}
            shards = rolling.get("shards") or rd.get("shards") or []
            if isinstance(shards, list) and shards:
                durs = [float(s["duration_sec"]) for s in shards if "duration_sec" in s]
                rss = [float(s["peak_rss_mb"]) for s in shards if "peak_rss_mb" in s]
                if durs and rss:
                    return round(float(np.mean(durs)), 1), round(float(np.max(rss)), 1), f"measured_from_{res_path.name}_n{len(durs)}"
        except Exception:
            pass
    return 141.0, 6332.0, "fallback_prior_run_estimate_CA1_TX2_WI2"


def _simulate_single_store_112d(cfg, roll_dir: Path, sid: str) -> dict[str, Any]:
    """Run matched 112d lost-sales evaluation for ONE store (3,049 SKUs) without full 10-store RAM."""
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
    out: dict[str, Any] = {}

    for label, w_arr, oof_arr, pol in [
        ("snaive7_rs", w_sn7, oof_sn7, "rs"),
        ("snaive7_rss_eoq", w_sn7, oof_sn7, "rss"),
        ("stsb7_rss_eoq", w_stsb, oof_stsb, "rss"),
        ("lgbm_rs_block", w_lgbm, oof_lgbm, "rs"),
        ("lgbm_rss_eoq_block", w_lgbm, oof_lgbm, "rss"),
    ]:
        pools = {c: CumulativeResidualPool(y_sim[:, :c], oof_arr[:, :c], store_ids=store_ids_arr, regimes=regimes) for c in (56, 84, 112, 140)}
        eoq = compute_eoq_order_qty(hm, np.full(n_items, 2.0), prices * 0.70 * 0.25 / 365.0, 7.0, 28.0)
        max_ss = np.maximum(hm * 45.0, hs * 6.0)

        def _ord(t: int, oh, oo, bo, pos, wa=w_arr, ps=pools, pt=pol, eq=eoq, ms=max_ss):
            w_i = min(t // 7, 23)
            mu_p = np.sum(np.maximum(wa[w_i, :, :p_days], 0.0), axis=1)
            if t < 56:
                ss = compute_normal_safety_stock(hs, p_days, 0.90, ms)
            else:
                c = 56 if t < 84 else (84 if t < 112 else (112 if t < 140 else 140))
                ss = np.minimum(ps[c].empirical_safety_stock_quantile(p_days, 0.90, mu_p), ms)
            s_lvl = mu_p + ss
            return np.maximum(s_lvl - pos, 0.0) if pt == "rs" else np.where(pos <= s_lvl, np.maximum(s_lvl + eq - pos, 0.0), 0.0)

        res = simulate_panel_vectorized(
            y_sim, prices, params, _ord, initial_on_hand=np.round(hm * 14.0),
            record_daily_totals=True, assert_conservation=False,
        )
        m = res["metrics"]
        dt = res["daily_totals"]
        daily_rel_cost = [round(float(r["holding_cost"] + r["ordering_cost"] + r["shortage_cost"]), 4) for r in dt]
        out[label] = {
            **{k: m[k] for k in REQUIRED_METRIC_KEYS},
            "avg_order_size": m["avg_order_size"],
            "days_of_inventory": m["days_of_inventory"],
            "daily_relevant_cost": daily_rel_cost,
        }
    return out


def _paired_block_ci(daily_a: np.ndarray, daily_b: np.ndarray, block_len: int = 7, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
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


def _aggregate_subset(per_store_results: dict[str, Any], store_list: tuple[str, ...]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    agg: dict[str, Any] = {}
    daily_map: dict[str, np.ndarray] = {}
    for pol_k in REQUIRED_POLICIES:
        tot_d = sum(float(per_store_results[s][pol_k]["total_demand"]) for s in store_list)
        tot_f = sum(float(per_store_results[s][pol_k]["fulfilled_immediate"]) for s in store_list)
        tot_sh = sum(float(per_store_results[s][pol_k]["units_short"]) for s in store_list)
        tot_cyc = sum(float(per_store_results[s][pol_k]["eval_cycles_count"]) for s in store_list)
        w_csl = sum(float(per_store_results[s][pol_k]["cycle_service_level"]) * float(per_store_results[s][pol_k]["eval_cycles_count"]) for s in store_list)
        tot_ord = int(sum(int(per_store_results[s][pol_k]["order_count"]) for s in store_list))
        tot_oqty = sum(float(per_store_results[s][pol_k]["total_order_qty"]) for s in store_list)
        avg_oh = sum(float(per_store_results[s][pol_k]["avg_on_hand_inventory"]) for s in store_list)
        mean_sod = sum(float(per_store_results[s][pol_k]["stockout_day_rate"]) for s in store_list) / len(store_list)
        daily_sum = np.sum([np.asarray(per_store_results[s][pol_k]["daily_relevant_cost"], dtype=np.float64) for s in store_list], axis=0)
        daily_map[pol_k] = daily_sum
        agg[pol_k] = {
            "total_demand": round(tot_d, 2),
            "fulfilled_immediate": round(tot_f, 2),
            "lost_sales": round(sum(float(per_store_results[s][pol_k]["lost_sales"]) for s in store_list), 2),
            "units_short": round(tot_sh, 2),
            "holding_cost": round(sum(float(per_store_results[s][pol_k]["holding_cost"]) for s in store_list), 2),
            "ordering_cost": round(sum(float(per_store_results[s][pol_k]["ordering_cost"]) for s in store_list), 2),
            "stockout_cost": round(sum(float(per_store_results[s][pol_k]["stockout_cost"]) for s in store_list), 2),
            "total_relevant_cost": round(sum(float(per_store_results[s][pol_k]["total_relevant_cost"]) for s in store_list), 2),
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
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--run", action="store_true", help="Execute full 10-store 112d study (resumable).")
    mode_grp.add_argument("--check-only", action="store_true", help="Assess feasibility and save status JSON.")
    parser.add_argument("--os-headroom-gb", type=float, default=1.5, help="Required OS RAM headroom above estimated worker peak RSS.")
    parser.add_argument("--min-free-disk-gb", type=float, default=5.0, help="Minimum free disk required before launching workers.")
    parser.add_argument("--max-wait-sec", type=float, default=0.0, help="Seconds to wait cooperatively for resources before pausing safely.")
    parser.add_argument("--admission-poll-sec", type=float, default=10.0, help="Polling interval while waiting for resource headroom.")
    parser.add_argument("--rss-safety-factor", type=float, default=1.10, help="Multiplier applied to max historical worker peak RSS.")
    args = parser.parse_args()

    cfg = load_data_config()
    logger = configure_logging("phase6d_full30k_112d")
    roll_dir = cfg.root / "data" / "interim" / "phase6_rolling"
    roll_dir.mkdir(parents=True, exist_ok=True)
    eval_cache = roll_dir / "store_112d_eval"
    eval_cache.mkdir(parents=True, exist_ok=True)

    cfg_fp = _config_fingerprint()
    done_shards = []
    missing_shards = []
    for sid in ALL_STORES:
        for b in HORIZON_BUCKETS:
            p = roll_dir / f"lgbm_{sid}_{b.name}.npy"
            if _validate_shard_file(p, b.h_min, b.h_max):
                done_shards.append(f"{sid}_{b.name}")
            else:
                missing_shards.append((sid, b.name))

    valid_eval_stores = [
        sid for sid in ALL_STORES if _validate_store_checkpoint(eval_cache / f"{sid}_112d.json", sid, cfg_fp) is not None
    ]
    all_shards_ready = len(missing_shards) == 0
    all_evals_complete = len(valid_eval_stores) == len(ALL_STORES)

    snap = take_system_snapshot(cfg.root)
    est_sec_per_shard, est_peak_rss_mb, est_prov = _estimate_resource_profile(cfg.benchmarks_dir)
    est_rem_min = round(len(missing_shards) * est_sec_per_shard / 60.0, 1)

    if not args.run:
        eval_status = "complete" if all_evals_complete else ("shards_ready_eval_pending" if all_shards_ready else "feasible_deferred_pending_runtime_budget")
        readiness = {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": current_git_commit(),
            "config_fingerprint": cfg_fp,
            "status": eval_status,
            "forecast_shards_ready": all_shards_ready,
            "completed_forecast_shards": len(done_shards),
            "total_forecast_shards": len(ALL_STORES) * len(HORIZON_BUCKETS),
            "missing_shards_count": len(missing_shards),
            "completed_stores": [
                s for s in ALL_STORES
                if all(_validate_shard_file(roll_dir / f"lgbm_{s}_{b.name}.npy", b.h_min, b.h_max) for b in HORIZON_BUCKETS)
            ],
            "completed_eval_stores": valid_eval_stores,
            "completed_eval_stores_count": len(valid_eval_stores),
            "n_skus_target": 30490,
            "eval_days_target": 112,
            "eval_sku_days_target": 30490 * 112,
            "measured_sec_per_shard": est_sec_per_shard,
            "measured_peak_rss_mb_per_worker": est_peak_rss_mb,
            "estimate_provenance": est_prov,
            "estimated_remaining_minutes": est_rem_min,
            "available_ram_gb_now": snap.available_ram_gb,
            "disk_free_gb_now": snap.disk_free_gb,
            "honest_note": (
                "Full 30,490-SKU 112-day rolling study is architecturally feasible via sequential checkpointed "
                f"per-store execution without holding all 10 stores in RAM. Currently {len(missing_shards)} "
                f"LightGBM shard(s) and {len(ALL_STORES) - len(valid_eval_stores)} store evaluation checkpoint(s) "
                f"remain (~{est_rem_min} minutes remaining for shards; ~{est_peak_rss_mb / 1024:.2f} GB peak RSS/worker, "
                f"provenance={est_prov}; {snap.available_ram_gb:.2f} GB RAM free now). It is kept as an explicit "
                "resumable CLI run rather than silently substituting the 28-day Fold 4 scale check."
            ),
            "resume_command": ".venv\\Scripts\\python.exe scripts\\run_phase6d_full30k_112d.py --run",
        }
        readiness_out = cfg.benchmarks_dir / "phase6d_full30k_112d_readiness.json"
        _atomic_write_json(readiness_out, readiness)
        logger.info(
            "Saved readiness report %s (%d/%d shards validated, %d/%d eval stores complete, est %.1f min remaining)",
            readiness_out.name, len(done_shards), len(ALL_STORES) * len(HORIZON_BUCKETS), len(valid_eval_stores), len(ALL_STORES), est_rem_min,
        )
        return

    # Full resumable execution across all 10 stores with atomic validated checkpoints & live progress JSON
    bucket_bounds_map = {b.name: (b.h_min, b.h_max) for b in HORIZON_BUCKETS}
    progress_path = cfg.benchmarks_dir / "phase6d_full30k_112d_progress.json"
    t0 = time.perf_counter()
    worker_script = cfg.root / "scripts" / "build_phase6_rolling_forecasts.py"
    total_shards = len(ALL_STORES) * len(HORIZON_BUCKETS)
    shard_times: list[float] = []
    shard_rss_list: list[float] = []
    completed_shards_now = len(done_shards)

    def _write_progress(stage: str, cur_item: str, completed_evals: int, status: str = "running", blocker: str | None = None) -> None:
        elapsed = time.perf_counter() - t0
        rem_sh = max(0, total_shards - completed_shards_now)
        avg_s = float(np.mean(shard_times)) if shard_times else est_sec_per_shard
        eta_sec = rem_sh * avg_s + max(0, len(ALL_STORES) - completed_evals) * 2.5
        sn = take_system_snapshot(cfg.root)
        _atomic_write_json(progress_path, {
            "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": status,
            "stage": stage,
            "current_item": cur_item,
            "completed_forecast_shards": completed_shards_now,
            "total_forecast_shards": total_shards,
            "completed_eval_stores": completed_evals,
            "total_eval_stores": len(ALL_STORES),
            "elapsed_sec": round(elapsed, 1),
            "avg_shard_sec": round(avg_s, 1),
            "eta_sec": round(eta_sec, 1),
            "max_shard_peak_rss_mb": round(max(shard_rss_list), 1) if shard_rss_list else None,
            "available_ram_gb": sn.available_ram_gb,
            "disk_free_gb": sn.disk_free_gb,
            "blocker": blocker,
        })

    # Pre-seed historical peak RSS measurements from genuine existing meta_*.json sidecars
    existing_peaks_mb: list[float] = []
    for sid in ALL_STORES:
        for b in HORIZON_BUCKETS:
            mp = roll_dir / f"meta_{sid}_{b.name}.json"
            if mp.exists():
                try:
                    mj = json.loads(mp.read_text(encoding="utf-8"))
                    rm = mj.get("resource_metrics") or {}
                    pk = rm.get("process_rss_peak_mb")
                    if pk is not None and float(pk) > 0.0:
                        existing_peaks_mb.append(float(pk))
                except Exception:
                    pass
    shard_rss_list: list[float] = list(existing_peaks_mb)

    _write_progress("starting", "init", len(valid_eval_stores))
    with ResourceMonitor("phase6d_full30k_112d", sample_interval_sec=2.0) as mon:
        for sid, bname in missing_shards:
            est_worker_gb, est_prov_live = estimate_worker_rss_gb(
                shard_rss_list,
                fallback_gb=est_peak_rss_mb / 1024.0,
                safety_factor=args.rss_safety_factor,
            )

            def _on_wait(dec, remaining, _sid=sid, _b=bname):
                _write_progress(
                    "waiting_resources",
                    f"{_sid}_{_b}",
                    len(valid_eval_stores),
                    status="waiting_resources",
                    blocker=f"{dec.reason} (waiting up to {remaining:.0f}s more)",
                )

            gc.collect()
            adm = wait_for_worker_admission(
                cfg.root,
                estimated_worker_rss_gb=est_worker_gb,
                os_headroom_gb=args.os_headroom_gb,
                min_free_disk_gb=args.min_free_disk_gb,
                max_wait_sec=args.max_wait_sec,
                poll_interval_sec=args.admission_poll_sec,
                on_wait=_on_wait,
            )
            if not adm.admitted:
                msg = (
                    f"Paused safely before {sid} {bname} ({adm.status}): {adm.reason} "
                    f"[estimate source: {est_prov_live}]"
                )
                logger.warning(msg)
                _write_progress(
                    "paused_insufficient_resources",
                    f"{sid}_{bname}",
                    len(valid_eval_stores),
                    status="paused_insufficient_resources",
                    blocker=msg,
                )
                raise SystemExit(2)

            logger.info(
                "Building missing shard %s %s (%d/%d done; %s; est=%.2f GB [%s]) ...",
                sid, bname, completed_shards_now, total_shards, adm.reason, est_worker_gb, est_prov_live,
            )
            _write_progress("forecast_shard", f"{sid}_{bname}", len(valid_eval_stores))
            ts = time.perf_counter()
            rc = subprocess.call([sys.executable, str(worker_script), "--worker", "--store", sid, "--bucket", bname])
            dur = time.perf_counter() - ts
            if rc != 0:
                msg = f"Worker failed for {sid} {bname} (rc={rc})"
                _write_progress("error", f"{sid}_{bname}", len(valid_eval_stores), status="failed", blocker=msg)
                raise RuntimeError(msg)
            shard_p = roll_dir / f"lgbm_{sid}_{bname}.npy"
            h_min, h_max = bucket_bounds_map[bname]
            if not _validate_shard_file(shard_p, h_min, h_max):
                msg = f"Generated shard failed shape/holdout-boundary/finiteness validation: {shard_p}"
                _write_progress("error", f"{sid}_{bname}", len(valid_eval_stores), status="failed", blocker=msg)
                raise RuntimeError(msg)
            shard_times.append(dur)
            meta_p = roll_dir / f"meta_{sid}_{bname}.json"
            if meta_p.exists():
                try:
                    mj = json.loads(meta_p.read_text(encoding="utf-8"))
                    shard_rss_list.append(float(mj["resource_metrics"]["process_rss_peak_mb"]))
                except Exception:
                    pass
            completed_shards_now += 1
            _write_progress("forecast_shard_done", f"{sid}_{bname}", len(valid_eval_stores))
            logger.info("Validated %s %s in %.1fs (%d/%d shards done)", sid, bname, dur, completed_shards_now, total_shards)

        per_store_results: dict[str, Any] = {}
        for s_idx, sid in enumerate(ALL_STORES):
            cp = eval_cache / f"{sid}_112d.json"
            cached = _validate_store_checkpoint(cp, sid, cfg_fp)
            if cached is not None:
                per_store_results[sid] = cached
            else:
                logger.info("Simulating 112d matched policies for %s (%d/10) ...", sid, s_idx + 1)
                _write_progress("simulate_store", sid, len(per_store_results))
                sr = _simulate_single_store_112d(cfg, roll_dir, sid)
                _atomic_write_json(cp, {
                    "store_id": sid,
                    "config_fingerprint": cfg_fp,
                    "git_commit": current_git_commit(),
                    "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "policies": sr,
                })
                validated = _validate_store_checkpoint(cp, sid, cfg_fp)
                if validated is None:
                    raise RuntimeError(f"Newly written checkpoint failed schema/type validation: {cp}")
                per_store_results[sid] = validated
            _write_progress("simulate_store_done", sid, len(per_store_results))

    if len(per_store_results) != len(ALL_STORES):
        raise RuntimeError(f"Expected {len(ALL_STORES)} validated store results, got {len(per_store_results)}.")

    # Aggregate exact totals incrementally for ALL 10 stores and matched 3-store subset
    agg_10, daily_10 = _aggregate_subset(per_store_results, ALL_STORES)
    agg_3, daily_3 = _aggregate_subset(per_store_results, SUB3_STORES)

    paired_10 = {
        "lgbm_rss_eoq_minus_snaive7_rs": _paired_block_ci(daily_10["lgbm_rss_eoq_block"], daily_10["snaive7_rs"]),
        "lgbm_rss_eoq_minus_snaive7_rss_eoq": _paired_block_ci(daily_10["lgbm_rss_eoq_block"], daily_10["snaive7_rss_eoq"]),
        "lgbm_rss_eoq_minus_stsb7_rss_eoq": _paired_block_ci(daily_10["lgbm_rss_eoq_block"], daily_10["stsb7_rss_eoq"]),
        "lgbm_rss_eoq_minus_lgbm_rs": _paired_block_ci(daily_10["lgbm_rss_eoq_block"], daily_10["lgbm_rs_block"]),
        "lgbm_rs_minus_snaive7_rs": _paired_block_ci(daily_10["lgbm_rs_block"], daily_10["snaive7_rs"]),
    }
    paired_3 = {
        "lgbm_rss_eoq_minus_snaive7_rs": _paired_block_ci(daily_3["lgbm_rss_eoq_block"], daily_3["snaive7_rs"]),
        "lgbm_rss_eoq_minus_snaive7_rss_eoq": _paired_block_ci(daily_3["lgbm_rss_eoq_block"], daily_3["snaive7_rss_eoq"]),
        "lgbm_rss_eoq_minus_stsb7_rss_eoq": _paired_block_ci(daily_3["lgbm_rss_eoq_block"], daily_3["stsb7_rss_eoq"]),
        "lgbm_rss_eoq_minus_lgbm_rs": _paired_block_ci(daily_3["lgbm_rss_eoq_block"], daily_3["lgbm_rs_block"]),
        "lgbm_rs_minus_snaive7_rs": _paired_block_ci(daily_3["lgbm_rs_block"], daily_3["snaive7_rs"]),
    }

    # Collect per-shard resource stats across ALL 30 meta_*.json files (preserve None for missing historical fields)
    all_shard_stats = []
    for sid in ALL_STORES:
        for b in HORIZON_BUCKETS:
            mp = roll_dir / f"meta_{sid}_{b.name}.json"
            if mp.exists():
                try:
                    mj = json.loads(mp.read_text(encoding="utf-8"))
                    rm = mj.get("resource_metrics") or {}
                    if not rm:
                        continue
                    all_shard_stats.append({
                        "store_id": sid,
                        "bucket": b.name,
                        "status": mj.get("status", "complete"),
                        "duration_sec": rm.get("duration_sec"),
                        "peak_rss_mb": rm.get("process_rss_peak_mb"),
                        "available_ram_min_gb": rm.get("available_ram_min_gb"),
                        "cpu_avg_percent": rm.get("cpu_avg_percent"),
                        "cpu_peak_percent": rm.get("cpu_peak_percent"),
                        "disk_free_end_gb": mj.get("disk_free_end_gb"),
                        "output_bytes": rm.get("output_bytes"),
                    })
                except Exception:
                    pass
    _ = atomic_write_json  # exported helper reused for checkpoint writes

    # Strip large daily arrays from final top-level per_store summary while keeping store checkpoints intact
    per_store_compact = {
        sid: {pk: {k: v for k, v in pv.items() if k != "daily_relevant_cost"} for pk, pv in pv_map.items()}
        for sid, pv_map in per_store_results.items()
    }

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": current_git_commit(),
        "config_fingerprint": cfg_fp,
        "status": "complete",
        "stores": list(ALL_STORES),
        "n_skus": 30490,
        "eval_days": 112,
        "eval_window_d": [1802, 1913],
        "warm_up_d": [1746, 1801],
        "eval_sku_days": 30490 * 112,
        "completed_forecast_shards": total_shards,
        "total_forecast_shards": total_shards,
        "completed_eval_stores_count": len(per_store_results),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "monitor": mon.metrics.to_dict(),
        "shard_resource_summary": {
            "measured_shards_count": len(all_shard_stats),
            "total_shard_duration_sec": round(sum(x["duration_sec"] for x in all_shard_stats), 1),
            "max_worker_peak_rss_mb": round(max((x["peak_rss_mb"] for x in all_shard_stats), default=0.0), 1),
            "total_shard_bytes": int(sum(x["output_bytes"] for x in all_shard_stats)),
        },
        "aggregated_lost_sales_112d": agg_10,
        "paired_block_cis_10store": paired_10,
        "comparison_3store_vs_10store": {
            "sub3_stores": list(SUB3_STORES),
            "sub3_n_skus": 9147,
            "sub3_eval_sku_days": 9147 * 112,
            "sub3_aggregated": agg_3,
            "sub3_paired_block_cis": paired_3,
            "full10_n_skus": 30490,
            "full10_eval_sku_days": 30490 * 112,
            "full10_lgbm_vs_sn7_rss_eoq_pct": paired_10["lgbm_rss_eoq_minus_snaive7_rss_eoq"]["observed_diff_pct"],
            "sub3_lgbm_vs_sn7_rss_eoq_pct": paired_3["lgbm_rss_eoq_minus_snaive7_rss_eoq"]["observed_diff_pct"],
            "full10_headline_rss_eoq_vs_sn7_rs_pct": paired_10["lgbm_rss_eoq_minus_snaive7_rs"]["observed_diff_pct"],
            "sub3_headline_rss_eoq_vs_sn7_rs_pct": paired_3["lgbm_rss_eoq_minus_snaive7_rs"]["observed_diff_pct"],
        },
        "per_store": per_store_compact,
        "note": "Matched core policies under $2.00 fixed order fee, 30% gross margin, 25%/yr holding, L=7, R=7 (P=13). Each forecaster uses its own strictly causal expanding OOF residual pool.",
    }
    out = cfg.benchmarks_dir / "phase6d_full30k_112d.json"
    _atomic_write_json(out, report)
    _write_progress("complete", "done", len(per_store_results), status="complete")
    logger.info("FULL 30,490-SKU 112d study complete in %.1fs!", report["duration_sec"])


if __name__ == "__main__":
    main()
