"""Build strictly causal multi-cycle rolling-origin forecasts for Phase 6 inventory replay.

Design (100% leak-free, zero access to final holdout d_1914..d_1941):
  - Stores: CA_1, TX_2, WI_2 (3 representative stores across CA/TX/WI = 9,147 SKUs).
  - 6 consecutive 28-day monthly retrain cycles covering 168 days (d_1746..d_1913):
      * O_0 = 1745 -> eval d_1746..1773 (warm-up + OOF residuals cycle 1)
      * O_1 = 1773 -> eval d_1774..1801 (warm-up + OOF residuals cycle 2)
      * O_2 = 1801 -> eval d_1802..1829 (Fold 1 eval)
      * O_3 = 1829 -> eval d_1830..1857 (Fold 2 eval)
      * O_4 = 1857 -> eval d_1858..1885 (Fold 3 eval)
      * O_5 = 1885 -> eval d_1886..1913 (Fold 4 eval)
  - Weekly forecast refreshes (24 origins: 1745, 1752, ..., 1906):
      * Retrain monthly (<= O_k) with frozen Phase 5 LightGBM Tweedie p=1.2 hyperparameters.
      * Score weekly using features strictly <= r_origin (assert_valid_horizon_routing!).
      * Never reads d_num > 1913; for the final 13 days of the last refresh (r_origin=1906,
        steps 8..13 beyond d_1913), repeats its own causal day 1..7 weekday predictions.
  - Also computes matched causal baselines (ma28, snaive7, tsb, stsb7) strictly <= r_origin.
  - Runs one bucket of one store at a time inside an isolated subprocess to keep peak RSS < 3 GB.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

from optidemand.data.config import load_data_config
from optidemand.evaluation.metrics import load_store_meta_and_wide
from optidemand.features.pipeline import CATEGORICAL_FEATURES, FEATURE_COLS
from optidemand.features.splits import (
    HORIZON_BUCKETS,
    TRAIN_END_D,
    assert_no_holdout_access,
    assert_valid_horizon_routing,
)
from optidemand.forecasting.baselines import predict_baseline
from optidemand.forecasting.hurdle import seasonal_tsb_7
from optidemand.utils.logging_config import configure_logging
from optidemand.utils.resources import ResourceMonitor, atomic_write_json, take_system_snapshot

SUB3_STORES: tuple[str, ...] = ("CA_1", "TX_2", "WI_2")
RETRAIN_ORIGINS: tuple[int, ...] = (1745, 1773, 1801, 1829, 1857, 1885)
WEEKLY_ORIGINS: tuple[int, ...] = tuple(1745 + 7 * w for w in range(24))
CAT_IDX = [FEATURE_COLS.index(c) for c in CATEGORICAL_FEATURES]
SIM_START_D = 1746
SIM_END_D = 1913
SIM_DAYS = SIM_END_D - SIM_START_D + 1  # 168


def _load_frozen_lgbm_params(cfg) -> tuple[dict[str, Any], int]:
    manifest = json.loads((cfg.manifests_dir / "frozen_champion_manifest.json").read_text(encoding="utf-8"))
    if list(FEATURE_COLS) != list(manifest["feature_cols"]):
        raise RuntimeError("FEATURE_COLS drifted from frozen_champion_manifest.json!")
    params = dict(manifest["frozen_params"])
    # Use 10 of 24 logical threads (single worker at a time) for faster CPU throughput
    params["num_threads"] = 10
    rounds = int(manifest["frozen_num_boost_round"])
    return params, rounds


def _worker_store_bucket(store_id: str, bucket_name: str, out_dir: Path) -> None:
    """Isolated subprocess worker: trains 6 monthly origins for ONE store × ONE bucket."""
    cfg = load_data_config()
    logger = configure_logging(f"phase6_roll_{store_id}_{bucket_name}")
    params, num_rounds = _load_frozen_lgbm_params(cfg)
    bucket = next(b for b in HORIZON_BUCKETS if b.name == bucket_name)
    assert_no_holdout_access(TRAIN_END_D, allow_holdout=False)

    pq_path = cfg.root / "data" / "processed" / "m5_features" / f"{bucket.name}_train" / f"store_id={store_id}" / "features.parquet"
    items_df = pl.read_parquet(cfg.dataset.dim_items_parquet).sort("item_idx")
    n_items = items_df.height
    cols = ["d_num", "sales"] + list(FEATURE_COLS)

    out_path = out_dir / f"lgbm_{store_id}_{bucket.name}.npy"
    meta_path = out_dir / f"meta_{store_id}_{bucket.name}.json"
    if out_path.exists():
        logger.info("Shard %s already exists; skipping.", out_path.name)
        return

    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    snap_start = take_system_snapshot(out_dir)
    atomic_write_json(
        meta_path,
        {
            "store_id": store_id,
            "bucket": bucket.name,
            "status": "running",
            "started_at_utc": started_utc,
            "available_ram_start_gb": snap_start.available_ram_gb,
            "disk_free_start_gb": snap_start.disk_free_gb,
            "train_counts": [],
            "resource_metrics": None,
            "error": None,
        },
    )

    train_counts: list[dict[str, int]] = []
    status = "failed"
    err_msg: str | None = None
    shard_bytes: int | None = None
    try:
        with ResourceMonitor(f"roll_{store_id}_{bucket.name}", sample_interval_sec=0.5, temp_dir=out_dir) as mon:
            df = pl.scan_parquet(pq_path).filter(pl.col("d_num") <= TRAIN_END_D).select(cols).collect()
            d_all = df["d_num"].to_numpy().astype(np.int16)
            item_all = df["item_idx"].to_numpy().astype(np.int16)
            y_all = df["sales"].to_numpy().astype(np.float32)
            X_all = df.select(list(FEATURE_COLS)).to_numpy().astype(np.float32)
            del df
            gc.collect()

            # Verify causal feature availability strictly <= TRAIN_END_D
            if int(d_all.max()) > TRAIN_END_D:
                raise PermissionError(f"Holdout row leaked into {pq_path}: max d={d_all.max()}")

            step_len = bucket.h_max - bucket.h_min + 1
            preds = np.zeros((len(WEEKLY_ORIGINS), n_items, step_len), dtype=np.float32)

            for k, o_d in enumerate(RETRAIN_ORIGINS):
                tr_mask = d_all <= o_d
                n_tr = int(np.sum(tr_mask))
                dtrain = lgb.Dataset(
                    X_all[tr_mask],
                    label=y_all[tr_mask],
                    feature_name=list(FEATURE_COLS),
                    categorical_feature=CAT_IDX,
                    free_raw_data=True,
                )
                bst = lgb.train(params, dtrain, num_boost_round=num_rounds)
                del dtrain
                gc.collect()
                train_counts.append({"origin_d": int(o_d), "train_rows": n_tr})

                # Score the 4 weekly origins belonging to this monthly retrain cycle
                for w_off in range(4):
                    w_idx = k * 4 + w_off
                    r_origin = WEEKLY_ORIGINS[w_idx]
                    for step_i, h in enumerate(range(bucket.h_min, bucket.h_max + 1)):
                        tgt_d = r_origin + h
                        assert_valid_horizon_routing(r_origin, tgt_d, bucket)
                        if tgt_d > TRAIN_END_D:
                            # Strictly no access to holdout d > 1913; mark NaN so aggregator fills causally
                            preds[w_idx, :, step_i] = np.nan
                            continue
                        sel = d_all == tgt_d
                        if not np.any(sel):
                            continue
                        p_vals = np.maximum(bst.predict(X_all[sel]), 0.0).astype(np.float32)
                        preds[w_idx, item_all[sel], step_i] = p_vals
                del bst
                gc.collect()
                logger.info("Finished %s %s origin O_%d=%d (train_rows=%d)", store_id, bucket.name, k, o_d, n_tr)

            del X_all, y_all, d_all, item_all
            gc.collect()

            tmp = out_path.with_name(f"{out_path.stem}.tmp.npy")
            with open(tmp, "wb") as fh:
                np.save(fh, preds)
            tmp.replace(out_path)
            shard_bytes = out_path.stat().st_size
            mon.set_work_counts(processed_rows=int(preds.size), output_bytes=shard_bytes)
        status = "complete"
    except KeyboardInterrupt:
        status = "interrupted"
        err_msg = "Worker interrupted by signal."
        raise
    except BaseException as exc:
        status = "failed"
        err_msg = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        snap_end = take_system_snapshot(out_dir)
        rm = mon.metrics.to_dict() if "mon" in locals() else None
        atomic_write_json(
            meta_path,
            {
                "store_id": store_id,
                "bucket": bucket.name,
                "status": status,
                "started_at_utc": started_utc,
                "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "shard_bytes": shard_bytes,
                "disk_free_end_gb": snap_end.disk_free_gb,
                "available_ram_end_gb": snap_end.available_ram_gb,
                "train_counts": train_counts,
                "resource_metrics": rm,
                "error": err_msg,
            },
        )


def _assemble_and_build_baselines(cfg, out_dir: Path, logger) -> dict[str, Any]:
    """Assemble full (24, 9147, 28) LightGBM array + causal baselines strictly <= r_origin."""
    meta_df, sales_wide, price_wide, active_wide = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir,
        cfg.dataset.dim_items_parquet,
        cfg.dataset.dim_stores_parquet,
        max_d_num=TRAIN_END_D,
        store_ids=list(SUB3_STORES),
    )
    n_skus = len(meta_df)
    n_items = n_skus // len(SUB3_STORES)
    n_weeks = len(WEEKLY_ORIGINS)

    lgbm_weekly = np.zeros((n_weeks, n_skus, 28), dtype=np.float32)
    shard_meta = []
    for s_pos, sid in enumerate(SUB3_STORES):
        lo, hi = s_pos * n_items, (s_pos + 1) * n_items
        for b in HORIZON_BUCKETS:
            arr = np.load(out_dir / f"lgbm_{sid}_{b.name}.npy")
            lgbm_weekly[:, lo:hi, b.h_min - 1 : b.h_max] = arr
            mp = out_dir / f"meta_{sid}_{b.name}.json"
            if mp.exists():
                shard_meta.append(json.loads(mp.read_text(encoding="utf-8")))

    # Fill any NaN steps past d_1913 strictly by repeating THAT SAME origin's causal earlier weekday!
    for w_idx in range(n_weeks):
        mat = lgbm_weekly[w_idx]
        for h_i in range(28):
            bad = ~np.isfinite(mat[:, h_i])
            if np.any(bad):
                src_col = h_i % 7
                # If src_col itself is invalid (cannot happen for r_origin <= 1906), fall back to 0.0
                repl = np.where(np.isfinite(mat[bad, src_col]), mat[bad, src_col], 0.0)
                mat[bad, h_i] = repl
        lgbm_weekly[w_idx] = np.maximum(mat, 0.0)

    # Extract causal baselines at each of the 24 weekly origins strictly using sales <= r_origin
    ma28_weekly = np.zeros((n_weeks, n_skus, 28), dtype=np.float32)
    snaive7_weekly = np.zeros((n_weeks, n_skus, 28), dtype=np.float32)
    tsb_weekly = np.zeros((n_weeks, n_skus, 28), dtype=np.float32)
    stsb7_weekly = np.zeros((n_weeks, n_skus, 28), dtype=np.float32)

    grp_codes = meta_df[["store_id", "cat_id"]].astype(str).agg("|".join, axis=1).astype("category").cat.codes.to_numpy()
    t0 = time.perf_counter()
    for w_idx, r_origin in enumerate(WEEKLY_ORIGINS):
        s_hist = sales_wide[:, :r_origin]
        a_hist = active_wide[:, :r_origin]
        ma28_weekly[w_idx] = predict_baseline("moving_average_28", s_hist, a_hist, horizon=28)
        snaive7_weekly[w_idx] = predict_baseline("seasonal_naive_7", s_hist, a_hist, horizon=28)
        tsb_weekly[w_idx] = predict_baseline("tsb_intermittent", s_hist, a_hist, horizon=28)
        stsb7_weekly[w_idx] = seasonal_tsb_7(s_hist, a_hist, grp_codes, horizon=28)
    base_sec = round(time.perf_counter() - t0, 2)
    logger.info("Computed 24 weekly causal baselines for %d SKUs in %.2fs", n_skus, base_sec)

    # Build contiguous 168-day non-overlapping 1-7 day-ahead OOF arrays for residual pooling
    lgbm_oof_168 = np.concatenate([lgbm_weekly[w, :, :7] for w in range(n_weeks)], axis=1)
    snaive_oof_168 = np.concatenate([snaive7_weekly[w, :, :7] for w in range(n_weeks)], axis=1)
    ma28_oof_168 = np.concatenate([ma28_weekly[w, :, :7] for w in range(n_weeks)], axis=1)
    stsb_oof_168 = np.concatenate([stsb7_weekly[w, :, :7] for w in range(n_weeks)], axis=1)
    assert lgbm_oof_168.shape == (n_skus, SIM_DAYS)

    # Save assembled arrays
    np.save(out_dir / "weekly_lgbm.npy", lgbm_weekly)
    np.save(out_dir / "weekly_ma28.npy", ma28_weekly)
    np.save(out_dir / "weekly_snaive7.npy", snaive7_weekly)
    np.save(out_dir / "weekly_tsb.npy", tsb_weekly)
    np.save(out_dir / "weekly_stsb7.npy", stsb7_weekly)
    np.save(out_dir / "oof_lgbm_168.npy", lgbm_oof_168)
    np.save(out_dir / "oof_snaive7_168.npy", snaive_oof_168)
    np.save(out_dir / "oof_ma28_168.npy", ma28_oof_168)
    np.save(out_dir / "oof_stsb7_168.npy", stsb_oof_168)

    # Save realized 168-day demand and origin-time retail prices (no future prices!)
    y_sim = sales_wide[:, SIM_START_D - 1 : SIM_END_D].astype(np.float32)
    # Forward-fill origin-available retail prices ending at d_1745 (last observed active price)
    p_hist = price_wide[:, : SIM_START_D - 1]
    origin_prices = np.empty(n_skus, dtype=np.float32)
    for i in range(n_skus):
        row = p_hist[i]
        fin = np.flatnonzero(np.isfinite(row) & (row > 0.0))
        if fin.size > 0:
            origin_prices[i] = float(row[fin[-1]])
        else:
            # Fallback to first observed price in store metadata only if never launched before d_1745
            origin_prices[i] = 0.0
    # Store-median fallback for any never-launched SKU before d_1745
    valid_p = origin_prices > 0.0
    fallback_p = float(np.median(origin_prices[valid_p])) if np.any(valid_p) else 2.50
    origin_prices = np.where(valid_p, origin_prices, fallback_p).astype(np.float32)

    np.save(out_dir / "y_sim_168.npy", y_sim)
    np.save(out_dir / "origin_prices_d1745.npy", origin_prices)
    meta_df.to_parquet(out_dir / "meta_sub3.parquet", index=False)

    # Summary of OOF accuracy across the 168-day rolling stream (sanity check!)
    from optidemand.evaluation.metrics import compute_point_metrics

    summary = {
        "stores": list(SUB3_STORES),
        "n_skus": n_skus,
        "sim_start_d": SIM_START_D,
        "sim_end_d": SIM_END_D,
        "sim_days": SIM_DAYS,
        "retrain_origins": list(RETRAIN_ORIGINS),
        "weekly_origins": list(WEEKLY_ORIGINS),
        "baselines_sec": base_sec,
        "unlaunched_price_fallbacks": int(np.sum(~valid_p)),
        "oof_168_metrics": {
            "lgbm_direct_3bucket": compute_point_metrics(y_sim.ravel(), lgbm_oof_168.ravel()),
            "seasonal_tsb_7": compute_point_metrics(y_sim.ravel(), stsb_oof_168.ravel()),
            "moving_average_28": compute_point_metrics(y_sim.ravel(), ma28_oof_168.ravel()),
            "seasonal_naive_7": compute_point_metrics(y_sim.ravel(), snaive_oof_168.ravel()),
        },
        "shard_count": len(shard_meta),
        "max_shard_peak_rss_mb": max((m["resource_metrics"]["process_rss_peak_mb"] for m in shard_meta), default=0.0),
        "total_shard_duration_sec": round(sum(m["resource_metrics"]["duration_sec"] for m in shard_meta), 2),
        "shards": shard_meta,
    }
    (out_dir / "rolling_forecast_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--store", type=str, default="")
    parser.add_argument("--bucket", type=str, default="")
    args = parser.parse_args()

    cfg = load_data_config()
    out_dir = cfg.root / "data" / "interim" / "phase6_rolling"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker:
        _worker_store_bucket(args.store, args.bucket, out_dir)
        return

    logger = configure_logging("build_phase6_rolling")
    t0 = time.perf_counter()
    for sid in SUB3_STORES:
        for b in HORIZON_BUCKETS:
            out_path = out_dir / f"lgbm_{sid}_{b.name}.npy"
            if out_path.exists():
                logger.info("Already present: %s", out_path.name)
                continue
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--store",
                sid,
                "--bucket",
                b.name,
            ]
            logger.info("Launching isolated worker: %s %s", sid, b.name)
            rc = subprocess.call(cmd)
            if rc != 0:
                raise RuntimeError(f"Worker failed for {sid} {b.name} with exit code {rc}")

    summary = _assemble_and_build_baselines(cfg, out_dir, logger)
    logger.info(
        "Completed rolling forecasts in %.1fs | max RSS %.1f MB | OOF LGBM WMAPE=%.4f RMSE=%.4f Bias=%.4f",
        time.perf_counter() - t0,
        summary["max_shard_peak_rss_mb"],
        summary["oof_168_metrics"]["lgbm_direct_3bucket"]["wmape"],
        summary["oof_168_metrics"]["lgbm_direct_3bucket"]["rmse"],
        summary["oof_168_metrics"]["lgbm_direct_3bucket"]["pct_bias"],
    )


if __name__ == "__main__":
    main()
