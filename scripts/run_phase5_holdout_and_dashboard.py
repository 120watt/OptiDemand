"""Phase 5 (Post-Gate-2 ONLY): Single untouched final holdout scoring + interactive Checkpoint 2 HTML dashboard.

DO NOT run this script before Codex Review Gate 2 approves the frozen champion manifest!
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import torch

from optidemand.data.config import load_data_config
from optidemand.data.extract_and_validate import sha256_file
from optidemand.evaluation.metrics import (
    M5HierarchicalEvaluator,
    compute_demand_regimes_origin,
    compute_point_metrics,
    enforce_non_negative_monotonic_quantiles,
    interval_coverage,
    interval_width,
    load_store_meta_and_wide,
    pinball_loss,
    quantile_crossing_rate,
)
from optidemand.features.hierarchy import build_daily_hierarchy_aggregates
from optidemand.features.pipeline import FEATURE_COLS, compute_features_for_store
from optidemand.features.splits import (
    FINAL_HOLDOUT_FOLD,
    HORIZON_BUCKETS,
    assert_valid_horizon_routing,
)
from optidemand.forecasting.baselines import BASELINE_REGISTRY, predict_baseline
from optidemand.forecasting.dl_gru import GruConfig, RetailGRU
from optidemand.utils.logging_config import configure_logging

ALL_STORES = ("CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3")


def _score_locked_holdout(cfg, logger) -> dict[str, Any]:
    manifest = json.loads((cfg.manifests_dir / "frozen_champion_manifest.json").read_text(encoding="utf-8"))
    model_dir = cfg.root / "artifacts" / "models" / "lgbm_store_direct"
    # Verify frozen artifact integrity (SHA-256) and exact feature ordering before scoring holdout!
    assert list(FEATURE_COLS) == manifest["feature_cols"], "Manifest feature ordering mismatch!"
    for fname, expected_sha in manifest["model_sha256"].items():
        actual_sha = sha256_file(model_dir / fname)
        assert actual_sha == expected_sha, f"Model checksum mismatch for {fname}!"

    origin_d = FINAL_HOLDOUT_FOLD.origin_d  # 1913
    h_start = FINAL_HOLDOUT_FOLD.val_start_d  # 1914
    h_end = FINAL_HOLDOUT_FOLD.val_end_d  # 1941

    # Load full wide matrices up to 1941 ONLY for scoring targets; ALL history passed to models ends at 1913!
    meta_df, sales_all, price_all, active_all = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir,
        cfg.dataset.dim_items_parquet,
        cfg.dataset.dim_stores_parquet,
        max_d_num=h_end,
    )
    hist_s = sales_all[:, :origin_d].astype(np.float64)
    hist_p = price_all[:, origin_d - 28 : origin_d]
    hist_s28 = sales_all[:, origin_d - 28 : origin_d]
    rev28 = np.sum(np.where(np.isfinite(hist_p), hist_s28 * hist_p, 0.0), axis=1).astype(np.float64)
    ev = M5HierarchicalEvaluator(meta_df, hist_s, rev28)
    regimes = compute_demand_regimes_origin(sales_all[:, :origin_d], active_all[:, :origin_d])
    y_true = sales_all[:, h_start - 1 : h_end].astype(np.float64)

    # Build holdout-origin hierarchy table STRICTLY <= origin_d (pad 1914..1941 with NULLs so shift(H) works identically to inference!)
    hier_dir = cfg.root / "data" / "interim" / "hier_daily_holdout_origin"
    hier_paths = build_daily_hierarchy_aggregates(cfg, hier_dir, max_d_num=origin_d, allow_holdout=False)
    hier_tables_raw = {k: pl.read_parquet(p) for k, p in hier_paths.items()}
    key_cols_map = {
        "store": ["store_idx"],
        "state": ["state_id"],
        "store_cat": ["store_idx", "cat_id"],
        "store_dept": ["store_idx", "dept_id"],
        "item": ["item_idx"],
    }
    fut_days = pl.DataFrame({"d_num": list(range(h_start, h_end + 1))})
    hier_padded: dict[str, pl.DataFrame] = {}
    for k, gcols in key_cols_map.items():
        raw_df = hier_tables_raw[k]
        val_col = [c for c in raw_df.columns if c not in gcols and c != "d_num"][0]
        fut = (
            raw_df.select(gcols)
            .unique()
            .join(fut_days, how="cross")
            .with_columns(pl.lit(None, dtype=pl.Float32).alias(val_col))
        )
        hier_padded[k] = pl.concat(
            [raw_df.select(gcols + ["d_num", val_col]), fut.with_columns(pl.col("d_num").cast(raw_df.schema["d_num"]))]
        )

    cal_df = pl.read_parquet(cfg.dataset.dim_calendar_parquet)
    items_df = pl.read_parquet(cfg.dataset.dim_items_parquet)
    stores_df = pl.read_parquet(cfg.dataset.dim_stores_parquet)

    n_items = 3049
    lgb_preds = np.zeros((len(ALL_STORES) * n_items, 28), dtype=np.float32)
    q_raw = np.zeros((len(ALL_STORES) * n_items, 28, 4), dtype=np.float32)
    q_tags = ("P10", "P50", "P90", "P95")

    t_inf_total = 0.0
    for s_pos, sid in enumerate(ALL_STORES):
        lo = s_pos * n_items
        # Blank future sales & prices strictly after origin_d=1913 (guaranteed ZERO holdout feature leakage!)
        sales_df = (
            pl.scan_parquet(cfg.dataset.sales_parquet_dir / f"store_id={sid}" / "data.parquet")
            .filter(pl.col("d_num") <= h_end)
            .select(["d_num", "item_idx", "store_idx", "sales", "sell_price", "is_pre_launch_price", "snap_active"])
            .collect()
            .with_columns(
                pl.when(pl.col("d_num") > origin_d).then(pl.lit(None, dtype=pl.Float32)).otherwise(pl.col("sales").cast(pl.Float32)).alias("sales"),
                pl.when(pl.col("d_num") > origin_d).then(pl.lit(None, dtype=pl.Float32)).otherwise(pl.col("sell_price").cast(pl.Float32)).alias("sell_price"),
            )
        )

        for b in HORIZON_BUCKETS:
            lo_d = h_start + b.h_min - 1
            hi_d = h_start + b.h_max - 1
            for td in range(lo_d, hi_d + 1):
                assert_valid_horizon_routing(origin_d=origin_d, target_d=td, bucket=b)
            feat = compute_features_for_store(
                sales_df=sales_df,
                calendar_df=cal_df,
                items_df=items_df,
                stores_df=stores_df,
                hier_tables=hier_padded,
                horizon_shift=b.shift_days,
                active_target_only=False,  # full 30,490 panel at holdout!
            ).filter((pl.col("d_num") >= lo_d) & (pl.col("d_num") <= hi_d))
            X_h = feat.select(list(FEATURE_COLS)).to_numpy().astype(np.float32)
            d_h = feat["d_num"].to_numpy().astype(np.int32)
            i_h = feat["item_idx"].to_numpy().astype(np.int32)

            bst = lgb.Booster(model_file=str(model_dir / f"{b.name}_{sid}.txt"))
            t0 = time.perf_counter()
            preds_h = np.maximum(bst.predict(X_h), 0.0).astype(np.float32)
            t_inf_total += time.perf_counter() - t0
            lgb_preds[lo + i_h, d_h - h_start] = preds_h
            del bst, feat, X_h

        # Full 28d H28 quantiles using blanked future panel
        feat_q = compute_features_for_store(
            sales_df=sales_df,
            calendar_df=cal_df,
            items_df=items_df,
            stores_df=stores_df,
            hier_tables=hier_padded,
            horizon_shift=28,
            active_target_only=False,
        ).filter((pl.col("d_num") >= h_start) & (pl.col("d_num") <= h_end))
        X_q = feat_q.select(list(FEATURE_COLS)).to_numpy().astype(np.float32)
        d_q = feat_q["d_num"].to_numpy().astype(np.int32)
        i_q = feat_q["item_idx"].to_numpy().astype(np.int32)
        for qi, qtag in enumerate(q_tags):
            bq = lgb.Booster(model_file=str(model_dir / f"Q_{qtag}_{sid}.txt"))
            q_raw[lo + i_q, d_q - h_start, qi] = np.maximum(bq.predict(X_q), 0.0).astype(np.float32)
            del bq
        del sales_df, feat_q, X_q
        gc.collect()
        logger.info("Holdout scored store %s (zero holdout inputs).", sid)

    # Save final holdout predictions for Phase 6 inventory optimization & dashboard!
    pred_dir = cfg.root / "artifacts" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.save(pred_dir / "lgbm_direct_holdout_point.npy", lgb_preds)
    q_fixed = enforce_non_negative_monotonic_quantiles(q_raw.reshape(-1, 4)).reshape(q_raw.shape).astype(np.float32)
    np.save(pred_dir / "lgbm_h28_holdout_quantiles_fixed.npy", q_fixed)

    # Score all 7 baselines on exact same holdout (d_1914..d_1941)
    leaderboard = []
    baseline_holdout_preds: dict[str, np.ndarray] = {}
    for bname in BASELINE_REGISTRY:
        bp = predict_baseline(bname, sales_all[:, :origin_d], active_all[:, :origin_d], 28).astype(np.float64)
        baseline_holdout_preds[bname] = bp.astype(np.float32)
        hr = ev.score(y_true, bp)
        pt = compute_point_metrics(y_true.ravel(), bp.ravel())
        leaderboard.append({"model": bname, "scope": "all_10_stores_30490", "wrmsse": hr["wrmsse"], **pt})

    hr_lgb = ev.score(y_true, lgb_preds.astype(np.float64))
    pt_lgb = compute_point_metrics(y_true.ravel(), lgb_preds.ravel())
    leaderboard.append({"model": "lgbm_store_direct_3bucket", "scope": "all_10_stores_30490", "wrmsse": hr_lgb["wrmsse"], **pt_lgb})
    leaderboard = sorted(leaderboard, key=lambda r: r["wrmsse"])

    # Score locked PyTorch GRU on exact same 600-series sample on holdout (using train-only scales <= 1913!)
    gru_dir = cfg.root / "artifacts" / "models" / "gru_sample"
    assert sha256_file(gru_dir / "sample_indices.npy") == manifest["gru_sample_indices_sha256"]
    assert sha256_file(gru_dir / "train_only_scales.npy") == manifest["gru_train_only_scales_sha256"]
    sample_idx = np.load(gru_dir / "sample_indices.npy")
    gru_payload = torch.load(gru_dir / "gru_checkpoint.pt", map_location="cpu", weights_only=True)
    assert sha256_file(gru_dir / "gru_checkpoint.pt") == manifest["gru_checkpoint_sha256"]
    gru_cfg = GruConfig(**gru_payload["config"])
    gru_model = RetailGRU(gru_cfg)
    gru_model.load_state_dict(gru_payload["state_dict"])
    gru_model.eval()
    scales_h = np.load(gru_dir / "train_only_scales.npy")  # strictly <= 1885 (even stricter!)
    cal_h = cal_df.filter(pl.col("d_num") <= origin_d).sort("d_num")
    wday = cal_h["wday"].to_numpy().astype(np.float32) - 1.0
    month = cal_h["month"].to_numpy().astype(np.float32) - 1.0
    cal_covs = np.stack([np.sin(2 * np.pi * wday / 7), np.cos(2 * np.pi * wday / 7), np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)], axis=1).astype(np.float32)
    snap_map = {
        "CA": cal_h["snap_CA"].to_numpy().astype(np.float32),
        "TX": cal_h["snap_TX"].to_numpy().astype(np.float32),
        "WI": cal_h["snap_WI"].to_numpy().astype(np.float32),
    }
    x_gru = np.empty((len(sample_idx), gru_cfg.lookback, 6), dtype=np.float32)
    for k, si in enumerate(sample_idx):
        win_s = sales_all[si, origin_d - gru_cfg.lookback : origin_d] / scales_h[k]
        x_gru[k, :, 0] = win_s
        x_gru[k, :, 1:5] = cal_covs[origin_d - gru_cfg.lookback : origin_d]
        x_gru[k, :, 5] = snap_map[str(meta_df.iloc[si]["state_id"])][origin_d - gru_cfg.lookback : origin_d]
    with torch.no_grad():
        gru_h_preds = (gru_model(torch.from_numpy(x_gru)).numpy() * scales_h[:, None]).astype(np.float32)
    y_true_sub = y_true[sample_idx]
    gru_holdout_comp = {
        "pytorch_gru_600": compute_point_metrics(y_true_sub.ravel(), gru_h_preds.ravel()),
        "lgbm_direct_3bucket_600": compute_point_metrics(y_true_sub.ravel(), lgb_preds[sample_idx].ravel()),
        "seasonal_naive_7_600": compute_point_metrics(y_true_sub.ravel(), baseline_holdout_preds["seasonal_naive_7"][sample_idx].ravel()),
        "tsb_intermittent_600": compute_point_metrics(y_true_sub.ravel(), baseline_holdout_preds["tsb_intermittent"][sample_idx].ravel()),
    }

    # Quantile holdout evaluation
    y_flat = y_true.ravel()
    q_raw_flat = q_raw.reshape(-1, 4).astype(np.float64)
    q_fix_flat = q_fixed.reshape(-1, 4).astype(np.float64)
    alphas = (0.10, 0.50, 0.90, 0.95)
    q_holdout = {
        "raw_crossing_note": "Measured after non-negative clipping (np.maximum(pred, 0.0)) and before ascending monotonic sort repair.",
        "raw_crossing_rate_before_repair": round(quantile_crossing_rate(q_raw_flat), 6),
        "crossing_rate_after_repair": round(quantile_crossing_rate(q_fix_flat), 6),
        "pinball_loss": {f"P{int(a * 100)}": round(pinball_loss(y_flat, q_fix_flat[:, i], a), 5) for i, a in enumerate(alphas)},
        "p10_p90_empirical_coverage": round(interval_coverage(y_flat, q_fix_flat[:, 0], q_fix_flat[:, 2]), 5),
        "p10_p90_mean_width": round(interval_width(q_fix_flat[:, 0], q_fix_flat[:, 2]), 5),
        "p10_p95_empirical_coverage": round(interval_coverage(y_flat, q_fix_flat[:, 0], q_fix_flat[:, 3]), 5),
        "p10_p95_mean_width": round(interval_width(q_fix_flat[:, 0], q_fix_flat[:, 3]), 5),
    }

    # Save seasonal_naive_7 & tsb holdout predictions for dashboard comparison
    np.save(pred_dir / "snaive7_holdout.npy", baseline_holdout_preds["seasonal_naive_7"])
    np.save(pred_dir / "tsb_holdout.npy", baseline_holdout_preds["tsb_intermittent"])

    # Compute improvement vs baselines
    snaive_row = next(r for r in leaderboard if r["model"] == "seasonal_naive_7")
    tsb_row = next(r for r in leaderboard if r["model"] == "tsb_intermittent")
    improvement = {
        "wrmsse_vs_seasonal_naive_pct": round(100.0 * (snaive_row["wrmsse"] - hr_lgb["wrmsse"]) / snaive_row["wrmsse"], 2),
        "wrmsse_vs_tsb_pct": round(100.0 * (tsb_row["wrmsse"] - hr_lgb["wrmsse"]) / tsb_row["wrmsse"], 2),
        "wmape_vs_seasonal_naive_pct": round(100.0 * (snaive_row["wmape"] - pt_lgb["wmape"]) / snaive_row["wmape"], 2),
        "wmape_vs_tsb_pct": round(100.0 * (tsb_row["wmape"] - pt_lgb["wmape"]) / tsb_row["wmape"], 2),
        "rmse_vs_seasonal_naive_pct": round(100.0 * (snaive_row["rmse"] - pt_lgb["rmse"]) / snaive_row["rmse"], 2),
        "rmse_vs_tsb_pct": round(100.0 * (tsb_row["rmse"] - pt_lgb["rmse"]) / tsb_row["rmse"], 2),
    }

    holdout_report = {
        "scored_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "holdout_period": "d_1914..d_1941 (2016-04-25 to 2016-05-22, 853,720 obs, 30,490 series x 28 days)",
        "frozen_manifest_commit": manifest["git_commit"],
        "inference_time_sec_all30_models": round(t_inf_total, 3),
        "leaderboard_all10_holdout": leaderboard,
        "lgbm_improvement_vs_baselines": improvement,
        "lgbm_holdout_12level_wrmsse": hr_lgb,
        "lgbm_holdout_horizons": {
            "h1_7": compute_point_metrics(y_true[:, :7].ravel(), lgb_preds[:, :7].ravel()),
            "h8_14": compute_point_metrics(y_true[:, 7:14].ravel(), lgb_preds[:, 7:14].ravel()),
            "h15_28": compute_point_metrics(y_true[:, 14:28].ravel(), lgb_preds[:, 14:28].ravel()),
            "cum_1_14": compute_point_metrics(y_true[:, :14].ravel(), lgb_preds[:, :14].ravel()),
            "cum_1_28": pt_lgb,
        },
        "lgbm_holdout_by_regime": {
            r: compute_point_metrics(y_true[regimes == r].ravel(), lgb_preds[regimes == r].ravel())
            for r in sorted(set(str(x) for x in regimes))
        },
        "lgbm_holdout_by_store": {
            sid: compute_point_metrics(y_true[(meta_df["store_id"] == sid).to_numpy()].ravel(), lgb_preds[(meta_df["store_id"] == sid).to_numpy()].ravel())
            for sid in ALL_STORES
        },
        "quantiles_holdout_h28": q_holdout,
        "matched_600series_gru_holdout": gru_holdout_comp,
    }
    out_path = cfg.benchmarks_dir / "phase5_final_holdout_report.json"
    out_path.write_text(json.dumps(holdout_report, indent=2), encoding="utf-8")
    logger.info("FINAL HOLDOUT COMPLETE! LightGBM WRMSSE=%.5f (%.2f%% vs SNaive7) | WMAPE=%.4f (%.2f%% vs TSB) | RMSE=%.4f",
                hr_lgb["wrmsse"], improvement["wrmsse_vs_seasonal_naive_pct"], pt_lgb["wmape"], improvement["wmape_vs_tsb_pct"], pt_lgb["rmse"])
    return holdout_report


def _build_checkpoint2_dashboard(cfg, holdout_rep: dict[str, Any]) -> None:
    """Build self-contained interactive engineering review dashboard (Manual Checkpoint 2)."""
    pre_rep = json.loads((cfg.benchmarks_dir / "phase5_pre_holdout_report.json").read_text(encoding="utf-8"))
    ab_rep = json.loads((cfg.benchmarks_dir / "phase4b_ablations_and_arch.json").read_text(encoding="utf-8"))
    f4_full = json.loads((cfg.benchmarks_dir / "phase4b_full_10store_training.json").read_text(encoding="utf-8"))
    p4a = json.loads((cfg.benchmarks_dir / "phase4a_baselines_and_rss.json").read_text(encoding="utf-8"))

    # Select ~60 real series across ALL 10 stores, 3 categories, and 4 regimes for interactive client-side drilling!
    meta_df, sales_all, _, active_all = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir,
        cfg.dataset.dim_items_parquet,
        cfg.dataset.dim_stores_parquet,
        max_d_num=1941,
    )
    regimes = compute_demand_regimes_origin(sales_all[:, :1913], active_all[:, :1913])
    pred_dir = cfg.root / "artifacts" / "predictions"
    lgb_h = np.load(pred_dir / "lgbm_direct_holdout_point.npy")
    q_h = np.load(pred_dir / "lgbm_h28_holdout_quantiles_fixed.npy")
    sn_h = np.load(pred_dir / "snaive7_holdout.npy")
    tsb_h = np.load(pred_dir / "tsb_holdout.npy")
    cal_df = pl.read_parquet(cfg.dataset.dim_calendar_parquet).filter((pl.col("d_num") >= 1858) & (pl.col("d_num") <= 1941)).sort("d_num")
    dates_84 = [str(d) for d in cal_df["date"].to_list()]  # 56d history + 28d holdout

    series_payload = []
    rng = np.random.default_rng(7)
    picked_set: set[int] = set()
    for sid in ALL_STORES:
        st_idx = np.flatnonzero((meta_df["store_id"] == sid).to_numpy())
        for reg_name in ("Smooth", "Erratic", "Intermittent", "Lumpy"):
            pool = st_idx[regimes[st_idx] == reg_name]
            if len(pool) > 0:
                pick = int(rng.choice(pool))
                picked_set.add(pick)
        # Also include top seller of each store
        top_i = int(st_idx[np.argmax(np.sum(sales_all[st_idx, :1913], axis=1))])
        picked_set.add(top_i)

    for i in sorted(picked_set):
        series_payload.append({
            "store": str(meta_df.iloc[i]["store_id"]),
            "item": str(meta_df.iloc[i]["item_id"]),
            "cat": str(meta_df.iloc[i]["cat_id"]),
            "dept": str(meta_df.iloc[i]["dept_id"]),
            "regime": str(regimes[i]),
            "hist56": [int(x) for x in sales_all[i, 1857:1913]],
            "actual28": [int(x) for x in sales_all[i, 1913:1941]],
            "lgbm28": [round(float(x), 3) for x in lgb_h[i]],
            "p10": [round(float(x), 3) for x in q_h[i, :, 0]],
            "p50": [round(float(x), 3) for x in q_h[i, :, 1]],
            "p90": [round(float(x), 3) for x in q_h[i, :, 2]],
            "snaive28": [round(float(x), 3) for x in sn_h[i]],
            "tsb28": [round(float(x), 3) for x in tsb_h[i]],
        })

    # Embed compact Plotly JS once via local package so dashboard works 100% OFFLINE!
    from pathlib import Path as _P

    import plotly
    plotly_js = (_P(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text(encoding="utf-8")

    payload = {
        "dates84": dates_84,
        "series": series_payload,
        "holdout": holdout_rep,
        "pre_holdout": {
            "leaderboard": pre_rep["fold4_leaderboard_all10"],
            "age_groups": pre_rep["lgbm_fold4_by_age_at_origin"],
            "regimes": pre_rep["lgbm_fold4_by_regime"],
            "quantiles": pre_rep["quantiles_fold4_h28"],
            "explainability": pre_rep["explainability"],
            "replay": pre_rep["historical_replay_monitoring"],
            "gru600": pre_rep["matched_600series_gru_comparison"],
            "best10": pre_rep["best_10_series_by_rmse"],
            "worst10": pre_rep["worst_10_series_by_rmse"],
        },
        "ablations": {
            "objectives": ab_rep["objective_ablation_ca1_f3"],
            "hps": ab_rep["hp_tuning_ca1_f3"],
            "xgb": ab_rep["xgboost_comparison_ca1_f3"],
            "arch": ab_rep["architecture_comparison_3stores_f3"],
        },
        "resources": {
            "unique_active_train_rows": f4_full["unique_active_training_rows_d1_1913"],
            "total_duration_sec": f4_full["total_duration_sec"],
            "total_artifact_mb": f4_full["total_artifact_mb"],
            "per_store": f4_full["per_store_stats"],
            "ca1_probe_rss_mb": p4a["ca1_lgbm_tweedie_rss_probe"]["resource_metrics"]["process_rss_peak_mb"],
        },
    }

    data_json = json.dumps(payload)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>OptiDemand — Checkpoint 2 Model Evaluation Dashboard</title>
<style>
  :root {{ --bg:#f4f6f9; --card:#fff; --line:#e2e8f0; --text:#0f172a; --muted:#475569; --accent:#0f766e; --blue:#2563eb; --amber:#d97706; --red:#dc2626; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }}
  header {{ background:#0f172a; color:#fff; padding:22px 28px; border-bottom:4px solid var(--accent); }}
  header h1 {{ margin:0 0 4px; font-size:22px; }}
  header p {{ margin:0; color:#cbd5e1; font-size:13px; }}
  main {{ max-width:1440px; margin:18px auto; padding:0 18px 48px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:12px; background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin-bottom:16px; align-items:end; }}
  .ctrl label {{ display:block; font-size:11px; text-transform:uppercase; letter-spacing:0.04em; color:var(--muted); margin-bottom:4px; font-weight:600; }}
  .ctrl select {{ padding:6px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:13px; background:#fff; min-width:145px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:11px; text-transform:uppercase; color:var(--muted); letter-spacing:0.04em; }}
  .kpi .val {{ font-size:22px; font-weight:700; margin-top:3px; }}
  .kpi .sub {{ font-size:11.5px; color:var(--muted); margin-top:2px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:16px; }}
  @media (max-width:980px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px 20px; margin-bottom:16px; }}
  .card h2 {{ margin:0 0 4px; font-size:16px; }}
  .subtext {{ font-size:12.5px; color:var(--muted); margin:0 0 10px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid var(--line); text-align:left; }}
  th {{ background:#f8fafc; font-weight:600; color:var(--muted); }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  tr.champ td {{ background:#f0fdfa; font-weight:600; }}
  .note {{ background:#fffbeb; border-left:4px solid #f59e0b; padding:10px 14px; border-radius:6px; font-size:12.5px; margin-bottom:16px; }}
</style>
<script>{plotly_js}</script>
</head>
<body>
<header>
  <h1>OptiDemand — Manual Checkpoint 2: Model Evaluation &amp; Explainability Dashboard</h1>
  <p>Official M5 Forecasting (30,490 series) | Untouched Final Holdout: 2016-04-25 → 2016-05-22 (d_1914..d_1941, 853,720 obs) | 100% offline</p>
</header>
<main>
  <div class="note">
    <strong>Engineering Review Notice:</strong> Final holdout (<code>d_1914..d_1941</code>) was scored <em>once</em> after freezing the champion manifest and passing Codex Review Gate 2.
    SHAP values are attributions, <strong>not causal effects</strong>. Historical replay monitoring covers Folds 1–4 chronologically — <strong>not live production monitoring</strong>.
    PyTorch GRU metrics reflect a bounded <strong>600-series CPU subset</strong>, never full 59M rows.
  </div>

  <div class="kpis" id="kpiRow"></div>

  <div class="controls">
    <div class="ctrl"><label>Store</label><select id="selStore"></select></div>
    <div class="ctrl"><label>Category</label><select id="selCat"></select></div>
    <div class="ctrl"><label>Demand Regime</label><select id="selRegime"></select></div>
    <div class="ctrl"><label>Product (Sampled Series)</label><select id="selProduct" style="min-width:210px"></select></div>
    <div class="ctrl"><label>Primary Model</label>
      <select id="selModel">
        <option value="lgbm28">LightGBM Direct 3-Bucket</option>
        <option value="snaive28">Seasonal Naive (7d)</option>
        <option value="tsb28">TSB Intermittent</option>
      </select>
    </div>
    <div class="ctrl"><label>Compare With</label>
      <select id="selCompare">
        <option value="snaive28">Seasonal Naive (7d)</option>
        <option value="tsb28">TSB Intermittent</option>
        <option value="lgbm28">LightGBM Direct 3-Bucket</option>
        <option value="none">None</option>
      </select>
    </div>
    <div class="ctrl"><label>Forecast Horizon</label>
      <select id="selHorizon">
        <option value="28">28 Days (Full Holdout)</option>
        <option value="14">14 Days</option>
        <option value="7">7 Days</option>
      </select>
    </div>
  </div>

  <section class="card">
    <h2 id="seriesTitle">Historical vs Forecasted Demand &amp; P10–P90 Interval</h2>
    <p class="subtext" id="seriesMeta"></p>
    <div id="chartSeries" style="height:400px"></div>
  </section>

  <div class="grid2">
    <section class="card">
      <h2>Final Holdout Leaderboard (All 30,490 Series, 853,720 Obs)</h2>
      <p class="subtext">Lower WRMSSE, WMAPE, and RMSE are better. Ranked by official 12-level M5 WRMSSE.</p>
      <table id="tblLeaderboard"></table>
    </section>
    <section class="card">
      <h2>WRMSSE &amp; Accuracy Comparison vs Baselines</h2>
      <p class="subtext">Holdout horizon breakdown (7d / 14d / 28d) &amp; matched 600-series PyTorch GRU vs LightGBM.</p>
      <div id="chartModels" style="height:310px"></div>
    </section>
  </div>

  <div class="grid2">
    <section class="card">
      <h2>Feature Attribution (Top 15 Mean |SHAP|, 3 States)</h2>
      <p class="subtext">TreeExplainer on 1,500 sampled rows across CA_1, TX_2, WI_2 (non-causal attribution).</p>
      <div id="chartShap" style="height:380px"></div>
    </section>
    <section class="card">
      <h2>Store × Metric Error Profile (Holdout)</h2>
      <p class="subtext">WMAPE and RMSE across all 10 stores under identical origin-safe predictions.</p>
      <div id="chartStoreErr" style="height:380px"></div>
    </section>
  </div>

  <div class="grid2">
    <section class="card">
      <h2>Demand Regime &amp; Age Breakdown (Pre-Holdout Fold 4)</h2>
      <p class="subtext">Filter regimes above to inspect individual SKUs. Cold-start/short-history counts reflect origin-time age.</p>
      <table id="tblRegimes"></table>
    </section>
    <section class="card">
      <h2>Historical Replay Drift (Folds 1–4, 3 States)</h2>
      <p class="subtext">WMAPE and P10–P90 empirical coverage across sequential rolling origins (not live production monitoring).</p>
      <div id="chartReplay" style="height:290px"></div>
    </section>
  </div>

  <section class="card">
    <h2>Phase 4B Ablation, XGBoost &amp; Resource Summary</h2>
    <p class="subtext">Strict Fold 3 isolation for ablations, tuning &amp; architecture choice; peak RSS measured via live OS sampling.</p>
    <div id="chartResources" style="height:330px"></div>
    <table id="tblAblations" style="margin-top:12px"></table>
  </section>
</main>
<script>
const D = {data_json};
const hLB = D.holdout.leaderboard_all10_holdout;
const lgbH = hLB.find(r => r.model === 'lgbm_store_direct_3bucket');
const imp = D.holdout.lgbm_improvement_vs_baselines;
const qH = D.holdout.quantiles_holdout_h28;

document.getElementById('kpiRow').innerHTML = [
  ['Active Training Rows', D.resources.unique_active_train_rows.toLocaleString(), 'd_1..d_1913 across 10 stores'],
  ['Holdout WRMSSE (12-lvl)', lgbH.wrmsse.toFixed(4), `${{imp.wrmsse_vs_seasonal_naive_pct > 0 ? '-' : '+'}}${{Math.abs(imp.wrmsse_vs_seasonal_naive_pct)}}% vs SNaive7`],
  ['Holdout WMAPE', (lgbH.wmape * 100).toFixed(2) + '%', `${{imp.wmape_vs_tsb_pct > 0 ? '-' : '+'}}${{Math.abs(imp.wmape_vs_tsb_pct)}}% vs TSB`],
  ['Holdout RMSE', lgbH.rmse.toFixed(4), `${{imp.rmse_vs_tsb_pct > 0 ? '-' : '+'}}${{Math.abs(imp.rmse_vs_tsb_pct)}}% vs TSB`],
  ['P10–P90 Coverage', (qH.p10_p90_empirical_coverage * 100).toFixed(1) + '%', `Target 80% | Width ${{qH.p10_p90_mean_width.toFixed(2)}}`],
  ['Raw Q-Crossing Rate', (qH.raw_crossing_rate_before_repair * 100).toFixed(2) + '%', '0.00% after monotonic repair'],
  ['Holdout Inference', D.holdout.inference_time_sec_all30_models.toFixed(2) + 's', '30 models × 30,490 SKUs'],
].map(([l,v,s]) => `<div class="kpi"><div class="lbl">${{l}}</div><div class="val">${{v}}</div><div class="sub">${{s}}</div></div>`).join('');

// Controls population
const selStore = document.getElementById('selStore');
const selCat = document.getElementById('selCat');
const selRegime = document.getElementById('selRegime');
const selProduct = document.getElementById('selProduct');
const selModel = document.getElementById('selModel');
const selCompare = document.getElementById('selCompare');
const selHorizon = document.getElementById('selHorizon');

const fillSel = (el, vals, allLabel) => {{
  el.innerHTML = (allLabel ? `<option value="ALL">${{allLabel}}</option>` : '') + vals.map(v => `<option value="${{v}}">${{v}}</option>`).join('');
}};
fillSel(selStore, [...new Set(D.series.map(s => s.store))].sort(), 'All Stores');
fillSel(selCat, [...new Set(D.series.map(s => s.cat))].sort(), 'All Categories');
fillSel(selRegime, [...new Set(D.series.map(s => s.regime))].sort(), 'All Regimes');

function refreshProducts() {{
  const filtered = D.series.filter(s =>
    (selStore.value === 'ALL' || s.store === selStore.value) &&
    (selCat.value === 'ALL' || s.cat === selCat.value) &&
    (selRegime.value === 'ALL' || s.regime === selRegime.value)
  );
  selProduct.innerHTML = filtered.map((s, idx) => `<option value="${{D.series.indexOf(s)}}">${{s.store}} | ${{s.item}} (${{s.regime}})</option>`).join('');
  if (filtered.length > 0) renderSeries();
}}

function renderSeries() {{
  const idx = parseInt(selProduct.value || '0', 10);
  const s = D.series[idx];
  const H = parseInt(selHorizon.value, 10);
  const xHist = D.dates84.slice(0, 56);
  const xFut = D.dates84.slice(56, 56 + H);
  const yAct = s.actual28.slice(0, H);
  const mKey = selModel.value;
  const cKey = selCompare.value;
  const labelMap = {{ lgbm28: 'LightGBM Direct 3-Bucket', snaive28: 'Seasonal Naive (7d)', tsb28: 'TSB Intermittent' }};
  const yMain = s[mKey].slice(0, H);
  const maeMain = yAct.reduce((a, y, i) => a + Math.abs(y - yMain[i]), 0) / H;
  const biasMain = yAct.reduce((a, y, i) => a + (yMain[i] - y), 0) / H;

  document.getElementById('seriesTitle').textContent = `${{s.store}} / ${{s.item}} — ${{H}}-Day Untouched Holdout Forecast`;
  document.getElementById('seriesMeta').textContent = `Category: ${{s.cat}} | Dept: ${{s.dept}} | Regime: ${{s.regime}} | ${{labelMap[mKey]}} MAE: ${{maeMain.toFixed(3)}} | Bias: ${{biasMain.toFixed(3)}}`;

  const traces = [
    {{ x: xHist.concat(xFut), y: s.hist56.concat(yAct), name: 'Actual Sales', line: {{ color: '#0f172a', width: 1.8 }}, mode: 'lines+markers', marker: {{ size: 3 }} }},
    {{ x: xFut, y: s.p90.slice(0, H), mode: 'lines', line: {{ width: 0 }}, showlegend: false, hoverinfo: 'skip' }},
    {{ x: xFut, y: s.p10.slice(0, H), mode: 'lines', fill: 'tonexty', fillcolor: 'rgba(15,118,110,0.16)', line: {{ width: 0 }}, name: 'P10–P90 Band (H28 Quantile)' }},
    {{ x: xFut, y: yMain, name: labelMap[mKey], line: {{ color: '#0f766e', width: 2.3 }} }},
  ];
  if (cKey !== 'none' && cKey !== mKey) {{
    traces.push({{ x: xFut, y: s[cKey].slice(0, H), name: labelMap[cKey], line: {{ color: '#d97706', width: 1.9, dash: 'dash' }} }});
  }}
  Plotly.newPlot('chartSeries', traces, {{
    margin: {{ t: 18, r: 20, b: 36, l: 48 }},
    hovermode: 'x unified',
    shapes: [{{ type: 'line', x0: xFut[0], x1: xFut[0], y0: 0, y1: 1, yref: 'paper', line: {{ color: '#dc2626', dash: 'dot', width: 1.5 }} }}],
  }}, {{ responsive: true }});
}}

[selStore, selCat, selRegime].forEach(el => el.addEventListener('change', refreshProducts));
[selProduct, selModel, selCompare, selHorizon].forEach(el => el.addEventListener('change', renderSeries));
refreshProducts();

// Leaderboard table
document.getElementById('tblLeaderboard').innerHTML =
  '<thead><tr><th>Model</th><th class="num">WRMSSE</th><th class="num">WMAPE</th><th class="num">RMSE</th><th class="num">MAE</th><th class="num">Bias</th></tr></thead><tbody>' +
  hLB.map(r => `<tr class="${{r.model === 'lgbm_store_direct_3bucket' ? 'champ' : ''}}"><td>${{r.model}}</td><td class="num">${{r.wrmsse.toFixed(5)}}</td><td class="num">${{(r.wmape*100).toFixed(2)}}%</td><td class="num">${{r.rmse.toFixed(4)}}</td><td class="num">${{r.mae.toFixed(4)}}</td><td class="num">${{r.bias.toFixed(4)}}</td></tr>`).join('') + '</tbody>';

// Matched 600-series GRU vs LightGBM vs Baselines bar chart
const gC = D.holdout.matched_600series_gru_holdout;
const gNames = Object.keys(gC);
Plotly.newPlot('chartModels', [
  {{ x: gNames, y: gNames.map(k => gC[k].wmape * 100), name: 'WMAPE % (600-series Holdout)', type: 'bar', marker: {{ color: '#0f766e' }} }},
  {{ x: gNames, y: gNames.map(k => gC[k].rmse), name: 'RMSE (600-series Holdout)', type: 'bar', marker: {{ color: '#2563eb' }} }},
], {{ barmode: 'group', margin: {{ t: 20, b: 65, l: 48 }}, legend: {{ orientation: 'h', y: 1.15 }} }}, {{ responsive: true }});

// SHAP top 15
const sh = D.pre_holdout.explainability.mean_abs_shap_top20.slice(0, 15).reverse();
Plotly.newPlot('chartShap', [{{ y: sh.map(x => x.feature), x: sh.map(x => x.mean_abs_shap), type: 'bar', orientation: 'h', marker: {{ color: '#0f766e' }} }}], {{ margin: {{ t: 16, l: 155, r: 20, b: 36 }} }}, {{ responsive: true }});

// Store error profile
const stKeys = Object.keys(D.holdout.lgbm_holdout_by_store).sort();
Plotly.newPlot('chartStoreErr', [
  {{ x: stKeys, y: stKeys.map(k => D.holdout.lgbm_holdout_by_store[k].wmape * 100), name: 'WMAPE %', type: 'bar', marker: {{ color: '#2563eb' }} }},
  {{ x: stKeys, y: stKeys.map(k => D.holdout.lgbm_holdout_by_store[k].rmse), name: 'RMSE', type: 'scatter', mode: 'lines+markers', yaxis: 'y2', line: {{ color: '#dc2626', width: 2 }} }},
], {{ margin: {{ t: 16, b: 40, l: 48, r: 48 }}, yaxis: {{ title: 'WMAPE %' }}, yaxis2: {{ title: 'RMSE', overlaying: 'y', side: 'right' }}, legend: {{ orientation: 'h', y: 1.14 }} }}, {{ responsive: true }});

// Regimes & Age table
const regRows = Object.entries(D.pre_holdout.regimes).map(([k, v]) => `<tr><td>Regime: ${{k}}</td><td class="num">${{v.n.toLocaleString()}}</td><td class="num">${{(v.wmape*100).toFixed(2)}}%</td><td class="num">${{v.rmse.toFixed(4)}}</td><td class="num">${{v.bias.toFixed(4)}}</td></tr>`).join('');
const ageRows = Object.entries(D.pre_holdout.age_groups).map(([k, v]) => `<tr><td>Age (origin): ${{k}}</td><td class="num">${{v.n.toLocaleString()}}</td><td class="num">${{v.wmape !== null ? (v.wmape*100).toFixed(2)+'%' : 'N/A'}}</td><td class="num">${{v.rmse.toFixed(4)}}</td><td class="num">${{v.bias.toFixed(4)}}</td></tr>`).join('');
document.getElementById('tblRegimes').innerHTML = '<thead><tr><th>Segment</th><th class="num">Obs</th><th class="num">WMAPE</th><th class="num">RMSE</th><th class="num">Bias</th></tr></thead><tbody>' + regRows + ageRows + '</tbody>';

// Replay drift chart
const rp = D.pre_holdout.replay.folds;
Plotly.newPlot('chartReplay', [
  {{ x: rp.map(f => f.fold), y: rp.map(f => f.wmape * 100), name: 'WMAPE %', type: 'scatter', mode: 'lines+markers', line: {{ color: '#2563eb', width: 2.2 }} }},
  {{ x: rp.map(f => f.fold), y: rp.map(f => (f.p10_p90_coverage || 0) * 100), name: 'P10–P90 Cov %', type: 'scatter', mode: 'lines+markers', yaxis: 'y2', line: {{ color: '#0f766e', width: 2.2 }} }},
], {{ margin: {{ t: 18, b: 36, l: 48, r: 48 }}, yaxis: {{ title: 'WMAPE %' }}, yaxis2: {{ title: 'Coverage %', overlaying: 'y', side: 'right', range: [50, 100] }}, legend: {{ orientation: 'h', y: 1.16 }} }}, {{ responsive: true }});

// Resource chart (per-store H28 training time & peak RSS)
const ps = D.resources.per_store;
Plotly.newPlot('chartResources', [
  {{ x: ps.map(s => s.store_id), y: ps.map(s => s.buckets.H28.full_sec), name: 'H28 Full Train (s)', type: 'bar', marker: {{ color: '#0f766e' }} }},
  {{ x: ps.map(s => s.store_id), y: ps.map(s => s.buckets.H28.full_peak_rss_mb), name: 'Peak RSS (MB)', type: 'scatter', mode: 'lines+markers', yaxis: 'y2', line: {{ color: '#dc2626', width: 2 }} }},
], {{ margin: {{ t: 18, b: 36, l: 48, r: 58 }}, yaxis: {{ title: 'Train Sec' }}, yaxis2: {{ title: 'Peak RSS (MB)', overlaying: 'y', side: 'right' }}, legend: {{ orientation: 'h', y: 1.14 }} }}, {{ responsive: true }});

// Ablations table
const abRows = [
  ...Object.entries(D.ablations.objectives).map(([k, v]) => `<tr><td>Objective: ${{k}}</td><td class="num">${{v.fold3_ca1.rmse.toFixed(4)}}</td><td class="num">${{(v.fold3_ca1.wmape*100).toFixed(2)}}%</td><td class="num">${{v.duration_sec.toFixed(1)}}s</td><td class="num">${{Math.round(v.peak_rss_mb)}} MB</td></tr>`),
  ...Object.entries(D.ablations.xgb).map(([k, v]) => `<tr><td>XGBoost: ${{k}}</td><td class="num">${{v.fold3_ca1.rmse.toFixed(4)}}</td><td class="num">${{(v.fold3_ca1.wmape*100).toFixed(2)}}%</td><td class="num">${{v.duration_sec.toFixed(1)}}s</td><td class="num">${{Math.round(v.peak_rss_mb)}} MB</td></tr>`),
  ...Object.entries(D.ablations.arch).map(([k, v]) => `<tr><td>3-Store Arch: ${{k}}</td><td class="num">${{v.metrics.rmse.toFixed(4)}}</td><td class="num">${{(v.metrics.wmape*100).toFixed(2)}}%</td><td class="num">${{v.duration_sec ? v.duration_sec.toFixed(1)+'s' : 'cal'}}</td><td class="num">${{v.peak_rss_mb ? Math.round(v.peak_rss_mb)+' MB' : '-'}}</td></tr>`),
].join('');
document.getElementById('tblAblations').innerHTML = '<thead><tr><th>Experiment (Fold 3 Isolated)</th><th class="num">RMSE</th><th class="num">WMAPE</th><th class="num">Duration</th><th class="num">Peak RSS</th></tr></thead><tbody>' + abRows + '</tbody>';
</script>
</body>
</html>"""
    out_dir = cfg.root / "artifacts" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m5_checkpoint2_dashboard.html"
    out_path.write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate2-approved", action="store_true", required=True)
    args = parser.parse_args()
    if not args.gate2_approved:
        raise RuntimeError("Codex Review Gate 2 approval required before unlocking final holdout.")
    cfg = load_data_config()
    logger = configure_logging()
    holdout_rep = _score_locked_holdout(cfg, logger)
    _build_checkpoint2_dashboard(cfg, holdout_rep)
    logger.info("Interactive Checkpoint 2 dashboard written to artifacts/eval/m5_checkpoint2_dashboard.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
