"""Phase 5B: Strictly pre-holdout research experiments (hurdle, seasonal TSB, GRU bias, LightGBM calibration, cumulative business eval, quantile calibration)."""

from __future__ import annotations

import argparse
import gc
import json
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize

from optidemand.data.config import load_data_config
from optidemand.evaluation.metrics import (
    M5HierarchicalEvaluator,
    binary_log_loss,
    brier_score,
    compute_demand_regimes_origin,
    compute_point_metrics,
    enforce_non_negative_monotonic_quantiles,
    interval_coverage,
    interval_score,
    interval_width,
    load_store_meta_and_wide,
    pinball_loss,
    quantile_crossing_rate,
)
from optidemand.features.pipeline import CATEGORICAL_FEATURES, FEATURE_COLS
from optidemand.features.splits import ROLLING_FOLDS, TRAIN_END_D
from optidemand.forecasting.baselines import predict_baseline
from optidemand.forecasting.gru_experiments import run_gru_variant
from optidemand.forecasting.hurdle import seasonal_tsb_7, train_and_predict_hurdle_lgbm
from optidemand.utils.logging_config import configure_logging

ALL_STORES = ("CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3")
CAT_IDX = [FEATURE_COLS.index(c) for c in CATEGORICAL_FEATURES]
SUB3_STORES = ("CA_1", "TX_2", "WI_2")


def _load_store_slice(pq_path, d_min: int | None, d_max: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cols = ["d_num", "sales"] + list(FEATURE_COLS)
    lf = pl.scan_parquet(pq_path)
    if d_min is not None:
        lf = lf.filter(pl.col("d_num") >= d_min)
    if d_max is not None:
        lf = lf.filter(pl.col("d_num") <= d_max)
    df = lf.select(cols).collect()
    return (
        df.select(list(FEATURE_COLS)).to_numpy().astype(np.float32, copy=False),
        df["sales"].to_numpy().astype(np.float32, copy=False),
        df["d_num"].to_numpy().astype(np.int16, copy=False),
        df["item_idx"].to_numpy().astype(np.int16, copy=False),
    )


def _save_missing_holdout_baselines(cfg, logger) -> None:
    """Compute MA28, Croston, SBA holdout arrays deterministically from d_1..d_1913 (no manifest/report changes)."""
    pred_dir = cfg.root / "artifacts" / "predictions"
    _, sales_wide, _, active_wide = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir,
        cfg.dataset.dim_items_parquet,
        cfg.dataset.dim_stores_parquet,
        max_d_num=TRAIN_END_D,
    )
    for bname, fname in [
        ("moving_average_28", "phase5b_ma28_holdout.npy"),
        ("croston_classic", "phase5b_croston_holdout.npy"),
        ("croston_sba", "phase5b_sba_holdout.npy"),
    ]:
        out = pred_dir / fname
        if not out.exists():
            arr = predict_baseline(bname, sales_wide, active_wide, horizon=28).astype(np.float32)
            np.save(out, arr)
            logger.info("Saved deterministic holdout baseline %s -> %s", bname, fname)

    # Also save GRU holdout predictions (600 series) using frozen checkpoint + frozen scales (strictly <= 1885!)
    gru_out = pred_dir / "phase5b_gru_holdout_600.npy"
    if not gru_out.exists():
        import torch

        from optidemand.forecasting.dl_gru import GruConfig, RetailGRU

        gru_dir = cfg.root / "artifacts" / "models" / "gru_sample"
        sample_idx = np.load(gru_dir / "sample_indices.npy")
        scales_h = np.load(gru_dir / "train_only_scales.npy")
        payload = torch.load(gru_dir / "gru_checkpoint.pt", map_location="cpu", weights_only=True)
        gcfg = GruConfig(**payload["config"])
        model = RetailGRU(gcfg)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        cal_h = pl.read_parquet(cfg.dataset.dim_calendar_parquet).filter(pl.col("d_num") <= TRAIN_END_D).sort("d_num")
        wday = cal_h["wday"].to_numpy().astype(np.float32) - 1.0
        month = cal_h["month"].to_numpy().astype(np.float32) - 1.0
        cal_covs = np.stack([np.sin(2 * np.pi * wday / 7), np.cos(2 * np.pi * wday / 7), np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)], axis=1).astype(np.float32)
        meta_df, _, _, _ = load_store_meta_and_wide(
            cfg.dataset.sales_parquet_dir, cfg.dataset.dim_items_parquet, cfg.dataset.dim_stores_parquet, max_d_num=1
        )
        snap_map = {
            "CA": cal_h["snap_CA"].to_numpy().astype(np.float32),
            "TX": cal_h["snap_TX"].to_numpy().astype(np.float32),
            "WI": cal_h["snap_WI"].to_numpy().astype(np.float32),
        }
        x_gru = np.empty((len(sample_idx), gcfg.lookback, 6), dtype=np.float32)
        for k, si in enumerate(sample_idx):
            x_gru[k, :, 0] = sales_wide[si, TRAIN_END_D - gcfg.lookback : TRAIN_END_D] / scales_h[k]
            x_gru[k, :, 1:5] = cal_covs[TRAIN_END_D - gcfg.lookback : TRAIN_END_D]
            x_gru[k, :, 5] = snap_map[str(meta_df.iloc[si]["state_id"])][TRAIN_END_D - gcfg.lookback : TRAIN_END_D]
        with torch.no_grad():
            gp = (model(torch.from_numpy(x_gru)).numpy() * scales_h[:, None]).astype(np.float32)
        np.save(gru_out, gp)
        logger.info("Saved frozen GRU 600-series holdout array -> %s", gru_out.name)


def _run_hurdle_and_seasonal_tsb(cfg, logger) -> dict[str, Any]:
    """Evaluate Two-Stage Hurdle LightGBM & Seasonal TSB vs TSB/Croston/SNaive/LGBM on CA_1/TX_2/WI_2 (Fold 3 -> Fold 4)."""
    meta_df, sales_wide, _, active_wide = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir, cfg.dataset.dim_items_parquet, cfg.dataset.dim_stores_parquet,
        max_d_num=TRAIN_END_D, store_ids=list(SUB3_STORES),
    )
    h28_dir = cfg.root / "data" / "processed" / "m5_features" / "H28_train"
    n_items = 3049
    f3 = ROLLING_FOLDS[2]  # 1858..1885 (origin 1857)
    f4 = ROLLING_FOLDS[3]  # 1886..1913 (origin 1885)

    # Store×Cat codes for Seasonal TSB
    sc_codes = (meta_df["store_id"] + "|" + meta_df["cat_id"]).astype("category").cat.codes.to_numpy()
    regimes_f4 = compute_demand_regimes_origin(sales_wide[:, : f4.origin_d], active_wide[:, : f4.origin_d])

    # Load full Fold 4 LightGBM champion slice for exact 3-state comparison
    all_meta_idx = []
    for sid in SUB3_STORES:
        pos = ALL_STORES.index(sid)
        all_meta_idx.extend(range(pos * n_items, (pos + 1) * n_items))
    lgb_f4_sub = np.load(cfg.root / "artifacts" / "predictions" / "lgbm_direct_fold4_point.npy")[all_meta_idx]

    # Baselines on Fold 3 (for nested ensemble fitting!) and Fold 4 (evaluation!)
    y3 = sales_wide[:, f3.val_start_d - 1 : f3.val_end_d].astype(np.float64)
    y4 = sales_wide[:, f4.val_start_d - 1 : f4.val_end_d].astype(np.float64)
    sn3 = predict_baseline("seasonal_naive_7", sales_wide[:, : f3.origin_d], active_wide[:, : f3.origin_d], 28)
    tsb3 = predict_baseline("tsb_intermittent", sales_wide[:, : f3.origin_d], active_wide[:, : f3.origin_d], 28)
    sn4 = predict_baseline("seasonal_naive_7", sales_wide[:, : f4.origin_d], active_wide[:, : f4.origin_d], 28)
    tsb4 = predict_baseline("tsb_intermittent", sales_wide[:, : f4.origin_d], active_wide[:, : f4.origin_d], 28)
    cro4 = predict_baseline("croston_classic", sales_wide[:, : f4.origin_d], active_wide[:, : f4.origin_d], 28)
    sba4 = predict_baseline("croston_sba", sales_wide[:, : f4.origin_d], active_wide[:, : f4.origin_d], 28)
    stsb3 = seasonal_tsb_7(sales_wide[:, : f3.origin_d], active_wide[:, : f3.origin_d], sc_codes, horizon=28)
    stsb4 = seasonal_tsb_7(sales_wide[:, : f4.origin_d], active_wide[:, : f4.origin_d], sc_codes, horizon=28)

    # Train Hurdle LightGBM (H28) strictly per store on recent 900 days (matches quantile budget!)
    hurdle_f3 = np.zeros_like(y3, dtype=np.float32)
    hurdle_f4 = np.zeros_like(y4, dtype=np.float32)
    prob_f4 = np.zeros_like(y4, dtype=np.float32)
    cond_f4 = np.zeros_like(y4, dtype=np.float32)
    lgb_h28_f3 = np.zeros_like(y3, dtype=np.float32)
    lgb_h28_f4 = np.zeros_like(y4, dtype=np.float32)
    ab = json.loads((cfg.benchmarks_dir / "phase4b_ablations_and_arch.json").read_text(encoding="utf-8"))
    f_params = {**ab["frozen_params"], "num_threads": 6}
    f_rounds = int(ab["frozen_num_boost_round"])

    for s_pos, sid in enumerate(SUB3_STORES):
        lo = s_pos * n_items
        pq = h28_dir / f"store_id={sid}" / "features.parquet"

        # Fold 3 (train 958..1857, eval 1858..1885)
        Xt3, yt3, _, _ = _load_store_slice(pq, 958, f3.origin_d)
        Xv3, _, dv3, iv3 = _load_store_slice(pq, f3.val_start_d, f3.val_end_d)
        h3_out = train_and_predict_hurdle_lgbm(Xt3, yt3, Xv3, list(FEATURE_COLS), CAT_IDX, 140, 140)
        hurdle_f3[lo + iv3.astype(np.int32), (dv3 - f3.val_start_d).astype(np.int32)] = h3_out["expected"]
        dtr3 = lgb.Dataset(Xt3, label=yt3, feature_name=list(FEATURE_COLS), categorical_feature=CAT_IDX, free_raw_data=True)
        del Xt3, yt3
        gc.collect()
        b3 = lgb.train(f_params, dtr3, num_boost_round=f_rounds)
        lgb_h28_f3[lo + iv3.astype(np.int32), (dv3 - f3.val_start_d).astype(np.int32)] = np.maximum(b3.predict(Xv3), 0.0)
        del dtr3, b3, Xv3
        gc.collect()

        # Fold 4 (train 986..1885, eval 1886..1913)
        Xt4, yt4, _, _ = _load_store_slice(pq, 986, f4.origin_d)
        Xv4, _, dv4, iv4 = _load_store_slice(pq, f4.val_start_d, f4.val_end_d)
        h4_out = train_and_predict_hurdle_lgbm(Xt4, yt4, Xv4, list(FEATURE_COLS), CAT_IDX, 140, 140)
        idx_i = lo + iv4.astype(np.int32)
        idx_d = (dv4 - f4.val_start_d).astype(np.int32)
        hurdle_f4[idx_i, idx_d] = h4_out["expected"]
        prob_f4[idx_i, idx_d] = h4_out["prob_pos"]
        cond_f4[idx_i, idx_d] = h4_out["cond_qty"]
        dtr4 = lgb.Dataset(Xt4, label=yt4, feature_name=list(FEATURE_COLS), categorical_feature=CAT_IDX, free_raw_data=True)
        del Xt4, yt4
        gc.collect()
        b4 = lgb.train(f_params, dtr4, num_boost_round=f_rounds)
        lgb_h28_f4[idx_i, idx_d] = np.maximum(b4.predict(Xv4), 0.0)
        del dtr4, b4, Xv4
        gc.collect()
        logger.info("Hurdle + H28 Fold3/4 complete for %s", sid)

    # Hurdle Stage 1 & Stage 2 calibration metrics on Fold 4
    y4_flat = y4.ravel()
    y4_bin = (y4_flat > 0.0).astype(np.float64)
    p_flat = prob_f4.ravel().astype(np.float64)
    c_flat = cond_f4.ravel().astype(np.float64)
    pos_m = y4_flat > 0.0

    bins = np.linspace(0.0, 1.0, 11)
    cal_curve = []
    for bi in range(10):
        bm = (p_flat >= bins[bi]) & (p_flat < (bins[bi + 1] if bi < 9 else 1.01))
        if np.any(bm):
            cal_curve.append({
                "bin": f"{bins[bi]:.1f}-{bins[bi + 1]:.1f}",
                "n": int(np.sum(bm)),
                "mean_pred_prob": round(float(np.mean(p_flat[bm])), 4),
                "empirical_pos_rate": round(float(np.mean(y4_bin[bm])), 4),
            })

    # Regime breakdown comparison
    models_f4 = {
        "lgbm_direct_3bucket": lgb_f4_sub,
        "lgbm_h28_recent900": lgb_h28_f4,
        "hurdle_lgbm_h28": hurdle_f4,
        "seasonal_tsb_7": stsb4,
        "tsb_intermittent": tsb4,
        "croston_classic": cro4,
        "croston_sba": sba4,
        "seasonal_naive_7": sn4,
    }
    comp_all = {k: compute_point_metrics(y4_flat, v.ravel()) for k, v in models_f4.items()}
    comp_by_regime: dict[str, dict[str, Any]] = {}
    for reg_name in sorted(set(str(x) for x in regimes_f4)):
        rm = regimes_f4 == reg_name
        comp_by_regime[reg_name] = {
            k: compute_point_metrics(y4[rm].ravel(), v[rm].ravel()) for k, v in models_f4.items()
        }

    # Save Fold 3 & Fold 4 arrays for nested calibration + ensemble step
    pdir = cfg.root / "artifacts" / "predictions"
    np.save(pdir / "phase5b_sub3_f3_lgb_h28.npy", lgb_h28_f3)
    np.save(pdir / "phase5b_sub3_f3_hurdle.npy", hurdle_f3)
    np.save(pdir / "phase5b_sub3_f3_snaive.npy", sn3)
    np.save(pdir / "phase5b_sub3_f3_tsb.npy", tsb3)
    np.save(pdir / "phase5b_sub3_f3_stsb.npy", stsb3)
    np.save(pdir / "phase5b_sub3_f4_lgb_h28.npy", lgb_h28_f4)
    np.save(pdir / "phase5b_sub3_f4_hurdle.npy", hurdle_f4)
    np.save(pdir / "phase5b_sub3_f4_snaive.npy", sn4)
    np.save(pdir / "phase5b_sub3_f4_tsb.npy", tsb4)
    np.save(pdir / "phase5b_sub3_f4_stsb.npy", stsb4)

    return {
        "scope": "3 representative stores (CA_1, TX_2, WI_2 — 9,147 series), Fold 4 (d_1886..d_1913), zero holdout access",
        "hurdle_stage1_brier_score": round(brier_score(y4_bin, p_flat), 5),
        "hurdle_stage1_log_loss": round(binary_log_loss(y4_bin, p_flat), 5),
        "hurdle_stage1_calibration_bins": cal_curve,
        "hurdle_stage2_positive_mae": round(float(np.mean(np.abs(y4_flat[pos_m] - c_flat[pos_m]))), 5),
        "hurdle_stage2_positive_bias": round(float(np.mean(c_flat[pos_m] - y4_flat[pos_m])), 5),
        "model_comparison_fold4": comp_all,
        "by_regime_fold4": comp_by_regime,
    }


def _run_gru_ablation(cfg, logger) -> dict[str, Any]:
    """Run 5-variant GRU loss & covariate ablation strictly on Fold 4 (same 600 stratified series!)."""
    gru_dir = cfg.root / "artifacts" / "models" / "gru_sample"
    sample_idx = np.load(gru_dir / "sample_indices.npy")
    meta_df, sales_wide, _, active_wide = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir, cfg.dataset.dim_items_parquet, cfg.dataset.dim_stores_parquet, max_d_num=TRAIN_END_D
    )
    sales_sub = sales_wide[sample_idx].copy()
    active_sub = active_wide[sample_idx].copy()
    del sales_wide, active_wide

    cal = pl.read_parquet(cfg.dataset.dim_calendar_parquet).filter(pl.col("d_num") <= TRAIN_END_D).sort("d_num")
    wday = cal["wday"].to_numpy().astype(np.float32) - 1.0
    month = cal["month"].to_numpy().astype(np.float32) - 1.0
    cal_covs = np.stack([np.sin(2 * np.pi * wday / 7), np.cos(2 * np.pi * wday / 7), np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)], axis=1).astype(np.float32)
    snap_map = {
        "CA": cal["snap_CA"].to_numpy().astype(np.float32),
        "TX": cal["snap_TX"].to_numpy().astype(np.float32),
        "WI": cal["snap_WI"].to_numpy().astype(np.float32),
    }
    snap_covs = np.stack([snap_map[str(meta_df.iloc[i]["state_id"])] for i in sample_idx], axis=0).astype(np.float32)

    variants = [
        ("gru_l1_baseline", "l1", False, False),
        ("gru_mse", "mse", False, False),
        ("gru_huber_beta1", "huber", False, False),
        ("gru_poisson_nll", "poisson_nll", False, False),
        ("gru_poisson_active_futcal", "poisson_nll", True, True),
    ]
    results = []
    for name, loss_t, fut_c, act_w in variants:
        r = run_gru_variant(
            name, loss_t, sales_sub, active_sub, cal_covs, snap_covs,
            origin_d=1885, lookback=56, horizon=28, stride=21, max_epochs=10, patience=3,
            use_future_covs=fut_c, require_active_window=act_w, seed=42,
        )
        results.append(r["summary"])

    # Compare vs matched LightGBM direct Fold 4 on exact same 600 series
    lgb_600 = np.load(cfg.root / "artifacts" / "predictions" / "lgbm_direct_fold4_point.npy")[sample_idx]
    y_600 = sales_sub[:, 1885:1913].astype(np.float64)
    return {
        "scope": "Identical 600 stratified series x 28d Fold 4 (d_1886..d_1913, 16,800 obs); strictly pre-holdout",
        "lgbm_direct_3bucket_matched_600": compute_point_metrics(y_600.ravel(), lgb_600.ravel()),
        "variants": results,
    }


def _run_bias_calibration_and_ensemble(cfg, logger) -> dict[str, Any]:
    """Analyze LightGBM Fold 4 bias & evaluate nested Fold 3->4 calibration + non-negative constrained ensemble."""
    meta_all, sales_all, price_all, active_all = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir, cfg.dataset.dim_items_parquet, cfg.dataset.dim_stores_parquet, max_d_num=TRAIN_END_D
    )
    f4 = ROLLING_FOLDS[-1]
    y4_all = sales_all[:, f4.val_start_d - 1 : f4.val_end_d].astype(np.float64)
    lgb4_all = np.load(cfg.root / "artifacts" / "predictions" / "lgbm_direct_fold4_point.npy").astype(np.float64)
    regimes_all = compute_demand_regimes_origin(sales_all[:, : f4.origin_d], active_all[:, : f4.origin_d])

    # 1. Comprehensive Fold 4 bias diagnostics (all 30,490 series!)
    cal_f4 = pl.read_parquet(cfg.dataset.dim_calendar_parquet).filter((pl.col("d_num") >= f4.val_start_d) & (pl.col("d_num") <= f4.val_end_d)).sort("d_num")
    weekdays = cal_f4["weekday"].to_list()
    s_totals = np.sum(sales_all[:, : f4.origin_d], axis=1)
    dec_edges = np.quantile(s_totals, np.linspace(0.0, 1.0, 11))
    dec_edges[-1] += 1e-6
    deciles = np.clip(np.digitize(s_totals, dec_edges[1:-1]) + 1, 1, 10)

    bias_diag = {
        "by_horizon_bucket": {
            "h1_7": compute_point_metrics(y4_all[:, :7].ravel(), lgb4_all[:, :7].ravel()),
            "h8_14": compute_point_metrics(y4_all[:, 7:14].ravel(), lgb4_all[:, 7:14].ravel()),
            "h15_28": compute_point_metrics(y4_all[:, 14:28].ravel(), lgb4_all[:, 14:28].ravel()),
        },
        "by_day_of_week": {
            wd: compute_point_metrics(
                y4_all[:, [i for i, w in enumerate(weekdays) if w == wd]].ravel(),
                lgb4_all[:, [i for i, w in enumerate(weekdays) if w == wd]].ravel(),
            )
            for wd in ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
        },
        "by_store": {
            sid: compute_point_metrics(y4_all[(meta_all["store_id"] == sid).to_numpy()].ravel(), lgb4_all[(meta_all["store_id"] == sid).to_numpy()].ravel())
            for sid in ALL_STORES
        },
        "by_state": {
            st: compute_point_metrics(y4_all[(meta_all["state_id"] == st).to_numpy()].ravel(), lgb4_all[(meta_all["state_id"] == st).to_numpy()].ravel())
            for st in ("CA", "TX", "WI")
        },
        "by_category": {
            c: compute_point_metrics(y4_all[(meta_all["cat_id"] == c).to_numpy()].ravel(), lgb4_all[(meta_all["cat_id"] == c).to_numpy()].ravel())
            for c in ("FOODS", "HOBBIES", "HOUSEHOLD")
        },
        "by_department": {
            d: compute_point_metrics(y4_all[(meta_all["dept_id"] == d).to_numpy()].ravel(), lgb4_all[(meta_all["dept_id"] == d).to_numpy()].ravel())
            for d in sorted(meta_all["dept_id"].unique())
        },
        "by_regime": {
            r: compute_point_metrics(y4_all[regimes_all == r].ravel(), lgb4_all[regimes_all == r].ravel())
            for r in sorted(set(str(x) for x in regimes_all))
        },
        "by_volume_decile": {
            f"D{d:02d}": compute_point_metrics(y4_all[deciles == d].ravel(), lgb4_all[deciles == d].ravel())
            for d in range(1, 11)
        },
    }

    # 2. Nested calibration & non-negative constrained ensemble (FIT STRICTLY ON FOLD 3 -> EVAL ON FOLD 4!)
    pdir = cfg.root / "artifacts" / "predictions"
    lgb3 = np.load(pdir / "phase5b_sub3_f3_lgb_h28.npy").astype(np.float64)
    hur3 = np.load(pdir / "phase5b_sub3_f3_hurdle.npy").astype(np.float64)
    sn3 = np.load(pdir / "phase5b_sub3_f3_snaive.npy").astype(np.float64)
    tsb3 = np.load(pdir / "phase5b_sub3_f3_tsb.npy").astype(np.float64)
    lgb4 = np.load(pdir / "phase5b_sub3_f4_lgb_h28.npy").astype(np.float64)
    hur4 = np.load(pdir / "phase5b_sub3_f4_hurdle.npy").astype(np.float64)
    sn4 = np.load(pdir / "phase5b_sub3_f4_snaive.npy").astype(np.float64)
    tsb4 = np.load(pdir / "phase5b_sub3_f4_tsb.npy").astype(np.float64)

    n_items = 3049
    sub_idx = []
    for sid in SUB3_STORES:
        pos = ALL_STORES.index(sid)
        sub_idx.extend(range(pos * n_items, (pos + 1) * n_items))
    meta_sub = meta_all.iloc[sub_idx].reset_index(drop=True)
    y3 = sales_all[sub_idx, 1857:1885].astype(np.float64)
    y4 = sales_all[sub_idx, 1885:1913].astype(np.float64)
    hist_s4 = sales_all[sub_idx, :1885].astype(np.float64)
    hist_p4 = price_all[sub_idx, 1857:1885]
    rev4 = np.sum(np.where(np.isfinite(hist_p4), sales_all[sub_idx, 1857:1885] * hist_p4, 0.0), axis=1).astype(np.float64)
    ev_sub = M5HierarchicalEvaluator(meta_sub, hist_s4, rev4)

    def _score_sub(pred: np.ndarray) -> dict[str, Any]:
        pt = compute_point_metrics(y4.ravel(), pred.ravel())
        hr = ev_sub.score(y4, pred)
        return {"wrmsse_3stores": hr["wrmsse"], **pt}

    # Global multiplicative calibration (clipped conservatively [0.95, 1.12])
    g_mult = float(np.clip(np.sum(y3) / max(np.sum(lgb3), 1e-6), 0.95, 1.12))
    p_global_cal = np.maximum(lgb4 * g_mult, 0.0)

    # Horizon-bucket multiplicative calibration (fit on Fold 3!)
    h_mults = {}
    p_horizon_cal = lgb4.copy()
    for name, sl in [("h1_7", slice(0, 7)), ("h8_14", slice(7, 14)), ("h15_28", slice(14, 28))]:
        m = float(np.clip(np.sum(y3[:, sl]) / max(np.sum(lgb3[:, sl]), 1e-6), 0.95, 1.12))
        h_mults[name] = round(m, 4)
        p_horizon_cal[:, sl] = np.maximum(lgb4[:, sl] * m, 0.0)

    # Shrinkage-based store correction (shrinkage k=50000 obs toward 1.0)
    st_mults = {}
    p_shrink_cal = lgb4.copy()
    for sid in SUB3_STORES:
        sm = (meta_sub["store_id"] == sid).to_numpy()
        n_obs = float(np.sum(sm) * 28)
        raw_m = float(np.sum(y3[sm]) / max(np.sum(lgb3[sm]), 1e-6))
        lam = n_obs / (n_obs + 50_000.0)
        shrunk = float(np.clip(lam * raw_m + (1.0 - lam) * 1.0, 0.95, 1.12))
        st_mults[sid] = round(shrunk, 4)
        p_shrink_cal[sm] = np.maximum(lgb4[sm] * shrunk, 0.0)

    # Non-negative constrained ensemble (SLSQP minimizing MSE on Fold 3, sum(w)=1, w>=0!)
    stack3 = np.stack([lgb3.ravel(), hur3.ravel(), sn3.ravel(), tsb3.ravel()], axis=1)
    y3_f = y3.ravel()

    def _ens_obj(w: np.ndarray) -> float:
        err = stack3 @ w - y3_f
        return float(np.mean(err * err))

    opt_res = minimize(
        _ens_obj,
        x0=np.array([0.7, 0.1, 0.1, 0.1]),
        bounds=[(0.0, 1.0)] * 4,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        method="SLSQP",
    )
    if not opt_res.success or not np.all(np.isfinite(opt_res.x)):
        raise RuntimeError(f"SLSQP ensemble optimization failed to converge: {opt_res.message}")
    w_opt = np.clip(opt_res.x, 0.0, 1.0)
    w_opt /= np.sum(w_opt)
    ens4 = w_opt[0] * lgb4 + w_opt[1] * hur4 + w_opt[2] * sn4 + w_opt[3] * tsb4

    cal_results = {
        "fit_scope": "Fold 3 (d_1858..d_1885), CA_1/TX_2/WI_2 — ZERO Fold 4 or Holdout access",
        "eval_scope": "Fold 4 (d_1886..d_1913), CA_1/TX_2/WI_2 (256,116 obs)",
        "uncalibrated_lgbm_h28": _score_sub(lgb4),
        "global_mult_calibrated": {"factor": round(g_mult, 4), **_score_sub(p_global_cal)},
        "horizon_mult_calibrated": {"factors": h_mults, **_score_sub(p_horizon_cal)},
        "shrinkage_store_calibrated": {"factors": st_mults, **_score_sub(p_shrink_cal)},
        "slsqp_ensemble_nonneg": {
            "weights": {
                "lgbm_h28": round(float(w_opt[0]), 4),
                "hurdle_lgbm": round(float(w_opt[1]), 4),
                "seasonal_naive_7": round(float(w_opt[2]), 4),
                "tsb": round(float(w_opt[3]), 4),
            },
            **_score_sub(ens4),
        },
        "hurdle_only": _score_sub(hur4),
    }
    return {"fold4_full_bias_diagnostics": bias_diag, "nested_calibration_and_ensemble_f3_to_f4": cal_results}


def _run_business_cumulative_and_deciles(cfg, logger) -> dict[str, Any]:
    """Genuine error-of-aggregated-forecasts across 6 levels x 4 cumulative windows (ALL 30,490 series, Fold 4)."""
    meta_df, sales_all, _, active_all = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir, cfg.dataset.dim_items_parquet, cfg.dataset.dim_stores_parquet, max_d_num=TRAIN_END_D
    )
    f4 = ROLLING_FOLDS[-1]
    y_true = sales_all[:, f4.val_start_d - 1 : f4.val_end_d].astype(np.float64)
    models = {
        "lgbm_direct_3bucket": np.load(cfg.root / "artifacts" / "predictions" / "lgbm_direct_fold4_point.npy").astype(np.float64),
        "seasonal_naive_7": predict_baseline("seasonal_naive_7", sales_all[:, : f4.origin_d], active_all[:, : f4.origin_d], 28).astype(np.float64),
        "tsb_intermittent": predict_baseline("tsb_intermittent", sales_all[:, : f4.origin_d], active_all[:, : f4.origin_d], 28).astype(np.float64),
        "moving_average_28": predict_baseline("moving_average_28", sales_all[:, : f4.origin_d], active_all[:, : f4.origin_d], 28).astype(np.float64),
        "croston_classic": predict_baseline("croston_classic", sales_all[:, : f4.origin_d], active_all[:, : f4.origin_d], 28).astype(np.float64),
    }

    levels = [
        ("Store_Item", None),
        ("Department", "dept_id"),
        ("Category", "cat_id"),
        ("Store", "store_id"),
        ("State", "state_id"),
        ("Total_Business", "TOTAL"),
    ]
    windows = [("daily_28d", None), ("cum_7d", 7), ("cum_14d", 14), ("cum_28d", 28)]
    matrix: dict[str, dict[str, dict[str, Any]]] = {}

    for lvl_name, col in levels:
        matrix[lvl_name] = {}
        if col is None:
            g_ids = None
            n_g = len(meta_df)
        elif col == "TOTAL":
            g_ids = np.zeros(len(meta_df), dtype=np.int32)
            n_g = 1
        else:
            g_ids = meta_df[col].astype("category").cat.codes.to_numpy().astype(np.int32)
            n_g = int(np.max(g_ids)) + 1

        for win_name, w_days in windows:
            if w_days is None:
                yt_w = y_true
            else:
                yt_w = np.sum(y_true[:, :w_days], axis=1, keepdims=True)
            if g_ids is not None:
                yt_agg = np.zeros((n_g, yt_w.shape[1]), dtype=np.float64)
                np.add.at(yt_agg, g_ids, yt_w)
            else:
                yt_agg = yt_w

            matrix[lvl_name][win_name] = {}
            for mname, mp in models.items():
                mp_w = mp if w_days is None else np.sum(mp[:, :w_days], axis=1, keepdims=True)
                if g_ids is not None:
                    mp_agg = np.zeros((n_g, mp_w.shape[1]), dtype=np.float64)
                    np.add.at(mp_agg, g_ids, mp_w)
                else:
                    mp_agg = mp_w
                matrix[lvl_name][win_name][mname] = compute_point_metrics(yt_agg.ravel(), mp_agg.ravel())

    # Decile evaluation (based strictly on pre-Fold-4 sales volume!)
    s_totals = np.sum(sales_all[:, : f4.origin_d], axis=1)
    edges = np.quantile(s_totals, np.linspace(0.0, 1.0, 11))
    edges[-1] += 1e-6
    decs = np.clip(np.digitize(s_totals, edges[1:-1]) + 1, 1, 10)
    decile_eval: dict[str, dict[str, Any]] = {}
    for d in range(1, 11):
        dm = decs == d
        decile_eval[f"D{d:02d}"] = {
            mname: compute_point_metrics(y_true[dm].ravel(), mp[dm].ravel())
            for mname, mp in models.items()
        }

    return {
        "scope": "ALL 30,490 series, Fold 4 (d_1886..d_1913); genuine aggregation BEFORE computing error metrics",
        "levels_x_windows": matrix,
        "sales_volume_deciles": decile_eval,
    }


def _run_probabilistic_calibration(cfg, logger) -> dict[str, Any]:
    """Analyze P10/P50/P90/P95 tails, Winkler interval score, zero-demand effects & nested CQR (Fold 3 -> Fold 4)."""
    meta_all, sales_all, _, active_all = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir, cfg.dataset.dim_items_parquet, cfg.dataset.dim_stores_parquet, max_d_num=TRAIN_END_D
    )
    f4 = ROLLING_FOLDS[-1]
    y4 = sales_all[:, f4.val_start_d - 1 : f4.val_end_d].astype(np.float64)
    q_raw = np.load(cfg.root / "artifacts" / "predictions" / "lgbm_h28_fold4_quantiles_raw.npy").astype(np.float64)
    q_fix = enforce_non_negative_monotonic_quantiles(q_raw.reshape(-1, 4)).reshape(q_raw.shape)
    regimes = compute_demand_regimes_origin(sales_all[:, : f4.origin_d], active_all[:, : f4.origin_d])

    y_f = y4.ravel()
    qr_f = q_raw.reshape(-1, 4)
    qf_f = q_fix.reshape(-1, 4)

    def _stats(y_arr: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict[str, Any]:
        return {
            "n": int(len(y_arr)),
            "coverage": round(interval_coverage(y_arr, lo, hi), 5),
            "below_lower_rate": round(float(np.mean(y_arr < lo)), 5),
            "above_upper_rate": round(float(np.mean(y_arr > hi)), 5),
            "mean_width": round(interval_width(lo, hi), 5),
            "winkler_score_a20": round(interval_score(y_arr, lo, hi, alpha=0.20), 5),
        }

    # Before vs after repair
    before_repair = _stats(y_f, qr_f[:, 0], qr_f[:, 2])
    after_repair = _stats(y_f, qf_f[:, 0], qf_f[:, 2])

    # Zero vs non-zero actual demand days
    z_m = y_f == 0.0
    zero_vs_nz = {
        "actual_zero_days": _stats(y_f[z_m], qf_f[z_m, 0], qf_f[z_m, 2]),
        "actual_positive_days": _stats(y_f[~z_m], qf_f[~z_m, 0], qf_f[~z_m, 2]),
    }

    # By horizon bucket, store, regime
    by_horizon = {
        "h1_7": _stats(y4[:, :7].ravel(), q_fix[:, :7, 0].ravel(), q_fix[:, :7, 2].ravel()),
        "h8_14": _stats(y4[:, 7:14].ravel(), q_fix[:, 7:14, 0].ravel(), q_fix[:, 7:14, 2].ravel()),
        "h15_28": _stats(y4[:, 14:28].ravel(), q_fix[:, 14:28, 0].ravel(), q_fix[:, 14:28, 2].ravel()),
    }
    by_store = {
        sid: _stats(
            y4[(meta_all["store_id"] == sid).to_numpy()].ravel(),
            q_fix[(meta_all["store_id"] == sid).to_numpy(), :, 0].ravel(),
            q_fix[(meta_all["store_id"] == sid).to_numpy(), :, 2].ravel(),
        )
        for sid in ALL_STORES
    }
    by_regime = {
        r: _stats(
            y4[regimes == r].ravel(),
            q_fix[regimes == r, :, 0].ravel(),
            q_fix[regimes == r, :, 2].ravel(),
        )
        for r in sorted(set(str(x) for x in regimes))
    }

    # Nested Conformalized Quantile Regression (CQR) on CA_1/TX_2/WI_2 (fit strictly on Fold 3 -> eval Fold 4!)
    h28_dir = cfg.root / "data" / "processed" / "m5_features" / "H28_train"
    f3 = ROLLING_FOLDS[2]
    n_items = 3049
    cqr_scores_f3 = []
    q4_lo_all, q4_hi_all, y4_all = [], [], []
    for sid in SUB3_STORES:
        pq = h28_dir / f"store_id={sid}" / "features.parquet"
        Xt3, yt3, _, _ = _load_store_slice(pq, 958, f3.origin_d)
        Xv3, yv3, _, _ = _load_store_slice(pq, f3.val_start_d, f3.val_end_d)
        dq = lgb.Dataset(Xt3, label=yt3, feature_name=list(FEATURE_COLS), categorical_feature=CAT_IDX, free_raw_data=True)
        del Xt3, yt3
        gc.collect()
        qp = {"objective": "quantile", "learning_rate": 0.06, "num_leaves": 47, "min_data_in_leaf": 150, "max_bin": 63, "force_col_wise": True, "num_threads": 6, "seed": 42, "verbose": -1}
        b10 = lgb.train({**qp, "alpha": 0.10}, dq, num_boost_round=140)
        b90 = lgb.train({**qp, "alpha": 0.90}, dq, num_boost_round=140)
        lo3 = np.maximum(b10.predict(Xv3), 0.0)
        hi3 = np.maximum(np.maximum(b90.predict(Xv3), 0.0), lo3)
        cqr_scores_f3.append(np.maximum(lo3 - yv3, yv3 - hi3))
        del b10, b90, dq, Xv3
        gc.collect()

        pos = ALL_STORES.index(sid)
        q4_lo_all.append(q_fix[pos * n_items : (pos + 1) * n_items, :, 0].ravel())
        q4_hi_all.append(q_fix[pos * n_items : (pos + 1) * n_items, :, 2].ravel())
        y4_all.append(y4[pos * n_items : (pos + 1) * n_items].ravel())

    import math

    scores_f3 = np.concatenate(cqr_scores_f3)
    # Finite-sample conformal order statistic ceil((n+1)*(1-alpha))/n (note: time series is non-exchangeable,
    # so this is empirical CQR adjustment rather than a distribution-free finite-sample guarantee).
    q_level = min(1.0, math.ceil((len(scores_f3) + 1) * 0.80) / len(scores_f3))
    q_hat_80 = float(np.quantile(scores_f3, q_level, method="higher"))
    lo4 = np.concatenate(q4_lo_all)
    hi4 = np.concatenate(q4_hi_all)
    y4c = np.concatenate(y4_all)
    lo4_cqr = np.maximum(lo4 - q_hat_80, 0.0)
    hi4_cqr = np.maximum(hi4 + q_hat_80, lo4_cqr)

    # Also evaluate non-negative-only (no negative offset)
    cqr_report = {
        "fit_scope": "Fold 3 (d_1858..d_1885), CA_1/TX_2/WI_2",
        "eval_scope": "Fold 4 (d_1886..d_1913), CA_1/TX_2/WI_2",
        "q_hat_80_offset": round(q_hat_80, 5),
        "before_cqr_fold4": _stats(y4c, lo4, hi4),
        "after_cqr_fold4": _stats(y4c, lo4_cqr, hi4_cqr),
        "pinball_p90_before": round(pinball_loss(y4c, hi4, 0.90), 5),
        "pinball_p90_after": round(pinball_loss(y4c, hi4_cqr, 0.90), 5),
    }

    return {
        "scope": "Pre-holdout Fold 4 (d_1886..d_1913), all 30,490 series (853,720 obs)",
        "raw_crossing_rate_post_clip": round(quantile_crossing_rate(qr_f), 6),
        "crossing_rate_after_repair": round(quantile_crossing_rate(qf_f), 6),
        "before_repair_p10_p90": before_repair,
        "after_repair_p10_p90": after_repair,
        "zero_vs_nonzero_actual": zero_vs_nz,
        "by_horizon": by_horizon,
        "by_store": by_store,
        "by_regime": by_regime,
        "nested_cqr_fold3_to_fold4_3stores": cqr_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["baselines", "hurdle", "gru", "bias", "business", "quantiles", "all"],
        default="all",
    )
    args = parser.parse_args()
    cfg = load_data_config()
    logger = configure_logging()

    if args.stage in ("baselines", "all"):
        _save_missing_holdout_baselines(cfg, logger)

    if args.stage in ("hurdle", "all"):
        h_rep = _run_hurdle_and_seasonal_tsb(cfg, logger)
        (cfg.benchmarks_dir / "phase5b_hurdle_and_stsb.json").write_text(json.dumps(h_rep, indent=2), encoding="utf-8")
        logger.info("Saved phase5b_hurdle_and_stsb.json")

    if args.stage in ("gru", "all"):
        g_rep = _run_gru_ablation(cfg, logger)
        (cfg.benchmarks_dir / "phase5b_gru_ablation.json").write_text(json.dumps(g_rep, indent=2), encoding="utf-8")
        logger.info("Saved phase5b_gru_ablation.json")

    if args.stage in ("bias", "all"):
        b_rep = _run_bias_calibration_and_ensemble(cfg, logger)
        (cfg.benchmarks_dir / "phase5b_bias_calibration_ensemble.json").write_text(json.dumps(b_rep, indent=2), encoding="utf-8")
        logger.info("Saved phase5b_bias_calibration_ensemble.json")

    if args.stage in ("business", "all"):
        bus_rep = _run_business_cumulative_and_deciles(cfg, logger)
        (cfg.benchmarks_dir / "phase5b_business_cumulative_eval.json").write_text(json.dumps(bus_rep, indent=2), encoding="utf-8")
        logger.info("Saved phase5b_business_cumulative_eval.json")

    if args.stage in ("quantiles", "all"):
        q_rep = _run_probabilistic_calibration(cfg, logger)
        (cfg.benchmarks_dir / "phase5b_probabilistic_calibration.json").write_text(json.dumps(q_rep, indent=2), encoding="utf-8")
        logger.info("Saved phase5b_probabilistic_calibration.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
