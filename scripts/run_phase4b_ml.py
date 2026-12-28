"""Phase 4B: Memory-aware ML ablation, architecture comparison, XGBoost, and full-scale 10-store training.

Strict tuning isolation:
  - Objective ablation, hyperparameter tuning, architecture comparison (Store-Specific vs
    Category-Specific vs Global vs Global+Calibrated), and XGBoost benchmark ALL run on
    rolling Fold 3 (val: d_1858..d_1885; early-stopping: d_1830..d_1857; train: d_1..d_1829).
  - Final holdout (d_1914..d_1941) is NEVER accessed here!
  - Full-scale 10-store rolling-origin evaluation covers Folds 1..4 with frozen hyperparameters.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb

from optidemand.data.config import load_data_config
from optidemand.evaluation.metrics import (
    M5HierarchicalEvaluator,
    compute_point_metrics,
    load_store_meta_and_wide,
)
from optidemand.evaluation.registry import ExperimentRecord, ExperimentRegistry, current_git_commit
from optidemand.features.pipeline import (
    CAT_VOCAB,
    CATEGORICAL_FEATURES,
    FEATURE_COLS,
    build_features_to_parquet,
)
from optidemand.features.splits import HORIZON_BUCKETS, ROLLING_FOLDS, TRAIN_END_D
from optidemand.utils.logging_config import configure_logging
from optidemand.utils.resources import ResourceMonitor

CAT_IDX = [FEATURE_COLS.index(c) for c in CATEGORICAL_FEATURES]
ALL_STORES = ("CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3")


def _load_xy(
    pq_paths: list[Path],
    d_min: int | None = None,
    d_max: int | None = None,
    cat_filter: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load compact float32 (X, y, d_num, item_idx) sequentially with minimal peak RAM."""
    xs, ys, ds, itms = [], [], [], []
    cols = ["d_num", "sales"] + list(FEATURE_COLS)
    for p in pq_paths:
        lf = pl.scan_parquet(p)
        if d_min is not None:
            lf = lf.filter(pl.col("d_num") >= d_min)
        if d_max is not None:
            lf = lf.filter(pl.col("d_num") <= d_max)
        if cat_filter is not None:
            lf = lf.filter(pl.col("cat_idx") == cat_filter)
        df = lf.select(cols).collect()
        if df.height == 0:
            continue
        xs.append(df.select(list(FEATURE_COLS)).to_numpy().astype(np.float32, copy=False))
        ys.append(df["sales"].to_numpy().astype(np.float32, copy=False))
        ds.append(df["d_num"].to_numpy().astype(np.int16, copy=False))
        itms.append(df["item_idx"].to_numpy().astype(np.int16, copy=False))
        del df
    if not xs:
        return (
            np.empty((0, len(FEATURE_COLS)), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int16),
            np.empty(0, dtype=np.int16),
        )
    if len(xs) == 1:
        return xs[0], ys[0], ds[0], itms[0]
    total_n = sum(arr.shape[0] for arr in xs)
    X = np.empty((total_n, len(FEATURE_COLS)), dtype=np.float32)
    y = np.empty(total_n, dtype=np.float32)
    d = np.empty(total_n, dtype=np.int16)
    itm = np.empty(total_n, dtype=np.int16)
    pos = 0
    while xs:
        xa = xs.pop(0)
        ya = ys.pop(0)
        da = ds.pop(0)
        ia = itms.pop(0)
        k = xa.shape[0]
        X[pos : pos + k] = xa
        y[pos : pos + k] = ya
        d[pos : pos + k] = da
        itm[pos : pos + k] = ia
        pos += k
        del xa, ya, da, ia
    gc.collect()
    return X, y, d, itm


def _build_all_feature_shards(cfg, logger, buckets: tuple[str, ...] = ("H7", "H14", "H28")) -> dict[str, Any]:
    """Ensure all 10 store feature shards exist (resumable, skip existing valid shards)."""
    hier_dir = cfg.root / "data" / "interim" / "hier_daily_train"
    reports: dict[str, Any] = {}
    for b in HORIZON_BUCKETS:
        if b.name not in buckets:
            continue
        out_dir = cfg.root / "data" / "processed" / "m5_features" / f"{b.name}_train"
        missing_stores = [
            sid for sid in ALL_STORES if not (out_dir / f"store_id={sid}" / "features.parquet").exists()
        ]
        if not missing_stores:
            logger.info("Feature shards for %s already exist (all 10 stores).", b.name)
            reports[b.name] = {"skipped": True, "missing": 0}
            continue
        logger.info("Building %s feature shards for %d stores: %s", b.name, len(missing_stores), missing_stores)
        # Note: store active_target_only=False ONLY for fold/eval? We build active_target_only=True
        # for compact training shards, and verify Folds 3/4 have 100% active rows (853,720).
        # For Fold 1/2 missing pre-launch rows (369 and 96 out of 853,720), we fill 0.0 cleanly at eval.
        rep = build_features_to_parquet(
            cfg=cfg,
            store_ids=missing_stores,
            horizon_shift=b.shift_days,
            max_d_num=TRAIN_END_D,
            hier_dir=hier_dir,
            output_dir=out_dir,
            active_target_only=True,
            allow_holdout=False,
            item_chunk_size=1024,
        )
        reports[b.name] = rep
    return reports


def _train_lgbm_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    params: dict[str, Any],
    num_boost_round: int = 500,
    early_stopping_rounds: int = 40,
) -> tuple[lgb.Booster, int]:
    dtrain = lgb.Dataset(
        X_tr, label=y_tr, feature_name=list(FEATURE_COLS), categorical_feature=CAT_IDX, free_raw_data=True
    )
    dval = lgb.Dataset(X_es, label=y_es, reference=dtrain, free_raw_data=False)
    cbs = [lgb.early_stopping(early_stopping_rounds, verbose=False)] if early_stopping_rounds > 0 else []
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        callbacks=cbs,
    )
    best_iter = int(model.best_iteration) if model.best_iteration and model.best_iteration > 0 else num_boost_round
    del dtrain, dval
    gc.collect()
    return model, best_iter


def _run_ablations_and_arch(cfg, logger, reg: ExperimentRegistry, git_sha: str) -> dict[str, Any]:
    """Run objective ablation, tuning, architecture comparison, and XGBoost on isolated Fold 3."""
    f_root = cfg.root / "data" / "processed" / "m5_features" / "H28_train"
    ca1_pq = f_root / "store_id=CA_1" / "features.parquet"

    # Strict Fold 3 isolation: train <= 1829, early-stop 1830..1857, EVAL 1858..1885 (ZERO Fold 4 / Holdout!)
    X_tr, y_tr, _, _ = _load_xy([ca1_pq], d_max=1829)
    X_es, y_es, _, _ = _load_xy([ca1_pq], d_min=1830, d_max=1857)
    X_ev, y_ev, _, _ = _load_xy([ca1_pq], d_min=1858, d_max=1885)

    # 1. Objective ablation on CA_1 Fold 3
    base_params: dict[str, Any] = {
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "max_bin": 127,
        "force_col_wise": True,
        "num_threads": 6,
        "seed": 42,
        "verbose": -1,
    }
    obj_candidates = [
        ("regression_l2", {"objective": "regression", "metric": "rmse"}),
        ("poisson", {"objective": "poisson", "metric": "rmse"}),
        ("tweedie_1.1", {"objective": "tweedie", "tweedie_variance_power": 1.1, "metric": "rmse"}),
        ("tweedie_1.2", {"objective": "tweedie", "tweedie_variance_power": 1.2, "metric": "rmse"}),
    ]
    obj_results: dict[str, Any] = {}
    for name, o_params in obj_candidates:
        with ResourceMonitor(f"ablation_obj_{name}", sample_interval_sec=0.3) as mon:
            model, best_it = _train_lgbm_model(X_tr, y_tr, X_es, y_es, {**base_params, **o_params}, 400, 35)
            pred = np.maximum(model.predict(X_ev, num_iteration=best_it), 0.0)
            pt = compute_point_metrics(y_ev, pred)
            del model
            gc.collect()
            mon.set_work_counts(processed_rows=len(y_tr))
        obj_results[name] = {
            "best_iter": best_it,
            "fold3_ca1": pt,
            "duration_sec": mon.metrics.duration_sec,
            "peak_rss_mb": mon.metrics.process_rss_peak_mb,
        }
        logger.info("Obj %-15s | CA_1 F3 RMSE=%.4f WMAPE=%.4f MAE=%.4f bias=%.4f | it=%d | %.1fs",
                    name, pt["rmse"], pt["wmape"], pt["mae"], pt["bias"], best_it, mon.metrics.duration_sec)

    best_obj_name = min(obj_results, key=lambda k: obj_results[k]["fold3_ca1"]["rmse"])
    best_obj_params = dict(dict(obj_candidates)[best_obj_name])
    logger.info("Selected objective on CA_1 Fold 3: %s", best_obj_name)

    # 2. Focused hyperparameter tuning grid on CA_1 Fold 3 (frozen before full-scale!)
    hp_grid = [
        ("leaves31_bin63", {"num_leaves": 31, "min_data_in_leaf": 150, "max_bin": 63, "learning_rate": 0.05}),
        ("leaves63_bin127", {"num_leaves": 63, "min_data_in_leaf": 100, "max_bin": 127, "learning_rate": 0.05}),
        ("leaves127_bin127", {"num_leaves": 127, "min_data_in_leaf": 200, "max_bin": 127, "learning_rate": 0.04}),
        ("leaves63_reg", {"num_leaves": 63, "min_data_in_leaf": 200, "max_bin": 127, "learning_rate": 0.04, "lambda_l2": 5.0}),
    ]
    hp_results: dict[str, Any] = {}
    for name, hp in hp_grid:
        p_full = {**base_params, **best_obj_params, **hp}
        with ResourceMonitor(f"tune_{name}", sample_interval_sec=0.3) as mon:
            model, best_it = _train_lgbm_model(X_tr, y_tr, X_es, y_es, p_full, 450, 35)
            pred = np.maximum(model.predict(X_ev, num_iteration=best_it), 0.0)
            pt = compute_point_metrics(y_ev, pred)
            del model
            gc.collect()
            mon.set_work_counts(processed_rows=len(y_tr))
        hp_results[name] = {
            "params": hp,
            "best_iter": best_it,
            "fold3_ca1": pt,
            "duration_sec": mon.metrics.duration_sec,
            "peak_rss_mb": mon.metrics.process_rss_peak_mb,
        }
        logger.info("HP  %-18s | CA_1 F3 RMSE=%.4f WMAPE=%.4f | it=%d | %.1fs | RSS=%.0fMB",
                    name, pt["rmse"], pt["wmape"], best_it, mon.metrics.duration_sec, mon.metrics.process_rss_peak_mb)

    best_hp_name = min(hp_results, key=lambda k: hp_results[k]["fold3_ca1"]["rmse"])
    frozen_params = {**base_params, **best_obj_params, **hp_results[best_hp_name]["params"]}
    frozen_rounds = max(120, min(400, int(hp_results[best_hp_name]["best_iter"])))
    logger.info("Frozen LightGBM config: %s (%s), rounds=%d", best_obj_name, best_hp_name, frozen_rounds)

    # 3. XGBoost `hist` comparative benchmark on exact matched CA_1 Fold 3!
    xgb_results: dict[str, Any] = {}
    for xname, xobj in [("xgb_l2", "reg:squarederror"), ("xgb_tweedie_1.1", "reg:tweedie")]:
        with ResourceMonitor(f"bench_{xname}", sample_interval_sec=0.3) as mon:
            dtr_x = xgb.DMatrix(X_tr, label=y_tr)
            des_x = xgb.DMatrix(X_es, label=y_es)
            dev_x = xgb.DMatrix(X_ev, label=y_ev)
            xp: dict[str, Any] = {
                "objective": xobj,
                "eval_metric": "rmse",
                "tree_method": "hist",
                "max_depth": 7,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "max_bin": 127,
                "nthread": 6,
                "seed": 42,
            }
            if xobj == "reg:tweedie":
                xp["tweedie_variance_power"] = 1.1
            bst = xgb.train(xp, dtr_x, num_boost_round=400, evals=[(des_x, "es")], early_stopping_rounds=35, verbose_eval=False)
            pred_x = np.maximum(bst.predict(dev_x), 0.0)
            pt_x = compute_point_metrics(y_ev, pred_x)
            del dtr_x, des_x, dev_x, bst
            gc.collect()
            mon.set_work_counts(processed_rows=len(y_tr))
        xgb_results[xname] = {
            "fold3_ca1": pt_x,
            "duration_sec": mon.metrics.duration_sec,
            "peak_rss_mb": mon.metrics.process_rss_peak_mb,
        }
        reg.log(
            ExperimentRecord(
                experiment_id=f"phase4b_{xname}_ca1_f3",
                phase="4B",
                model_name=xname,
                strategy="store_specific_benchmark",
                objective=xobj,
                horizon_scope="H28",
                dataset_scope="CA_1_fold3",
                dataset_checksum="0349BA38A2EF",
                git_commit=git_sha,
                random_seed=42,
                feature_count=len(FEATURE_COLS),
                training_rows=len(y_tr),
                validation_rows=len(y_ev),
                training_duration_sec=mon.metrics.duration_sec,
                peak_rss_mb=mon.metrics.process_rss_peak_mb,
                artifact_path="benchmark_only",
                artifact_size_mb=0.0,
                metrics=pt_x,
                params=xp,
            )
        )
        logger.info("XGB %-18s | CA_1 F3 RMSE=%.4f WMAPE=%.4f | %.1fs | RSS=%.0fMB",
                    xname, pt_x["rmse"], pt_x["wmape"], mon.metrics.duration_sec, mon.metrics.process_rss_peak_mb)

    del X_tr, y_tr, X_es, y_es, X_ev, y_ev
    gc.collect()

    # 4. Matched 3-store architecture comparison (CA_1, TX_2, WI_2 — 1 store per state, Fold 3!)
    # Use matched recent window d_1000..d_1829 (~7.5M rows across 3 stores) so global_3 stays RAM-safe!
    arch_d_min = 1000
    sub_stores = ["CA_1", "TX_2", "WI_2"]
    sub_pqs = [f_root / f"store_id={s}" / "features.parquet" for s in sub_stores]

    # 4a. Store-specific (3 independent models)
    ss_preds, ss_trues, ss_es_preds, ss_es_trues, ss_store_ids = [], [], [], [], []
    ss_train_rows = 0
    with ResourceMonitor("arch_store_specific_3", sample_interval_sec=0.3) as mon_ss:
        for s, pq in zip(sub_stores, sub_pqs, strict=True):
            Xt, yt, _, _ = _load_xy([pq], d_min=arch_d_min, d_max=1829)
            Xe, ye, _, _ = _load_xy([pq], d_min=1830, d_max=1857)
            Xv, yv, _, _ = _load_xy([pq], d_min=1858, d_max=1885)
            ss_train_rows += len(yt)
            m, bi = _train_lgbm_model(Xt, yt, Xe, ye, frozen_params, frozen_rounds + 50, 35)
            ss_es_preds.append(np.maximum(m.predict(Xe, num_iteration=bi), 0.0))
            ss_es_trues.append(ye)
            ss_preds.append(np.maximum(m.predict(Xv, num_iteration=bi), 0.0))
            ss_trues.append(yv)
            ss_store_ids.append(np.full(len(yv), s))
            del Xt, yt, Xe, ye, Xv, yv, m
            gc.collect()
        mon_ss.set_work_counts(processed_rows=ss_train_rows)
    arch_ss = compute_point_metrics(np.concatenate(ss_trues), np.concatenate(ss_preds))

    # 4b. Category-specific (3 models across the 3 stores)
    cs_preds, cs_trues = [], []
    cs_train_rows = 0
    with ResourceMonitor("arch_category_specific_3", sample_interval_sec=0.3) as mon_cs:
        for c_id, _c_name in enumerate(CAT_VOCAB):
            Xt, yt, _, _ = _load_xy(sub_pqs, d_min=arch_d_min, d_max=1829, cat_filter=c_id)
            Xe, ye, _, _ = _load_xy(sub_pqs, d_min=1830, d_max=1857, cat_filter=c_id)
            Xv, yv, _, _ = _load_xy(sub_pqs, d_min=1858, d_max=1885, cat_filter=c_id)
            cs_train_rows += len(yt)
            m, bi = _train_lgbm_model(Xt, yt, Xe, ye, frozen_params, frozen_rounds + 50, 35)
            cs_preds.append(np.maximum(m.predict(Xv, num_iteration=bi), 0.0))
            cs_trues.append(yv)
            del Xt, yt, Xe, ye, Xv, yv, m
            gc.collect()
        mon_cs.set_work_counts(processed_rows=cs_train_rows)
    arch_cs = compute_point_metrics(np.concatenate(cs_trues), np.concatenate(cs_preds))

    # 4c. Global (1 model across all 3 stores) + 4d. Global + Store Calibration (fit strictly on Fold 2 ES!)
    with ResourceMonitor("arch_global_3stores", sample_interval_sec=0.3) as mon_gl:
        gl_params = {**frozen_params, "max_bin": min(int(frozen_params["max_bin"]), 63)}
        Xt, yt, _, _ = _load_xy(sub_pqs, d_min=arch_d_min, d_max=1829)
        Xe, ye, _, _ = _load_xy(sub_pqs, d_min=1830, d_max=1857)
        Xv, yv, _, _ = _load_xy(sub_pqs, d_min=1858, d_max=1885)
        gl_train_rows = len(yt)
        m_gl, bi_gl = _train_lgbm_model(Xt, yt, Xe, ye, gl_params, frozen_rounds + 50, 35)
        del Xt, yt
        gc.collect()
        gl_es_pred = np.maximum(m_gl.predict(Xe, num_iteration=bi_gl), 0.0)
        gl_ev_pred = np.maximum(m_gl.predict(Xv, num_iteration=bi_gl), 0.0)
        s_idx_col = FEATURE_COLS.index("store_idx")
        es_store = Xe[:, s_idx_col].astype(np.int32)
        ev_store = Xv[:, s_idx_col].astype(np.int32)
        # Fit multiplicative store calibration strictly on Fold 2 ES predictions (zero eval leak!)
        gl_cal_pred = gl_ev_pred.copy()
        cal_factors: dict[int, float] = {}
        for st_code in np.unique(ev_store):
            me = es_store == st_code
            p_sum = float(np.sum(gl_es_pred[me]))
            y_sum = float(np.sum(ye[me]))
            mult = np.clip(y_sum / max(p_sum, 1e-6), 0.80, 1.25)
            cal_factors[int(st_code)] = round(float(mult), 4)
            gl_cal_pred[ev_store == st_code] *= mult
        del Xe, ye, Xv, m_gl
        gc.collect()
        mon_gl.set_work_counts(processed_rows=gl_train_rows)

    arch_gl = compute_point_metrics(yv, gl_ev_pred)
    arch_gl_cal = compute_point_metrics(yv, gl_cal_pred)

    arch_results = {
        "store_specific_3": {"metrics": arch_ss, "duration_sec": mon_ss.metrics.duration_sec, "peak_rss_mb": mon_ss.metrics.process_rss_peak_mb, "train_rows": ss_train_rows},
        "category_specific_3": {"metrics": arch_cs, "duration_sec": mon_cs.metrics.duration_sec, "peak_rss_mb": mon_cs.metrics.process_rss_peak_mb, "train_rows": cs_train_rows},
        "global_3": {"metrics": arch_gl, "duration_sec": mon_gl.metrics.duration_sec, "peak_rss_mb": mon_gl.metrics.process_rss_peak_mb, "train_rows": gl_train_rows},
        "global_3_store_calibrated": {"metrics": arch_gl_cal, "cal_factors": cal_factors},
    }
    for k, v in arch_results.items():
        m = v["metrics"]
        logger.info("Arch %-26s | 3-store F3 RMSE=%.4f WMAPE=%.4f MAE=%.4f bias=%.4f", k, m["rmse"], m["wmape"], m["mae"], m["bias"])

    summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tuning_isolation": "Strictly Fold 3 (train<=1829, es=1830..1857, eval=1858..1885). Zero Fold 4 or Holdout access.",
        "objective_ablation_ca1_f3": obj_results,
        "selected_objective": best_obj_name,
        "hp_tuning_ca1_f3": hp_results,
        "selected_hp_name": best_hp_name,
        "frozen_params": frozen_params,
        "frozen_num_boost_round": frozen_rounds,
        "xgboost_comparison_ca1_f3": xgb_results,
        "architecture_comparison_3stores_f3": arch_results,
    }
    out_path = cfg.benchmarks_dir / "phase4b_ablations_and_arch.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _train_full_10store_direct_and_quantiles(cfg, logger, frozen_params: dict[str, Any], frozen_rounds: int, reg: ExperimentRegistry, git_sha: str) -> dict[str, Any]:
    """Train 10 sequential store-specific models x 3 direct buckets (H7, H14, H28) + H28 quantiles (P10,P50,P90,P95).

    Evaluation uses strict rolling-origin Fold 4 (origin=1885, val=1886..1913) with models trained
    strictly on d_1..d_1885 (fixed frozen rounds — ZERO peeking at val!).
    Then retrains final locked production artifacts on FULL d_1..d_1913 (46,027,957 active rows!)
    ready for post-Gate-2 final holdout scoring (d_1914..d_1941) and Phase 6/7 serving!
    """
    model_dir = cfg.root / "artifacts" / "models" / "lgbm_store_direct"
    model_dir.mkdir(parents=True, exist_ok=True)
    f_dirs = {
        b.name: cfg.root / "data" / "processed" / "m5_features" / f"{b.name}_train"
        for b in HORIZON_BUCKETS
    }
    pred_dir = cfg.root / "artifacts" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Fold 4 (d_1886..d_1913) rolling-origin CV predictions (30,490 x 28)
    n_items = 3049
    fold4_preds = np.zeros((len(ALL_STORES) * n_items, 28), dtype=np.float32)
    fold4_q = np.zeros((len(ALL_STORES) * n_items, 28, 4), dtype=np.float32)  # P10, P50, P90, P95
    quantiles = (0.10, 0.50, 0.90, 0.95)
    f4_origin = ROLLING_FOLDS[-1].origin_d  # 1885
    f4_start = ROLLING_FOLDS[-1].val_start_d  # 1886
    f4_end = ROLLING_FOLDS[-1].val_end_d  # 1913

    train_stats_all: list[dict[str, Any]] = []
    total_unique_train_rows_h28 = 0
    total_model_bytes = 0
    t_all = time.perf_counter()

    for s_pos, sid in enumerate(ALL_STORES):
        lo = s_pos * n_items
        s_stat: dict[str, Any] = {"store_id": sid, "buckets": {}}

        for b in HORIZON_BUCKETS:
            pq_path = f_dirs[b.name] / f"store_id={sid}" / "features.parquet"
            # --- 1) Fold 4 rolling-origin model (trained strictly <= 1885, frozen rounds) ---
            with ResourceMonitor(f"f4_{b.name}_{sid}", sample_interval_sec=0.4) as mon_f4:
                X_tr, y_tr, _, _ = _load_xy([pq_path], d_max=f4_origin)
                X_va, _, d_va, i_va = _load_xy([pq_path], d_min=f4_start + b.h_min - 1, d_max=f4_start + b.h_max - 1)
                dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=list(FEATURE_COLS), categorical_feature=CAT_IDX, free_raw_data=True)
                n_tr_f4 = len(y_tr)
                del X_tr, y_tr
                gc.collect()
                p_fixed = {**frozen_params, "num_threads": 6}
                bst_f4 = lgb.train(p_fixed, dtr, num_boost_round=frozen_rounds)
                del dtr
                gc.collect()

                p_va = np.maximum(bst_f4.predict(X_va), 0.0).astype(np.float32)
                step_idx = (d_va - f4_start).astype(np.int32)
                fold4_preds[lo + i_va.astype(np.int32), step_idx] = p_va
                del bst_f4, X_va
                gc.collect()
                mon_f4.set_work_counts(processed_rows=n_tr_f4)

            # --- 2) Full pre-holdout locked model (d_1..d_1913) for post-Gate-2 holdout & serving ---
            m_path = model_dir / f"{b.name}_{sid}.txt"
            m_tmp = m_path.with_suffix(".txt.tmp")
            with ResourceMonitor(f"full_{b.name}_{sid}", sample_interval_sec=0.4) as mon_full:
                X_full, y_full, _, _ = _load_xy([pq_path], d_max=TRAIN_END_D)
                n_tr_full = len(y_full)
                dtr_f = lgb.Dataset(X_full, label=y_full, feature_name=list(FEATURE_COLS), categorical_feature=CAT_IDX, free_raw_data=True)
                del X_full, y_full
                gc.collect()
                bst_full = lgb.train({**frozen_params, "num_threads": 6}, dtr_f, num_boost_round=frozen_rounds)
                bst_full.save_model(str(m_tmp))
                os.replace(m_tmp, m_path)
                m_bytes = m_path.stat().st_size
                total_model_bytes += m_bytes
                del dtr_f, bst_full
                gc.collect()
                mon_full.set_work_counts(processed_rows=n_tr_full, output_bytes=m_bytes)

            if b.name == "H28":
                total_unique_train_rows_h28 += n_tr_full

            s_stat["buckets"][b.name] = {
                "fold4_train_rows": n_tr_f4,
                "fold4_sec": mon_f4.metrics.duration_sec,
                "fold4_peak_rss_mb": mon_f4.metrics.process_rss_peak_mb,
                "full_train_rows": n_tr_full,
                "full_sec": mon_full.metrics.duration_sec,
                "full_peak_rss_mb": mon_full.metrics.process_rss_peak_mb,
                "model_mb": round(m_bytes / (1024**2), 3),
            }
            logger.info(
                "Store %s %-3s | F4=%d rows (%.1fs) | Full=%d rows (%.1fs, RSS=%.0fMB, %.2fMB)",
                sid, b.name, n_tr_f4, mon_f4.metrics.duration_sec,
                n_tr_full, mon_full.metrics.duration_sec, mon_full.metrics.process_rss_peak_mb, m_bytes / (1024**2),
            )

        # --- 3) Quantile models (P10, P50, P90, P95) using H28 safe features (full 28d horizon uncertainty!) ---
        # Trained on recent 900 days (d_num >= 1014) per store for fast, well-calibrated recent-regime quantiles!
        pq_h28 = f_dirs["H28"] / f"store_id={sid}" / "features.parquet"
        X_qf4, y_qf4, _, _ = _load_xy([pq_h28], d_min=986, d_max=f4_origin)
        X_qva, _, d_qva, i_qva = _load_xy([pq_h28], d_min=f4_start, d_max=f4_end)
        dtr_q_f4 = lgb.Dataset(X_qf4, label=y_qf4, feature_name=list(FEATURE_COLS), categorical_feature=CAT_IDX, free_raw_data=True)
        del X_qf4, y_qf4
        gc.collect()
        for qi, alpha in enumerate(quantiles):
            q_params = {
                "objective": "quantile",
                "alpha": alpha,
                "learning_rate": 0.06,
                "num_leaves": 47,
                "min_data_in_leaf": 150,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "max_bin": 63,
                "force_col_wise": True,
                "num_threads": 6,
                "seed": 42 + qi,
                "verbose": -1,
            }
            bst_q = lgb.train(q_params, dtr_q_f4, num_boost_round=160)
            fold4_q[lo + i_qva.astype(np.int32), (d_qva - f4_start).astype(np.int32), qi] = np.maximum(bst_q.predict(X_qva), 0.0).astype(np.float32)
            del bst_q
        del dtr_q_f4, X_qva
        gc.collect()

        # Also train & save locked full pre-holdout quantile models (d_1014..d_1913) for holdout & inventory phase!
        X_qfull, y_qfull, _, _ = _load_xy([pq_h28], d_min=1014, d_max=TRAIN_END_D)
        dtr_q_full = lgb.Dataset(X_qfull, label=y_qfull, feature_name=list(FEATURE_COLS), categorical_feature=CAT_IDX, free_raw_data=True)
        del X_qfull, y_qfull
        gc.collect()
        for qi, alpha in enumerate(quantiles):
            q_tag = f"P{int(round(alpha * 100))}"
            q_path = model_dir / f"Q_{q_tag}_{sid}.txt"
            q_tmp = q_path.with_suffix(".txt.tmp")
            q_params = {
                "objective": "quantile",
                "alpha": alpha,
                "learning_rate": 0.06,
                "num_leaves": 47,
                "min_data_in_leaf": 150,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "max_bin": 63,
                "force_col_wise": True,
                "num_threads": 6,
                "seed": 42 + qi,
                "verbose": -1,
            }
            bst_qf = lgb.train(q_params, dtr_q_full, num_boost_round=160)
            bst_qf.save_model(str(q_tmp))
            os.replace(q_tmp, q_path)
            total_model_bytes += q_path.stat().st_size
            del bst_qf
        del dtr_q_full
        gc.collect()
        train_stats_all.append(s_stat)
        logger.info("Store %s quantiles P10/P50/P90/P95 complete.", sid)

    # Save Fold 4 full-scale predictions (point + raw quantiles) for Phase 5 evaluation!
    np.save(pred_dir / "lgbm_direct_fold4_point.npy", fold4_preds)
    np.save(pred_dir / "lgbm_h28_fold4_quantiles_raw.npy", fold4_q)

    # Quick Fold 4 WRMSSE check strictly inside training period (d_1886..d_1913)
    meta_df, sales_wide, price_wide, _ = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir,
        cfg.dataset.dim_items_parquet,
        cfg.dataset.dim_stores_parquet,
        max_d_num=TRAIN_END_D,
    )
    hist_s = sales_wide[:, :f4_origin].astype(np.float64)
    hist_p = price_wide[:, f4_origin - 28 : f4_origin]
    hist_s28 = sales_wide[:, f4_origin - 28 : f4_origin]
    rev28 = np.sum(np.where(np.isfinite(hist_p), hist_s28 * hist_p, 0.0), axis=1).astype(np.float64)
    ev = M5HierarchicalEvaluator(meta_df, hist_s, rev28)
    y_t4 = sales_wide[:, f4_start - 1 : f4_end].astype(np.float64)
    h_res4 = ev.score(y_t4, fold4_preds.astype(np.float64))
    pt4 = compute_point_metrics(y_t4.ravel(), fold4_preds.ravel())
    total_sec = round(time.perf_counter() - t_all, 2)

    reg.log(
        ExperimentRecord(
            experiment_id="phase4b_lgbm_store_direct_h7_h14_h28",
            phase="4B",
            model_name="lgbm_store_direct_3bucket",
            strategy="10_store_specific_direct_H7_H14_H28",
            objective=str(frozen_params.get("objective")),
            horizon_scope="1..28",
            dataset_scope="all_10_stores_30490_series",
            dataset_checksum="0349BA38A2EF",
            git_commit=git_sha,
            random_seed=42,
            feature_count=len(FEATURE_COLS),
            training_rows=total_unique_train_rows_h28,
            validation_rows=30_490 * 28,
            training_duration_sec=total_sec,
            peak_rss_mb=max(
                st["buckets"][bn]["full_peak_rss_mb"] for st in train_stats_all for bn in ("H7", "H14", "H28")
            ),
            artifact_path=str(model_dir.relative_to(cfg.root)),
            artifact_size_mb=round(total_model_bytes / (1024**2), 2),
            metrics={"fold4_wrmsse": h_res4["wrmsse"], **pt4},
            params=frozen_params,
            status="champion_candidate",
            notes=f"Unique active pre-holdout training rows (d_1..d_1913): {total_unique_train_rows_h28}",
        )
    )

    full_summary = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "unique_active_training_rows_d1_1913": total_unique_train_rows_h28,
        "total_duration_sec": total_sec,
        "total_artifact_mb": round(total_model_bytes / (1024**2), 2),
        "frozen_params": frozen_params,
        "frozen_num_boost_round": frozen_rounds,
        "fold4_point_metrics": pt4,
        "fold4_hierarchical_wrmsse": h_res4,
        "per_store_stats": train_stats_all,
    }
    out_path = cfg.benchmarks_dir / "phase4b_full_10store_training.json"
    out_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    logger.info(
        "FULL 10-STORE LGBM COMPLETE! Unique active train rows=%d | F4 WRMSSE=%.5f | WMAPE=%.4f | RMSE=%.4f | %.1fs | %.1f MB artifacts",
        total_unique_train_rows_h28, h_res4["wrmsse"], pt4["wmape"], pt4["rmse"], total_sec, total_model_bytes / (1024**2),
    )
    return full_summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["features", "ablate", "train_full", "all"], default="all")
    args = parser.parse_args()

    cfg = load_data_config()
    logger = configure_logging()
    reg = ExperimentRegistry(cfg.root / "artifacts" / "experiments" / "registry.jsonl")
    git_sha = current_git_commit(cfg.root)

    if args.stage in ("features", "all"):
        _build_all_feature_shards(cfg, logger, buckets=("H7", "H14", "H28"))

    ab_path = cfg.benchmarks_dir / "phase4b_ablations_and_arch.json"
    if args.stage in ("ablate", "all"):
        ab = _run_ablations_and_arch(cfg, logger, reg, git_sha)
    if args.stage in ("train_full", "all"):
        if args.stage == "train_full":
            ab = json.loads(ab_path.read_text(encoding="utf-8"))
        _train_full_10store_direct_and_quantiles(
            cfg, logger, ab["frozen_params"], int(ab["frozen_num_boost_round"]), reg, git_sha
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
