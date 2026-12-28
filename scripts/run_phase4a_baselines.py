"""Phase 4A: All 7 causal baselines across ALL 30,490 series x 4 rolling folds + CA_1 LightGBM RSS benchmark."""

from __future__ import annotations

import gc
import json
import time

import lightgbm as lgb
import numpy as np

from optidemand.data.config import load_data_config
from optidemand.evaluation.metrics import (
    M5HierarchicalEvaluator,
    compute_demand_regimes_origin,
    compute_point_metrics,
    load_store_meta_and_wide,
)
from optidemand.evaluation.registry import ExperimentRecord, ExperimentRegistry, current_git_commit
from optidemand.features.pipeline import (
    CATEGORICAL_FEATURES,
    FEATURE_COLS,
    build_features_to_parquet,
)
from optidemand.features.splits import ROLLING_FOLDS, TRAIN_END_D
from optidemand.forecasting.baselines import BASELINE_REGISTRY, predict_baseline
from optidemand.utils.logging_config import configure_logging
from optidemand.utils.resources import ResourceMonitor


def main() -> int:
    cfg = load_data_config()
    logger = configure_logging()
    reg = ExperimentRegistry(cfg.root / "artifacts" / "experiments" / "registry.jsonl")
    git_sha = current_git_commit(cfg.root)

    # 1. Load compact wide matrices STRICTLY up to TRAIN_END_D = 1913 (zero holdout access!)
    with ResourceMonitor("load_wide_train_all10", sample_interval_sec=0.25) as mon_load:
        meta_df, sales_wide, price_wide, active_wide = load_store_meta_and_wide(
            cfg.dataset.sales_parquet_dir,
            cfg.dataset.dim_items_parquet,
            cfg.dataset.dim_stores_parquet,
            max_d_num=TRAIN_END_D,
        )
        mon_load.set_work_counts(processed_rows=sales_wide.size)
    logger.info(
        "Loaded full 10-store train-only wide matrices %s in %.2fs (peak RSS %.1f MB)",
        sales_wide.shape,
        mon_load.metrics.duration_sec,
        mon_load.metrics.process_rss_peak_mb,
    )

    # 2. Evaluate all 7 baselines across ALL 4 rolling-origin folds (ALL 30,490 series!)
    baseline_results: dict[str, dict] = {}
    fold_evaluators: dict[str, tuple[M5HierarchicalEvaluator, np.ndarray]] = {}
    for fold in ROLLING_FOLDS:
        o = fold.origin_d  # 1-based; slice [:, :o] gives days 1..o!
        hist_s = sales_wide[:, :o].astype(np.float64)
        hist_p = price_wide[:, o - 28 : o]
        hist_s28 = sales_wide[:, o - 28 : o]
        rev28 = np.sum(np.where(np.isfinite(hist_p), hist_s28 * hist_p, 0.0), axis=1).astype(np.float64)
        fold_evaluators[fold.name] = (
            M5HierarchicalEvaluator(meta_df, hist_s, rev28),
            compute_demand_regimes_origin(sales_wide[:, :o], active_wide[:, :o]),
        )

    for bname in BASELINE_REGISTRY:
        fold_rows = []
        all_preds_flat = []
        all_trues_flat = []
        h7_p, h7_t, h14_p, h14_t, h28_p, h28_t = [], [], [], [], [], []
        t0 = time.perf_counter()
        with ResourceMonitor(f"baseline_{bname}", sample_interval_sec=0.3) as mon_b:
            for fold in ROLLING_FOLDS:
                o = fold.origin_d
                y_true = sales_wide[:, fold.val_start_d - 1 : fold.val_end_d].astype(np.float64)
                y_pred = predict_baseline(
                    bname,
                    sales_wide[:, :o],
                    active_wide[:, :o],
                    horizon=28,
                ).astype(np.float64)
                ev, _ = fold_evaluators[fold.name]
                h_res = ev.score(y_true, y_pred)
                pt = compute_point_metrics(y_true.ravel(), y_pred.ravel())
                fold_rows.append(
                    {
                        "fold": fold.name,
                        "origin_d": o,
                        "val_start_d": fold.val_start_d,
                        "val_end_d": fold.val_end_d,
                        "wrmsse": h_res["wrmsse"],
                        "L12_wrmsse": h_res["bottom_rmsse_weighted"],
                        "L1_wrmsse": h_res["levels"]["L1_Total"]["wrmsse"],
                        **pt,
                    }
                )
                all_preds_flat.append(y_pred.ravel())
                all_trues_flat.append(y_true.ravel())
                h7_p.append(y_pred[:, :7].ravel())
                h7_t.append(y_true[:, :7].ravel())
                h14_p.append(y_pred[:, :14].ravel())
                h14_t.append(y_true[:, :14].ravel())
                h28_p.append(y_pred[:, :28].ravel())
                h28_t.append(y_true[:, :28].ravel())
            mon_b.set_work_counts(processed_rows=4 * 30_490 * 28)

        dur = round(time.perf_counter() - t0, 2)
        mean_wrmsse = round(float(np.mean([r["wrmsse"] for r in fold_rows])), 6)
        agg_pt = compute_point_metrics(np.concatenate(all_trues_flat), np.concatenate(all_preds_flat))
        h_breakdown = {
            "h1_7": compute_point_metrics(np.concatenate(h7_t), np.concatenate(h7_p)),
            "h1_14": compute_point_metrics(np.concatenate(h14_t), np.concatenate(h14_p)),
            "h1_28": compute_point_metrics(np.concatenate(h28_t), np.concatenate(h28_p)),
        }
        # Also report fold_4 regime breakdown & CA_1 matched slice
        ca1_mask = (meta_df["store_id"] == "CA_1").to_numpy()
        f4 = ROLLING_FOLDS[-1]
        y_t4 = sales_wide[:, f4.val_start_d - 1 : f4.val_end_d].astype(np.float64)
        y_p4 = predict_baseline(bname, sales_wide[:, : f4.origin_d], active_wide[:, : f4.origin_d], 28).astype(np.float64)
        ca1_f4 = compute_point_metrics(y_t4[ca1_mask].ravel(), y_p4[ca1_mask].ravel())

        baseline_results[bname] = {
            "mean_wrmsse_4folds": mean_wrmsse,
            "aggregate_4folds": agg_pt,
            "horizon_breakdown": h_breakdown,
            "ca1_fold4": ca1_f4,
            "folds": fold_rows,
            "duration_sec": dur,
            "peak_rss_mb": mon_b.metrics.process_rss_peak_mb,
        }
        reg.log(
            ExperimentRecord(
                experiment_id=f"phase4a_baseline_{bname}",
                phase="4A",
                model_name=bname,
                strategy="direct_causal_baseline",
                objective="point_baseline",
                horizon_scope="1..28",
                dataset_scope="all_10_stores_30490_series",
                dataset_checksum="0349BA38A2EF",
                git_commit=git_sha,
                random_seed=0,
                feature_count=0,
                training_rows=0,
                validation_rows=4 * 30_490 * 28,
                training_duration_sec=dur,
                peak_rss_mb=mon_b.metrics.process_rss_peak_mb,
                artifact_path="none_stateless",
                artifact_size_mb=0.0,
                metrics={"mean_wrmsse_4folds": mean_wrmsse, **agg_pt, "ca1_fold4_wmape": ca1_f4["wmape"]},
                status="baseline",
            )
        )
        logger.info(
            "Baseline %-18s | 4-fold WRMSSE=%.5f | WMAPE=%.4f | RMSE=%.4f | CA_1 F4 WMAPE=%.4f | %.2fs",
            bname, mean_wrmsse, agg_pt["wmape"], agg_pt["rmse"], ca1_f4["wmape"], dur,
        )

    del sales_wide, price_wide, active_wide, fold_evaluators
    gc.collect()

    # 3. Phase 4A Resource Benchmark: Chunked CA_1 H28 feature build + CA_1 LightGBM actual peak RSS!
    hier_dir = cfg.root / "data" / "interim" / "hier_daily_train"
    out_h28 = cfg.root / "data" / "processed" / "m5_features" / "H28_train"
    feat_rep = build_features_to_parquet(
        cfg=cfg,
        store_ids=["CA_1"],
        horizon_shift=28,
        max_d_num=TRAIN_END_D,
        hier_dir=hier_dir,
        output_dir=out_h28,
        active_target_only=True,
        allow_holdout=False,
        item_chunk_size=1024,
    )

    import polars as pl

    f_path = out_h28 / "store_id=CA_1" / "features.parquet"
    with ResourceMonitor("phase4a_lgbm_ca1_rss_probe", sample_interval_sec=0.25) as mon_lgb:
        df = pl.read_parquet(f_path, columns=["d_num", "sales"] + list(FEATURE_COLS))
        tr = df.filter(pl.col("d_num") <= 1885)
        va = df.filter((pl.col("d_num") >= 1886) & (pl.col("d_num") <= 1913))
        X_tr = tr.select(list(FEATURE_COLS)).to_numpy().astype(np.float32)
        y_tr = tr["sales"].to_numpy().astype(np.float32)
        X_va = va.select(list(FEATURE_COLS)).to_numpy().astype(np.float32)
        y_va = va["sales"].to_numpy().astype(np.float32)
        cat_idx = [FEATURE_COLS.index(c) for c in CATEGORICAL_FEATURES]
        n_tr_rows = len(y_tr)
        del df, tr, va
        gc.collect()

        dtrain = lgb.Dataset(
            X_tr,
            label=y_tr,
            feature_name=list(FEATURE_COLS),
            categorical_feature=cat_idx,
            free_raw_data=True,
        )
        dval = lgb.Dataset(X_va, label=y_va, reference=dtrain, free_raw_data=False)
        del X_tr, y_tr
        gc.collect()

        model = lgb.train(
            {
                "objective": "tweedie",
                "tweedie_variance_power": 1.1,
                "metric": "rmse",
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
            },
            dtrain,
            num_boost_round=300,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        preds = np.maximum(model.predict(X_va), 0.0)
        ca1_lgb_pt = compute_point_metrics(y_va, preds)
        mon_lgb.set_work_counts(processed_rows=n_tr_rows)
        del dtrain, dval, X_va, y_va, model
        gc.collect()

    out = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baselines_all10_4folds": baseline_results,
        "ca1_chunked_feature_benchmark": feat_rep,
        "ca1_lgbm_tweedie_rss_probe": {
            "train_rows": n_tr_rows,
            "val_rows": ca1_lgb_pt["n"],
            "metrics_fold4": ca1_lgb_pt,
            "resource_metrics": mon_lgb.metrics.to_dict(),
        },
    }
    out_path = cfg.benchmarks_dir / "phase4a_baselines_and_rss.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info(
        "CA_1 LightGBM Tweedie probe: %d train rows | F4 WMAPE=%.4f RMSE=%.4f | %.2fs | PEAK RSS=%.1f MB (min free RAM=%.2f GB)",
        n_tr_rows,
        ca1_lgb_pt["wmape"],
        ca1_lgb_pt["rmse"],
        mon_lgb.metrics.duration_sec,
        mon_lgb.metrics.process_rss_peak_mb,
        mon_lgb.metrics.available_ram_min_gb,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
