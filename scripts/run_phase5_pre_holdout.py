"""Phase 5 (Pre-Holdout): Comprehensive evaluation, WRMSSE, quantiles, SHAP, historical replay monitoring.

STRICT HOLDOUT ISOLATION: reads ONLY d_1..d_1913. Final holdout d_1914..d_1941 is untouched until
Codex Review Gate 2 passes!
"""

from __future__ import annotations

import gc
import json
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import shap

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
from optidemand.evaluation.registry import (
    build_historical_replay_monitoring,
    current_git_commit,
)
from optidemand.features.pipeline import CATEGORICAL_FEATURES, FEATURE_COLS
from optidemand.features.splits import ROLLING_FOLDS, TRAIN_END_D
from optidemand.forecasting.baselines import BASELINE_REGISTRY, predict_baseline
from optidemand.utils.logging_config import configure_logging

ALL_STORES = ("CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3")
CAT_IDX = [FEATURE_COLS.index(c) for c in CATEGORICAL_FEATURES]


def _group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: np.ndarray,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for lab in sorted(set(str(x) for x in labels)):
        m = labels == lab
        out[lab] = compute_point_metrics(y_true[m].ravel(), y_pred[m].ravel())
    return out


def _evaluate_quantiles(
    y_true_2d: np.ndarray,
    q_raw_3d: np.ndarray,
    regimes: np.ndarray,
) -> dict[str, Any]:
    """Evaluate raw crossing rate, repair non-negative monotonicity, pinball loss, coverage, width."""
    n_obs = y_true_2d.size
    y_flat = y_true_2d.ravel().astype(np.float64)
    q_flat_raw = q_raw_3d.reshape(n_obs, 4).astype(np.float64)
    raw_cross_rate = quantile_crossing_rate(q_flat_raw)
    q_fix = enforce_non_negative_monotonic_quantiles(q_flat_raw)
    fixed_cross_rate = quantile_crossing_rate(q_fix)
    alphas = (0.10, 0.50, 0.90, 0.95)
    pb = {f"P{int(a * 100)}": round(pinball_loss(y_flat, q_fix[:, i], a), 5) for i, a in enumerate(alphas)}
    cov_80 = interval_coverage(y_flat, q_fix[:, 0], q_fix[:, 2])  # P10..P90
    wid_80 = interval_width(q_fix[:, 0], q_fix[:, 2])
    cov_85 = interval_coverage(y_flat, q_fix[:, 0], q_fix[:, 3])  # P10..P95
    wid_85 = interval_width(q_fix[:, 0], q_fix[:, 3])

    # Regime calibration
    reg_rep = np.repeat(regimes, y_true_2d.shape[1])
    by_regime: dict[str, dict[str, Any]] = {}
    for r in sorted(set(str(x) for x in regimes)):
        m = reg_rep == r
        by_regime[r] = {
            "obs": int(np.sum(m)),
            "p10_p90_coverage": round(interval_coverage(y_flat[m], q_fix[m, 0], q_fix[m, 2]), 5),
            "p10_p90_width": round(interval_width(q_fix[m, 0], q_fix[m, 2]), 5),
            "p50_pinball": round(pinball_loss(y_flat[m], q_fix[m, 1], 0.50), 5),
            "p90_pinball": round(pinball_loss(y_flat[m], q_fix[m, 2], 0.90), 5),
        }

    return {
        "quantiles": ["P10", "P50", "P90", "P95"],
        "raw_crossing_note": "Measured after non-negative clipping and before ascending monotonic sort repair.",
        "raw_crossing_rate_before_repair": round(raw_cross_rate, 6),
        "crossing_rate_after_repair": round(fixed_cross_rate, 6),
        "pinball_loss": pb,
        "p10_p90_target_coverage": 0.80,
        "p10_p90_empirical_coverage": round(cov_80, 5),
        "p10_p90_mean_width": round(wid_80, 5),
        "p10_p95_empirical_coverage": round(cov_85, 5),
        "p10_p95_mean_width": round(wid_85, 5),
        "by_regime": by_regime,
    }


def _compute_feature_importance_and_shap(cfg, logger) -> dict[str, Any]:
    model_dir = cfg.root / "artifacts" / "models" / "lgbm_store_direct"
    h28_dir = cfg.root / "data" / "processed" / "m5_features" / "H28_train"

    gain_acc = np.zeros(len(FEATURE_COLS), dtype=np.float64)
    split_acc = np.zeros(len(FEATURE_COLS), dtype=np.float64)
    for sid in ALL_STORES:
        bst = lgb.Booster(model_file=str(model_dir / f"H28_{sid}.txt"))
        gain_acc += bst.feature_importance(importance_type="gain")
        split_acc += bst.feature_importance(importance_type="split")
    gain_acc /= len(ALL_STORES)
    split_acc /= len(ALL_STORES)
    top_idx = np.argsort(gain_acc)[::-1]
    feat_imp = [
        {
            "feature": FEATURE_COLS[i],
            "mean_gain": round(float(gain_acc[i]), 2),
            "mean_split": round(float(split_acc[i]), 2),
        }
        for i in top_idx[:25]
    ]

    # SHAP TreeExplainer on stratified sample from CA_1, TX_2, WI_2 (d_1886..d_1913)
    rng = np.random.default_rng(42)
    shap_abs_acc = np.zeros(len(FEATURE_COLS), dtype=np.float64)
    shap_rows_total = 0
    for sid in ("CA_1", "TX_2", "WI_2"):
        bst = lgb.Booster(model_file=str(model_dir / f"H28_{sid}.txt"))
        df = (
            pl.scan_parquet(h28_dir / f"store_id={sid}" / "features.parquet")
            .filter((pl.col("d_num") >= 1886) & (pl.col("d_num") <= 1913))
            .select(list(FEATURE_COLS))
            .collect()
        )
        take = min(500, df.height)
        idx = rng.choice(df.height, size=take, replace=False)
        X_s = df[idx.tolist()].to_numpy().astype(np.float32)
        explainer = shap.TreeExplainer(bst)
        sv = explainer.shap_values(X_s)
        shap_abs_acc += np.mean(np.abs(sv), axis=0) * take
        shap_rows_total += take
        del df, X_s, sv, explainer, bst
        gc.collect()

    shap_abs_mean = shap_abs_acc / max(shap_rows_total, 1)
    s_top = np.argsort(shap_abs_mean)[::-1]
    shap_summary = [
        {"feature": FEATURE_COLS[i], "mean_abs_shap": round(float(shap_abs_mean[i]), 5)}
        for i in s_top[:20]
    ]
    logger.info("Computed LightGBM gain importance (10 stores) & SHAP (%d sample rows across 3 states).", shap_rows_total)
    return {
        "gain_importance_top25": feat_imp,
        "shap_sample_rows": shap_rows_total,
        "shap_stores": ["CA_1", "TX_2", "WI_2"],
        "shap_disclosure": "SHAP values explain model attribution on sampled rows — NOT causal relationships.",
        "mean_abs_shap_top20": shap_summary,
    }


def _run_historical_replay_monitoring(cfg, logger, frozen_params: dict[str, Any], frozen_rounds: int) -> dict[str, Any]:
    """Replay H28 LightGBM strictly chronologically across Folds 1..4 on 3 representative stores (CA_1, TX_2, WI_2)."""
    replay_stores = ("CA_1", "TX_2", "WI_2")
    h28_dir = cfg.root / "data" / "processed" / "m5_features" / "H28_train"
    drift_cols = ("rmean_28", "price_at_origin", "zero_rate_28", "item_global_rmean_28_h")

    fold_metrics: list[dict[str, Any]] = []
    preds_by_fold: dict[str, np.ndarray] = {}
    feats_by_fold: dict[str, dict[str, np.ndarray]] = {}
    cov_by_fold: dict[str, float] = {}

    for fold in ROLLING_FOLDS:
        f_preds, f_trues = [], []
        f_qlo, f_qhi = [], []
        f_feats: dict[str, list[np.ndarray]] = {c: [] for c in drift_cols}

        for sid in replay_stores:
            pq_path = h28_dir / f"store_id={sid}" / "features.parquet"
            cols = ["d_num", "sales"] + list(FEATURE_COLS)
            df_tr = pl.scan_parquet(pq_path).filter(pl.col("d_num") <= fold.origin_d).select(cols).collect()
            df_va = pl.scan_parquet(pq_path).filter((pl.col("d_num") >= fold.val_start_d) & (pl.col("d_num") <= fold.val_end_d)).select(cols).collect()
            Xt = df_tr.select(list(FEATURE_COLS)).to_numpy().astype(np.float32)
            yt = df_tr["sales"].to_numpy().astype(np.float32)
            Xv = df_va.select(list(FEATURE_COLS)).to_numpy().astype(np.float32)
            yv = df_va["sales"].to_numpy().astype(np.float32)
            for c in drift_cols:
                f_feats[c].append(df_va[c].to_numpy().astype(np.float32))
            del df_tr, df_va

            dtr = lgb.Dataset(Xt, label=yt, feature_name=list(FEATURE_COLS), categorical_feature=CAT_IDX, free_raw_data=True)
            del Xt, yt
            gc.collect()
            bst = lgb.train({**frozen_params, "num_threads": 6}, dtr, num_boost_round=frozen_rounds)
            p_va = np.maximum(bst.predict(Xv), 0.0).astype(np.float32)
            f_preds.append(p_va)
            f_trues.append(yv)
            del bst, dtr

            # Lightweight recent quantile replay (last 600 days strictly <= origin_d) for coverage drift
            df_q = pl.scan_parquet(pq_path).filter((pl.col("d_num") >= fold.origin_d - 600) & (pl.col("d_num") <= fold.origin_d)).select(cols).collect()
            Xq = df_q.select(list(FEATURE_COLS)).to_numpy().astype(np.float32)
            yq = df_q["sales"].to_numpy().astype(np.float32)
            del df_q
            dq = lgb.Dataset(Xq, label=yq, feature_name=list(FEATURE_COLS), categorical_feature=CAT_IDX, free_raw_data=True)
            del Xq, yq
            gc.collect()
            qp_base = {
                "objective": "quantile", "learning_rate": 0.08, "num_leaves": 31,
                "min_data_in_leaf": 150, "max_bin": 63, "force_col_wise": True,
                "num_threads": 6, "seed": 42, "verbose": -1,
            }
            b10 = lgb.train({**qp_base, "alpha": 0.10}, dq, num_boost_round=100)
            b90 = lgb.train({**qp_base, "alpha": 0.90}, dq, num_boost_round=100)
            f_qlo.append(np.maximum(b10.predict(Xv), 0.0))
            f_qhi.append(np.maximum(b90.predict(Xv), 0.0))
            del b10, b90, dq, Xv
            gc.collect()

        yp = np.concatenate(f_preds)
        yt_all = np.concatenate(f_trues)
        qlo = np.concatenate(f_qlo)
        qhi = np.concatenate(f_qhi)
        qhi = np.maximum(qhi, qlo)
        pt = compute_point_metrics(yt_all, yp)
        fold_metrics.append({"fold": fold.name, "val_start_d": fold.val_start_d, "val_end_d": fold.val_end_d, **pt})
        preds_by_fold[fold.name] = yp
        feats_by_fold[fold.name] = {c: np.concatenate(v) for c, v in f_feats.items()}
        cov_by_fold[fold.name] = interval_coverage(yt_all, qlo, qhi)
        logger.info("Replay %s (CA_1/TX_2/WI_2) | WMAPE=%.4f RMSE=%.4f bias=%.4f P10-90 cov=%.3f",
                    fold.name, pt["wmape"], pt["rmse"], pt["bias"], cov_by_fold[fold.name])

    rep = build_historical_replay_monitoring(
        fold_metrics=fold_metrics,
        ref_preds=preds_by_fold["fold_1"],
        replay_preds_by_fold=preds_by_fold,
        ref_features=feats_by_fold["fold_1"],
        replay_features_by_fold=feats_by_fold,
        coverage_by_fold=cov_by_fold,
    )
    rep["scope"] = "3 representative stores (CA_1, TX_2, WI_2 — 9,147 series), H28 direct model across Folds 1..4"
    return rep


def main() -> int:
    cfg = load_data_config()
    logger = configure_logging()

    ab = json.loads((cfg.benchmarks_dir / "phase4b_ablations_and_arch.json").read_text(encoding="utf-8"))
    f4_full = json.loads((cfg.benchmarks_dir / "phase4b_full_10store_training.json").read_text(encoding="utf-8"))
    gru_rep = json.loads((cfg.benchmarks_dir / "phase4c_pytorch_gru.json").read_text(encoding="utf-8"))

    f4 = ROLLING_FOLDS[-1]
    origin_d = f4.origin_d  # 1885
    meta_df, sales_wide, price_wide, active_wide = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir,
        cfg.dataset.dim_items_parquet,
        cfg.dataset.dim_stores_parquet,
        max_d_num=TRAIN_END_D,
    )
    hist_s = sales_wide[:, :origin_d].astype(np.float64)
    hist_p = price_wide[:, origin_d - 28 : origin_d]
    hist_s28 = sales_wide[:, origin_d - 28 : origin_d]
    rev28 = np.sum(np.where(np.isfinite(hist_p), hist_s28 * hist_p, 0.0), axis=1).astype(np.float64)
    ev = M5HierarchicalEvaluator(meta_df, hist_s, rev28)
    regimes = compute_demand_regimes_origin(sales_wide[:, :origin_d], active_wide[:, :origin_d])

    y_true4 = sales_wide[:, f4.val_start_d - 1 : f4.val_end_d].astype(np.float64)
    lgb_pred4 = np.load(cfg.root / "artifacts" / "predictions" / "lgbm_direct_fold4_point.npy").astype(np.float64)
    q_raw4 = np.load(cfg.root / "artifacts" / "predictions" / "lgbm_h28_fold4_quantiles_raw.npy")

    # 1. Full Fold 4 leaderboard across ALL 30,490 series!
    leaderboard = []
    for bname in BASELINE_REGISTRY:
        bp = predict_baseline(bname, sales_wide[:, :origin_d], active_wide[:, :origin_d], 28).astype(np.float64)
        hr = ev.score(y_true4, bp)
        pt = compute_point_metrics(y_true4.ravel(), bp.ravel())
        leaderboard.append({"model": bname, "scope": "all_10_stores_30490", "wrmsse": hr["wrmsse"], **pt})

    hr_lgb = ev.score(y_true4, lgb_pred4)
    pt_lgb = compute_point_metrics(y_true4.ravel(), lgb_pred4.ravel())
    leaderboard.append({"model": "lgbm_store_direct_3bucket", "scope": "all_10_stores_30490", "wrmsse": hr_lgb["wrmsse"], **pt_lgb})
    leaderboard = sorted(leaderboard, key=lambda r: r["wrmsse"])

    # 2. Granular slices for Champion candidate on Fold 4
    s_totals = np.sum(sales_wide[:, :origin_d], axis=1)
    q_edges = np.quantile(s_totals, [0.25, 0.50, 0.75])
    vol_q = np.where(
        s_totals <= q_edges[0], "Q1_Low",
        np.where(s_totals <= q_edges[1], "Q2_MidLow",
                 np.where(s_totals <= q_edges[2], "Q3_MidHigh", "Q4_High")),
    )
    age_origin = np.sum(active_wide[:, :origin_d], axis=1)
    age_grp = np.where(age_origin < 7, "cold_start_lt7", np.where(age_origin < 56, "short_history_7_55", "mature_ge56"))

    # Per-series RMSE/MAE for best/worst 10
    per_s_mae = np.mean(np.abs(y_true4 - lgb_pred4), axis=1)
    per_s_rmse = np.sqrt(np.mean((y_true4 - lgb_pred4) ** 2, axis=1))
    order_rmse = np.argsort(per_s_rmse)

    def _series_info(idxs: np.ndarray) -> list[dict[str, Any]]:
        return [
            {
                "store_id": str(meta_df.iloc[i]["store_id"]),
                "item_id": str(meta_df.iloc[i]["item_id"]),
                "dept_id": str(meta_df.iloc[i]["dept_id"]),
                "regime": str(regimes[i]),
                "actual_28d_sum": round(float(np.sum(y_true4[i])), 2),
                "pred_28d_sum": round(float(np.sum(lgb_pred4[i])), 2),
                "mae": round(float(per_s_mae[i]), 4),
                "rmse": round(float(per_s_rmse[i]), 4),
            }
            for i in idxs
        ]

    # 3. Quantiles evaluation on Fold 4
    q_eval = _evaluate_quantiles(y_true4, q_raw4, regimes)

    # 4. Feature importance & SHAP
    explain = _compute_feature_importance_and_shap(cfg, logger)

    # 5. Historical replay monitoring across Folds 1..4
    replay = _run_historical_replay_monitoring(cfg, logger, ab["frozen_params"], int(ab["frozen_num_boost_round"]))

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "PRE-HOLDOUT EVALUATION (Fold 4: d_1886..d_1913; zero access to d_1914..d_1941)",
        "fold4_leaderboard_all10": leaderboard,
        "lgbm_fold4_hierarchical_12level": hr_lgb,
        "lgbm_fold4_horizons": {
            "h1_7": compute_point_metrics(y_true4[:, :7].ravel(), lgb_pred4[:, :7].ravel()),
            "h8_14": compute_point_metrics(y_true4[:, 7:14].ravel(), lgb_pred4[:, 7:14].ravel()),
            "h15_28": compute_point_metrics(y_true4[:, 14:28].ravel(), lgb_pred4[:, 14:28].ravel()),
            "cum_1_14": compute_point_metrics(y_true4[:, :14].ravel(), lgb_pred4[:, :14].ravel()),
            "cum_1_28": pt_lgb,
        },
        "lgbm_fold4_by_store": _group_metrics(y_true4, lgb_pred4, meta_df["store_id"].to_numpy()),
        "lgbm_fold4_by_state": _group_metrics(y_true4, lgb_pred4, meta_df["state_id"].to_numpy()),
        "lgbm_fold4_by_category": _group_metrics(y_true4, lgb_pred4, meta_df["cat_id"].to_numpy()),
        "lgbm_fold4_by_department": _group_metrics(y_true4, lgb_pred4, meta_df["dept_id"].to_numpy()),
        "lgbm_fold4_by_regime": _group_metrics(y_true4, lgb_pred4, regimes),
        "lgbm_fold4_by_age_at_origin": _group_metrics(y_true4, lgb_pred4, age_grp),
        "lgbm_fold4_by_volume_quartile": _group_metrics(y_true4, lgb_pred4, vol_q),
        "best_10_series_by_rmse": _series_info(order_rmse[:10]),
        "worst_10_series_by_rmse": _series_info(order_rmse[-10:][::-1]),
        "quantiles_fold4_h28": q_eval,
        "matched_600series_gru_comparison": gru_rep["matched_fold4_600series_comparison"],
        "explainability": explain,
        "historical_replay_monitoring": replay,
    }
    out_path = cfg.benchmarks_dir / "phase5_pre_holdout_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 6. Freeze champion manifest BEFORE Codex Review Gate 2 & final holdout scoring!
    model_dir = cfg.root / "artifacts" / "models" / "lgbm_store_direct"
    model_hashes = {
        p.name: sha256_file(p)
        for p in sorted(model_dir.glob("*.txt"))
    }
    frozen_manifest = {
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": current_git_commit(cfg.root),
        "champion_model": "lgbm_store_direct_3bucket",
        "strategy": "10 sequential store-specific LightGBM models x 3 direct buckets (H7/H14/H28) + H28 Quantile (P10/P50/P90/P95)",
        "frozen_params": ab["frozen_params"],
        "frozen_num_boost_round": ab["frozen_num_boost_round"],
        "feature_cols": list(FEATURE_COLS),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "horizon_routing": {"H7": "h=1..7 (shift=7)", "H14": "h=8..14 (shift=14)", "H28": "h=15..28 (shift=28)"},
        "quantile_repair": "clip_non_negative_then_sort_ascending",
        "unique_active_training_rows_d1_1913": f4_full["unique_active_training_rows_d1_1913"],
        "model_file_count": len(model_hashes),
        "model_sha256": model_hashes,
        "gru_checkpoint_sha256": sha256_file(cfg.root / "artifacts" / "models" / "gru_sample" / "gru_checkpoint.pt"),
        "gru_sample_indices_sha256": sha256_file(cfg.root / "artifacts" / "models" / "gru_sample" / "sample_indices.npy"),
        "gru_train_only_scales_sha256": sha256_file(cfg.root / "artifacts" / "models" / "gru_sample" / "train_only_scales.npy"),
        "holdout_status": "LOCKED_UNTOUCHED (d_1914..d_1941)",
    }
    m_path = cfg.manifests_dir / "frozen_champion_manifest.json"
    m_path.write_text(json.dumps(frozen_manifest, indent=2), encoding="utf-8")

    logger.info("Phase 5 pre-holdout evaluation complete & champion manifest FROZEN at %s", m_path)
    logger.info("Fold 4 WRMSSE leaderboard top 3:")
    for r in leaderboard[:3]:
        logger.info("  %-26s | WRMSSE=%.5f | WMAPE=%.4f | RMSE=%.4f", r["model"], r["wrmsse"], r["wmape"], r["rmse"])
    logger.info("Quantiles P10-P90 coverage=%.4f (target 0.80) | raw crossings=%.4f%% | width=%.4f",
                q_eval["p10_p90_empirical_coverage"], q_eval["raw_crossing_rate_before_repair"] * 100, q_eval["p10_p90_mean_width"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
