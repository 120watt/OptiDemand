"""Phase 4C: Bounded CPU-safe PyTorch GRU multi-horizon experiment (stratified 600-series sample)."""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl

from optidemand.data.config import load_data_config
from optidemand.evaluation.metrics import (
    compute_demand_regimes_origin,
    compute_point_metrics,
    load_store_meta_and_wide,
)
from optidemand.evaluation.registry import ExperimentRecord, ExperimentRegistry, current_git_commit
from optidemand.features.splits import ROLLING_FOLDS, TRAIN_END_D
from optidemand.forecasting.dl_gru import GruConfig, train_and_evaluate_gru_experiment
from optidemand.utils.logging_config import configure_logging


def select_stratified_series(
    meta_df,
    sales_wide: np.ndarray,
    active_wide: np.ndarray,
    origin_d: int,
    per_store: int = 60,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Select stratified sample across all 10 stores & train-only Syntetos-Boylan demand regimes."""
    rng = np.random.default_rng(seed)
    regimes = compute_demand_regimes_origin(sales_wide[:, :origin_d], active_wide[:, :origin_d])
    picked: list[int] = []
    for sid in sorted(meta_df["store_id"].unique()):
        st_idx = np.flatnonzero((meta_df["store_id"] == sid).to_numpy())
        # Proportional draw by regime inside each store (min 1 per present regime)
        st_reg = regimes[st_idx]
        uniq, cnts = np.unique(st_reg, return_counts=True)
        alloc = np.maximum(1, np.round(per_store * cnts / cnts.sum()).astype(int))
        # Adjust exact sum to `per_store`
        while alloc.sum() > per_store:
            alloc[np.argmax(alloc)] -= 1
        while alloc.sum() < per_store:
            alloc[np.argmax(cnts)] += 1
        for reg_name, k in zip(uniq, alloc, strict=True):
            pool = st_idx[st_reg == reg_name]
            k = min(int(k), len(pool))
            chosen = rng.choice(pool, size=k, replace=False)
            picked.extend(int(x) for x in chosen)
    picked_arr = np.array(sorted(picked), dtype=np.int32)
    return picked_arr, regimes[picked_arr]


def main() -> int:
    cfg = load_data_config()
    logger = configure_logging()
    reg = ExperimentRegistry(cfg.root / "artifacts" / "experiments" / "registry.jsonl")
    git_sha = current_git_commit(cfg.root)

    f4 = ROLLING_FOLDS[-1]
    origin_d = f4.origin_d  # 1885 (strictly pre-Fold-4 & pre-holdout!)

    meta_df, sales_wide, _, active_wide = load_store_meta_and_wide(
        cfg.dataset.sales_parquet_dir,
        cfg.dataset.dim_items_parquet,
        cfg.dataset.dim_stores_parquet,
        max_d_num=TRAIN_END_D,
    )
    sample_idx, sample_regimes = select_stratified_series(
        meta_df, sales_wide, active_wide, origin_d=origin_d, per_store=60, seed=42
    )

    # Load deterministic calendar covariates (d_1..d_1913)
    cal = (
        pl.read_parquet(cfg.dataset.dim_calendar_parquet)
        .filter(pl.col("d_num") <= TRAIN_END_D)
        .sort("d_num")
    )
    wday = cal["wday"].to_numpy().astype(np.float32) - 1.0
    month = cal["month"].to_numpy().astype(np.float32) - 1.0
    cal_covs = np.stack(
        [
            np.sin(2.0 * np.pi * wday / 7.0),
            np.cos(2.0 * np.pi * wday / 7.0),
            np.sin(2.0 * np.pi * month / 12.0),
            np.cos(2.0 * np.pi * month / 12.0),
        ],
        axis=1,
    ).astype(np.float32)

    snap_ca = cal["snap_CA"].to_numpy().astype(np.float32)
    snap_tx = cal["snap_TX"].to_numpy().astype(np.float32)
    snap_wi = cal["snap_WI"].to_numpy().astype(np.float32)
    snap_map = {"CA": snap_ca, "TX": snap_tx, "WI": snap_wi}
    snap_covs = np.stack(
        [snap_map[str(meta_df.iloc[i]["state_id"])] for i in sample_idx],
        axis=0,
    ).astype(np.float32)

    sales_sub = sales_wide[sample_idx].copy()
    active_sub = active_wide[sample_idx].copy()
    del sales_wide, active_wide

    gru_dir = cfg.root / "artifacts" / "models" / "gru_sample"
    gru_dir.mkdir(parents=True, exist_ok=True)
    np.save(gru_dir / "sample_indices.npy", sample_idx)
    np.save(gru_dir / "sample_regimes.npy", sample_regimes)

    gru_cfg = GruConfig(
        input_size=6,
        hidden_size=64,
        num_layers=2,
        dropout=0.15,
        lookback=56,
        horizon=28,
        lr=1.5e-3,
        batch_size=256,
        max_epochs=10,
        patience=3,
        seed=42,
    )
    logger.info("Training PyTorch GRU on %d stratified series (ALL 10 stores, train<=d_%d)...", len(sample_idx), origin_d)
    out = train_and_evaluate_gru_experiment(
        sales_full_sample=sales_sub,
        active_mask_sample=active_sub,
        cal_covs=cal_covs,
        snap_covs=snap_covs,
        train_end_idx=origin_d,  # strict train-only scaling <= 1885
        val_origin_idx=origin_d - 1,  # 0-based index of d_1885 -> predicts [1886..1913]
        cfg=gru_cfg,
        artifact_dir=gru_dir,
        stride=21,
        eval_origins_before_val=3,
    )
    preds_f4 = out["preds"]
    y_true_f4 = sales_sub[:, f4.val_start_d - 1 : f4.val_end_d]
    np.save(cfg.root / "artifacts" / "predictions" / "gru_sample_fold4.npy", preds_f4.astype(np.float32))
    np.save(gru_dir / "train_only_scales.npy", out["scales"].astype(np.float32))

    gru_pt = compute_point_metrics(y_true_f4.ravel(), preds_f4.ravel())
    # Matched comparison against baselines & LightGBM direct Fold 4 on the EXACT same 600 series!
    lgbm_f4_path = cfg.root / "artifacts" / "predictions" / "lgbm_direct_fold4_point.npy"
    matched_comp = {"pytorch_gru_600": gru_pt}
    if lgbm_f4_path.exists():
        lgb_sub = np.load(lgbm_f4_path)[sample_idx]
        matched_comp["lgbm_direct_3bucket_600"] = compute_point_metrics(y_true_f4.ravel(), lgb_sub.ravel())

    from optidemand.forecasting.baselines import predict_baseline

    for bname in ("seasonal_naive_7", "tsb_intermittent", "moving_average_28"):
        bp = predict_baseline(bname, sales_sub[:, :origin_d], active_sub[:, :origin_d], horizon=28)
        matched_comp[f"{bname}_600"] = compute_point_metrics(y_true_f4.ravel(), bp.ravel())

    # Save exact stratified breakdown
    uniq, cnts = np.unique(sample_regimes, return_counts=True)
    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope_disclosure": (
            f"Bounded representative CPU experiment: {len(sample_idx)} stratified series "
            f"(60 per store across all 10 stores), NOT all 30,490 series / 59M rows. "
            "Compared strictly on identical 600-series x 28-day Fold 4 evaluation rows (16,800 obs)."
        ),
        "sample_regime_counts": {str(u): int(c) for u, c in zip(uniq, cnts, strict=True)},
        "gru_training_summary": out["summary"],
        "matched_fold4_600series_comparison": matched_comp,
    }
    out_path = cfg.benchmarks_dir / "phase4c_pytorch_gru.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    reg.log(
        ExperimentRecord(
            experiment_id="phase4c_pytorch_gru_600sample",
            phase="4C",
            model_name="pytorch_gru_2layer_cpu",
            strategy="direct_multi_horizon_28_lazy_sequences",
            objective="L1Loss_unit_space",
            horizon_scope="1..28",
            dataset_scope="stratified_600_series_all10_stores_SUBSET",
            dataset_checksum="0349BA38A2EF",
            git_commit=git_sha,
            random_seed=42,
            feature_count=6,
            training_rows=out["summary"]["train_sequence_windows"],
            validation_rows=len(sample_idx) * 28,
            training_duration_sec=out["summary"]["resource_metrics"]["duration_sec"],
            peak_rss_mb=out["summary"]["resource_metrics"]["process_rss_peak_mb"],
            artifact_path="artifacts/models/gru_sample/gru_checkpoint.pt",
            artifact_size_mb=out["summary"]["checkpoint_mb"],
            metrics=gru_pt,
            params=out["summary"]["config"],
            notes="Bounded CPU DL subset experiment (600 series, NOT full 59M rows).",
        )
    )
    logger.info("Phase 4C GRU matched 600-series Fold 4 results:")
    for k, m in matched_comp.items():
        logger.info("  %-26s | WMAPE=%.4f | RMSE=%.4f | MAE=%.4f | bias=%.4f", k, m["wmape"], m["rmse"], m["mae"], m["bias"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
