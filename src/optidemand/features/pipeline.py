"""Reusable, leak-free, vectorized Polars feature pipeline for OptiDemand.

All historical demand, intermittency, price, hierarchical, and lifecycle features
at target day `d_num` use ONLY observations at or before `origin_d = d_num - horizon_shift`.
Only deterministic calendar/event/SNAP attributes use target day `d_num`.
`is_pre_launch_first_sale` is NEVER read or used as a feature.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from optidemand.data.config import DataPipelineConfig
from optidemand.features.splits import assert_no_holdout_access
from optidemand.utils.resources import ResourceMonitor

logger = logging.getLogger("optidemand.features.pipeline")

# Deterministic fixed vocabularies from M5 domain metadata (prevents fold-dependent encoding drift)
CAT_VOCAB: tuple[str, ...] = ("FOODS", "HOBBIES", "HOUSEHOLD")
DEPT_VOCAB: tuple[str, ...] = (
    "FOODS_1",
    "FOODS_2",
    "FOODS_3",
    "HOBBIES_1",
    "HOBBIES_2",
    "HOUSEHOLD_1",
    "HOUSEHOLD_2",
)
STATE_VOCAB: tuple[str, ...] = ("CA", "TX", "WI")
EVENT_TYPE_VOCAB: tuple[str, ...] = ("None", "Sporting", "Cultural", "National", "Religious")
EVENT_NAME_VOCAB: tuple[str, ...] = (
    "None",
    "SuperBowl",
    "ValentinesDay",
    "PresidentsDay",
    "LentStart",
    "LentWeek2",
    "StPatricksDay",
    "Purim End",
    "OrthodoxEaster",
    "Pesach End",
    "Cinco De Mayo",
    "Mother's day",
    "MemorialDay",
    "NBAFinalsStart",
    "NBAFinalsEnd",
    "Father's day",
    "IndependenceDay",
    "Ramadan starts",
    "Eid al-Fitr",
    "LaborDay",
    "ColumbusDay",
    "Halloween",
    "EidAlAdha",
    "VeteransDay",
    "Thanksgiving",
    "Christmas",
    "Chanukah End",
    "NewYear",
    "OrthodoxChristmas",
    "MartinLutherKingDay",
    "Easter",
)

FEATURE_COLS: tuple[str, ...] = (
    # Static IDs (5)
    "store_idx",
    "item_idx",
    "dept_idx",
    "cat_idx",
    "state_idx",
    # Group A: Historical demand strictly <= d_num - H (20)
    "lag_h_0",
    "lag_h_1",
    "lag_h_7",
    "lag_h_14",
    "lag_h_28",
    "lag_h_56",
    "dow_rmean_4w",
    "rmean_7",
    "rmean_14",
    "rmean_28",
    "rmean_56",
    "rmed_28",
    "rstd_7",
    "rstd_28",
    "rmin_28",
    "rmax_28",
    "ewm_7",
    "ewm_28",
    "trend_7_28",
    "trend_28_56",
    # Group B: Causal intermittency strictly <= d_num - H (8)
    "days_since_last_sale",
    "consec_zeros_at_origin",
    "zero_rate_28",
    "zero_rate_expanding",
    "nonzero_mean_expanding",
    "nonzero_std_expanding",
    "causal_adi",
    "causal_cv2",
    # Group C: Known-future calendar/SNAP/event covariates at target d_num (13)
    "wday",
    "dow_sin",
    "dow_cos",
    "month",
    "month_sin",
    "month_cos",
    "quarter",
    "is_weekend",
    "dom",
    "is_event_day",
    "event_type_1_code",
    "event_name_1_code",
    "snap_active",
    # Group D: Price features strictly observed <= d_num - H (7)
    "price_at_origin",
    "price_avail_at_origin",
    "price_pct_chg_7d",
    "price_pct_chg_28d",
    "price_rel_exp_mean",
    "price_discount_flag",
    "days_since_price_chg",
    # Group E: Hierarchical causal demand strictly <= d_num - H (6)
    "store_rmean_7_h",
    "store_rmean_28_h",
    "state_rmean_28_h",
    "cat_store_rmean_28_h",
    "dept_store_rmean_28_h",
    "item_global_rmean_28_h",
    # Group F: Product lifecycle strictly <= d_num - H (4)
    "age_days_at_origin",
    "history_len_at_origin",
    "has_prior_sale_at_origin",
    "cold_start_group",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "store_idx",
    "item_idx",
    "dept_idx",
    "cat_idx",
    "state_idx",
    "event_type_1_code",
    "event_name_1_code",
)
META_COLS: tuple[str, ...] = ("d_num", "sales", "is_pre_launch_price")


def _vocab_map(vocab: tuple[str, ...]) -> dict[str, int]:
    return {k: i for i, k in enumerate(vocab)}


def _add_causal_hier_features(
    hier_df: pl.DataFrame,
    group_cols: list[str],
    raw_col: str,
    prefix: str,
    horizon_shift: int,
    windows: tuple[int, ...] = (28,),
) -> pl.DataFrame:
    """Shift raw daily hierarchy aggregate by `horizon_shift` and compute causal rolling means."""
    df = hier_df.sort(group_cols + ["d_num"])
    exprs: list[pl.Expr] = []
    shifted = pl.col(raw_col).shift(horizon_shift)
    for w in windows:
        if group_cols:
            exprs.append(
                shifted.rolling_mean(window_size=w, min_samples=1)
                .over(group_cols)
                .cast(pl.Float32)
                .alias(f"{prefix}_rmean_{w}_h")
            )
        else:
            exprs.append(
                shifted.rolling_mean(window_size=w, min_samples=1)
                .cast(pl.Float32)
                .alias(f"{prefix}_rmean_{w}_h")
            )
    return df.with_columns(exprs).select(group_cols + ["d_num"] + [f"{prefix}_rmean_{w}_h" for w in windows])


def compute_features_for_store(
    sales_df: pl.DataFrame,
    calendar_df: pl.DataFrame,
    items_df: pl.DataFrame,
    stores_df: pl.DataFrame,
    hier_tables: dict[str, pl.DataFrame],
    horizon_shift: int,
    active_target_only: bool = False,
) -> pl.DataFrame:
    """Compute all leak-free features for one store panel in Polars.

    Parameters
    ----------
    sales_df:
        Must contain columns: `d_num`, `item_idx`, `store_idx`, `sales`, `sell_price`,
        `is_pre_launch_price`, `snap_active` (NO `is_pre_launch_first_sale` required or read).
    horizon_shift:
        Minimum gap between target day `d_num` and latest allowed observed day `origin_d = d_num - horizon_shift`.
    active_target_only:
        If True, filters output rows to `~is_pre_launch_price` AFTER computing causal features.
    """
    if horizon_shift < 1:
        raise ValueError(f"horizon_shift must be >= 1, got {horizon_shift}")

    cat_map = _vocab_map(CAT_VOCAB)
    dept_map = _vocab_map(DEPT_VOCAB)
    state_map = _vocab_map(STATE_VOCAB)
    etype_map = _vocab_map(EVENT_TYPE_VOCAB)
    ename_map = _vocab_map(EVENT_NAME_VOCAB)

    # Prepare deterministic dimension tables
    cal_feat = calendar_df.select(
        [
            pl.col("d_num").cast(pl.Int16),
            pl.col("wday").cast(pl.Int8),
            (2.0 * np.pi * (pl.col("wday").cast(pl.Float32) - 1.0) / 7.0).sin().cast(pl.Float32).alias("dow_sin"),
            (2.0 * np.pi * (pl.col("wday").cast(pl.Float32) - 1.0) / 7.0).cos().cast(pl.Float32).alias("dow_cos"),
            pl.col("month").cast(pl.Int8),
            (2.0 * np.pi * (pl.col("month").cast(pl.Float32) - 1.0) / 12.0).sin().cast(pl.Float32).alias("month_sin"),
            (2.0 * np.pi * (pl.col("month").cast(pl.Float32) - 1.0) / 12.0).cos().cast(pl.Float32).alias("month_cos"),
            (((pl.col("month").cast(pl.Int8) - 1) // 3) + 1).cast(pl.Int8).alias("quarter"),
            pl.col("is_weekend").cast(pl.Int8),
            pl.col("date").cast(pl.Date).dt.day().cast(pl.Int8).alias("dom"),
            pl.col("is_event_day").cast(pl.Int8),
            pl.col("event_type_1").fill_null("None").replace_strict(etype_map, default=0).cast(pl.Int8).alias("event_type_1_code"),
            pl.col("event_name_1").fill_null("None").replace_strict(ename_map, default=0).cast(pl.Int8).alias("event_name_1_code"),
        ]
    )

    items_feat = items_df.select(
        [
            pl.col("item_idx").cast(pl.Int16),
            pl.col("dept_id").replace_strict(dept_map, default=0).cast(pl.Int8).alias("dept_idx"),
            pl.col("cat_id").replace_strict(cat_map, default=0).cast(pl.Int8).alias("cat_idx"),
            pl.col("dept_id"),
            pl.col("cat_id"),
        ]
    )

    stores_feat = stores_df.select(
        [
            pl.col("store_idx").cast(pl.Int8),
            pl.col("state_id").replace_strict(state_map, default=0).cast(pl.Int8).alias("state_idx"),
            pl.col("state_id"),
        ]
    )

    # Strict sort ensures shift/rolling/ewm/cum operate strictly chronologically per series
    df = (
        sales_df.select(
            [
                pl.col("d_num").cast(pl.Int16),
                pl.col("item_idx").cast(pl.Int16),
                pl.col("store_idx").cast(pl.Int8),
                pl.col("sales").cast(pl.Float32),
                pl.col("sell_price").cast(pl.Float32),
                pl.col("is_pre_launch_price").cast(pl.Boolean),
                pl.col("snap_active").cast(pl.Int8),
            ]
        )
        .sort(["store_idx", "item_idx", "d_num"])
    )

    # Enforce regular contiguous daily panel per series (positional shifts require step == 1 and zero dups)
    bad_panel = (
        df.select(
            (pl.col("d_num") - pl.col("d_num").shift(1).over(["store_idx", "item_idx"])).alias("_dd")
        )
        .filter(pl.col("_dd").is_not_null() & (pl.col("_dd") != 1))
        .height
    )
    if bad_panel > 0:
        raise ValueError(
            f"Irregular panel detected ({bad_panel} duplicate or missing-day step(s) in d_num). "
            "Positional shifts require contiguous daily observations per (store_idx, item_idx)."
        )

    # 1. Compute all causal per-series quantities BEFORE shifting by `horizon_shift`.
    #    Every quantity in `_s0` at day `t` depends ONLY on observations in [1, t].
    #    Masking pre-launch days to NULL prevents pre-launch zeros from corrupting active stats!
    active_f = ~pl.col("is_pre_launch_price")
    grp = ["store_idx", "item_idx"]

    df = df.with_columns(
        [
            pl.when(active_f).then(pl.col("sales")).otherwise(None).cast(pl.Float32).alias("_act_s"),
            pl.when(active_f).then((pl.col("sales") == 0).cast(pl.Float32)).otherwise(None).alias("_act_z"),
            pl.when(active_f & (pl.col("sales") > 0)).then(pl.col("sales")).otherwise(None).cast(pl.Float32).alias("_act_nz"),
            pl.when(active_f).then(pl.col("d_num").cast(pl.Float32)).otherwise(None).alias("_act_d"),
            pl.when(active_f & (pl.col("sales") > 0)).then(pl.col("d_num").cast(pl.Int32)).otherwise(None).alias("_nz_d"),
            pl.when(active_f).then(pl.col("sell_price")).otherwise(None).cast(pl.Float32).alias("_act_p"),
        ]
    )

    # Price change day tracker (strictly causal: compares t vs t-1 inside active prices)
    df = df.with_columns(
        pl.when(
            pl.col("_act_p").is_not_null()
            & (pl.col("_act_p") != pl.col("_act_p").shift(1).over(grp)).fill_null(True)
        )
        .then(pl.col("d_num").cast(pl.Int32))
        .otherwise(None)
        .alias("_pchg_d")
    )

    # Consecutive zero-sales run length ending at day t (strictly causal!)
    # Using cumsum of non-zero/pre-launch break flags inside active days:
    df = df.with_columns(
        pl.when(active_f & (pl.col("sales") == 0)).then(pl.lit(1, dtype=pl.Int32)).otherwise(pl.lit(0, dtype=pl.Int32)).alias("_is_az"),
        pl.when(~(active_f & (pl.col("sales") == 0))).then(pl.lit(1, dtype=pl.Int32)).otherwise(pl.lit(0, dtype=pl.Int32)).alias("_break_az"),
    )
    df = df.with_columns(pl.col("_break_az").cum_sum().over(grp).alias("_az_grp"))
    df = df.with_columns(pl.col("_is_az").cum_sum().over(grp + ["_az_grp"]).cast(pl.Float32).alias("_cz_0"))

    # Expanding active stats at day t (strictly causal: sums/counts only over [1, t]!)
    df = df.with_columns(
        [
            pl.col("_act_s").is_not_null().cast(pl.Int32).cum_sum().over(grp).alias("_hist_len_0"),
            pl.col("_act_z").fill_null(0.0).cum_sum().over(grp).alias("_z_sum_0"),
            pl.col("_act_nz").is_not_null().cast(pl.Int32).cum_sum().over(grp).alias("_nz_cnt_0"),
            pl.col("_act_nz").fill_null(0.0).cast(pl.Float64).cum_sum().over(grp).alias("_nz_sum_0"),
            pl.col("_act_nz").pow(2).fill_null(0.0).cast(pl.Float64).cum_sum().over(grp).alias("_nz_sq_0"),
            pl.col("_nz_d").forward_fill().over(grp).alias("_last_nz_d_0"),
            pl.col("_pchg_d").forward_fill().over(grp).alias("_last_pchg_d_0"),
            pl.col("_act_d").cum_min().over(grp).alias("_first_price_d_0"),
            pl.col("_act_p").fill_null(0.0).cast(pl.Float64).cum_sum().over(grp).alias("_p_sum_0"),
            pl.col("_act_p").is_not_null().cast(pl.Int32).cum_sum().over(grp).alias("_p_cnt_0"),
            pl.col("_act_p").cum_max().over(grp).alias("_p_max_0"),
        ]
    )

    # Compute derived causal features AS OF day t, then shift EVERYTHING by `horizon_shift`!
    df = df.with_columns(
        [
            pl.when(pl.col("_hist_len_0") > 0)
            .then((pl.col("_z_sum_0") / pl.col("_hist_len_0")).cast(pl.Float32))
            .otherwise(None)
            .alias("_zrate_exp_0"),
            pl.when(pl.col("_nz_cnt_0") > 0)
            .then((pl.col("_nz_sum_0") / pl.col("_nz_cnt_0")).cast(pl.Float32))
            .otherwise(None)
            .alias("_nz_mean_0"),
            pl.when(pl.col("_nz_cnt_0") > 1)
            .then(
                (
                    (
                        pl.col("_nz_sq_0")
                        - (pl.col("_nz_sum_0").pow(2) / pl.col("_nz_cnt_0"))
                    ).clip(lower_bound=0.0)
                    / (pl.col("_nz_cnt_0") - 1)
                )
                .sqrt()
                .cast(pl.Float32)
            )
            .otherwise(None)
            .alias("_nz_std_0"),
            pl.when(pl.col("_last_nz_d_0").is_not_null())
            .then((pl.col("d_num").cast(pl.Int32) - pl.col("_last_nz_d_0")).cast(pl.Float32))
            .otherwise(None)
            .alias("_dsls_0"),
            pl.when(pl.col("_last_pchg_d_0").is_not_null())
            .then((pl.col("d_num").cast(pl.Int32) - pl.col("_last_pchg_d_0")).cast(pl.Float32))
            .otherwise(None)
            .alias("_dspc_0"),
            pl.when(pl.col("_p_cnt_0") > 0)
            .then((pl.col("_p_sum_0") / pl.col("_p_cnt_0")).cast(pl.Float32))
            .otherwise(None)
            .alias("_p_mean_0"),
            pl.when(pl.col("_first_price_d_0").is_not_null())
            .then((pl.col("d_num").cast(pl.Float32) - pl.col("_first_price_d_0") + 1.0).clip(lower_bound=0.0))
            .otherwise(pl.lit(0.0, dtype=pl.Float32))
            .alias("_age_0"),
        ]
    )

    df = df.with_columns(
        [
            pl.when((pl.col("_nz_cnt_0") > 0) & (pl.col("_hist_len_0") > 0))
            .then(pl.col("_hist_len_0").cast(pl.Float32) / pl.col("_nz_cnt_0").cast(pl.Float32))
            .otherwise(None)
            .alias("_adi_0"),
            pl.when((pl.col("_nz_mean_0") > 0) & pl.col("_nz_std_0").is_not_null())
            .then((pl.col("_nz_std_0") / pl.col("_nz_mean_0")).pow(2).cast(pl.Float32))
            .otherwise(None)
            .alias("_cv2_0"),
        ]
    )

    # 2. Shift ALL demand/intermittency/price/lifecycle stats by `horizon_shift` (`origin_d = d_num - H`)
    h = horizon_shift
    s_h = pl.col("_act_s").shift(h).over(grp)
    p_h = pl.col("_act_p").shift(h).over(grp)
    p_h7 = pl.col("_act_p").shift(h + 7).over(grp)
    p_h28 = pl.col("_act_p").shift(h + 28).over(grp)
    p_mean_h = pl.col("_p_mean_0").shift(h).over(grp)
    p_max_h = pl.col("_p_max_0").shift(h).over(grp)

    df = df.with_columns(
        [
            # Lags relative to origin_d = d_num - H
            s_h.alias("lag_h_0"),
            pl.col("_act_s").shift(h + 1).over(grp).alias("lag_h_1"),
            pl.col("_act_s").shift(h + 7).over(grp).alias("lag_h_7"),
            pl.col("_act_s").shift(h + 14).over(grp).alias("lag_h_14"),
            pl.col("_act_s").shift(h + 28).over(grp).alias("lag_h_28"),
            pl.col("_act_s").shift(h + 56).over(grp).alias("lag_h_56"),
            # Same-weekday trailing 4-week average
            pl.mean_horizontal(
                s_h,
                pl.col("_act_s").shift(h + 7).over(grp),
                pl.col("_act_s").shift(h + 14).over(grp),
                pl.col("_act_s").shift(h + 21).over(grp),
            )
            .cast(pl.Float32)
            .alias("dow_rmean_4w"),
            # Rolling stats strictly on shifted series `_act_s.shift(H)`
            s_h.rolling_mean(7, min_samples=1).over(grp).cast(pl.Float32).alias("rmean_7"),
            s_h.rolling_mean(14, min_samples=1).over(grp).cast(pl.Float32).alias("rmean_14"),
            s_h.rolling_mean(28, min_samples=1).over(grp).cast(pl.Float32).alias("rmean_28"),
            s_h.rolling_mean(56, min_samples=1).over(grp).cast(pl.Float32).alias("rmean_56"),
            s_h.rolling_median(28, min_samples=1).over(grp).cast(pl.Float32).alias("rmed_28"),
            s_h.rolling_std(7, min_samples=2).over(grp).cast(pl.Float32).alias("rstd_7"),
            s_h.rolling_std(28, min_samples=2).over(grp).cast(pl.Float32).alias("rstd_28"),
            s_h.rolling_min(28, min_samples=1).over(grp).cast(pl.Float32).alias("rmin_28"),
            s_h.rolling_max(28, min_samples=1).over(grp).cast(pl.Float32).alias("rmax_28"),
            s_h.ewm_mean(span=7, adjust=False, min_samples=1).over(grp).cast(pl.Float32).alias("ewm_7"),
            s_h.ewm_mean(span=28, adjust=False, min_samples=1).over(grp).cast(pl.Float32).alias("ewm_28"),
            # Intermittency shifted by H
            pl.col("_dsls_0").shift(h).over(grp).alias("days_since_last_sale"),
            pl.col("_cz_0").shift(h).over(grp).fill_null(0.0).cast(pl.Float32).alias("consec_zeros_at_origin"),
            pl.col("_act_z").shift(h).rolling_mean(28, min_samples=1).over(grp).cast(pl.Float32).alias("zero_rate_28"),
            pl.col("_zrate_exp_0").shift(h).over(grp).alias("zero_rate_expanding"),
            pl.col("_nz_mean_0").shift(h).over(grp).alias("nonzero_mean_expanding"),
            pl.col("_nz_std_0").shift(h).over(grp).alias("nonzero_std_expanding"),
            pl.col("_adi_0").shift(h).over(grp).alias("causal_adi"),
            pl.col("_cv2_0").shift(h).over(grp).alias("causal_cv2"),
            # Price shifted by H
            p_h.alias("price_at_origin"),
            p_h.is_not_null().cast(pl.Int8).alias("price_avail_at_origin"),
            pl.when(p_h7 > 0).then((p_h - p_h7) / p_h7).otherwise(None).cast(pl.Float32).alias("price_pct_chg_7d"),
            pl.when(p_h28 > 0).then((p_h - p_h28) / p_h28).otherwise(None).cast(pl.Float32).alias("price_pct_chg_28d"),
            pl.when(p_mean_h > 0).then((p_h / p_mean_h) - 1.0).otherwise(None).cast(pl.Float32).alias("price_rel_exp_mean"),
            pl.when(p_max_h > 0).then((p_h < (0.95 * p_max_h)).cast(pl.Int8)).otherwise(pl.lit(0, dtype=pl.Int8)).alias("price_discount_flag"),
            pl.col("_dspc_0").shift(h).over(grp).alias("days_since_price_chg"),
            # Lifecycle strictly at origin_d = d_num - H (NO peeking at future launch!)
            pl.col("_age_0").shift(h).over(grp).fill_null(0.0).cast(pl.Float32).alias("age_days_at_origin"),
            pl.col("_hist_len_0").shift(h).over(grp).fill_null(0).cast(pl.Int16).alias("history_len_at_origin"),
            (pl.col("_nz_cnt_0").shift(h).over(grp).fill_null(0) > 0).cast(pl.Int8).alias("has_prior_sale_at_origin"),
        ]
    )

    df = df.with_columns(
        [
            (pl.col("rmean_7") - pl.col("rmean_28")).cast(pl.Float32).alias("trend_7_28"),
            (pl.col("rmean_28") - pl.col("rmean_56")).cast(pl.Float32).alias("trend_28_56"),
            pl.when(pl.col("history_len_at_origin") < 7)
            .then(pl.lit(0, dtype=pl.Int8))
            .when(pl.col("history_len_at_origin") < 56)
            .then(pl.lit(1, dtype=pl.Int8))
            .otherwise(pl.lit(2, dtype=pl.Int8))
            .alias("cold_start_group"),
        ]
    )

    # Drop temporary scratch columns before joins to stay memory-light!
    keep_cols = (
        ["d_num", "item_idx", "store_idx", "sales", "is_pre_launch_price", "snap_active"]
        + [c for c in FEATURE_COLS if c not in (
            "store_idx", "item_idx", "dept_idx", "cat_idx", "state_idx",
            "wday", "dow_sin", "dow_cos", "month", "month_sin", "month_cos",
            "quarter", "is_weekend", "dom", "is_event_day",
            "event_type_1_code", "event_name_1_code", "snap_active",
            "store_rmean_7_h", "store_rmean_28_h", "state_rmean_28_h",
            "cat_store_rmean_28_h", "dept_store_rmean_28_h", "item_global_rmean_28_h",
        )]
    )
    df = df.select(keep_cols)

    # Join static metadata & deterministic calendar
    df = (
        df.join(items_feat, on="item_idx", how="left")
        .join(stores_feat, on="store_idx", how="left")
        .join(cal_feat, on="d_num", how="left")
    )

    # Join causal shifted hierarchical rolling means (strictly <= d_num - H!)
    h_store = _add_causal_hier_features(hier_tables["store"], ["store_idx"], "store_daily_mean", "store", h, (7, 28))
    h_state = _add_causal_hier_features(hier_tables["state"], ["state_id"], "state_daily_mean", "state", h, (28,))
    h_cat = _add_causal_hier_features(hier_tables["store_cat"], ["store_idx", "cat_id"], "cat_store_daily_mean", "cat_store", h, (28,))
    h_dept = _add_causal_hier_features(hier_tables["store_dept"], ["store_idx", "dept_id"], "dept_store_daily_mean", "dept_store", h, (28,))
    h_item = _add_causal_hier_features(hier_tables["item"], ["item_idx"], "item_global_daily_mean", "item_global", h, (28,))

    df = (
        df.join(h_store, on=["store_idx", "d_num"], how="left")
        .join(h_state, on=["state_id", "d_num"], how="left")
        .join(h_cat, on=["store_idx", "cat_id", "d_num"], how="left")
        .join(h_dept, on=["store_idx", "dept_id", "d_num"], how="left")
        .join(h_item, on=["item_idx", "d_num"], how="left")
    )

    if active_target_only:
        df = df.filter(~pl.col("is_pre_launch_price"))

    out_cols = list(META_COLS) + list(FEATURE_COLS)
    return df.select(out_cols).with_columns(pl.col("sales").cast(pl.Float32))


def build_features_to_parquet(
    cfg: DataPipelineConfig,
    store_ids: list[str],
    horizon_shift: int,
    max_d_num: int,
    hier_dir: Path,
    output_dir: Path,
    active_target_only: bool = True,
    allow_holdout: bool = False,
    item_chunk_size: int = 1024,
) -> dict[str, Any]:
    """Sequentially materialize compact per-store feature shards (ZSTD Parquet) with item-chunked RSS control."""
    import gc

    assert_no_holdout_access(max_d_num, allow_holdout=allow_holdout)
    output_dir.mkdir(parents=True, exist_ok=True)

    cal_df = pl.read_parquet(cfg.dataset.dim_calendar_parquet)
    items_df = pl.read_parquet(cfg.dataset.dim_items_parquet)
    stores_df = pl.read_parquet(cfg.dataset.dim_stores_parquet)
    hier_tables = {
        "store": pl.read_parquet(hier_dir / "hier_store_daily.parquet"),
        "state": pl.read_parquet(hier_dir / "hier_state_daily.parquet"),
        "store_cat": pl.read_parquet(hier_dir / "hier_store_cat_daily.parquet"),
        "store_dept": pl.read_parquet(hier_dir / "hier_store_dept_daily.parquet"),
        "item": pl.read_parquet(hier_dir / "hier_item_daily.parquet"),
    }

    all_item_ids = sorted(items_df["item_idx"].to_list())
    item_chunks = [
        all_item_ids[i : i + item_chunk_size]
        for i in range(0, len(all_item_ids), item_chunk_size)
    ]

    store_reports: list[dict[str, Any]] = []
    for sid in store_ids:
        dst = output_dir / f"store_id={sid}" / "features.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".parquet.tmp")
        chunk_dir = output_dir / f"_tmp_chunks_{sid}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk_files: list[Path] = []
        total_rows = 0
        with ResourceMonitor(f"features_H{horizon_shift}_{sid}", sample_interval_sec=0.25) as mon:
            sales_pq = cfg.dataset.sales_parquet_dir / f"store_id={sid}" / "data.parquet"
            for ci, id_chunk in enumerate(item_chunks):
                sales_df = (
                    pl.scan_parquet(sales_pq)
                    .filter((pl.col("d_num") <= max_d_num) & pl.col("item_idx").is_in(id_chunk))
                    .select(
                        [
                            "d_num",
                            "item_idx",
                            "store_idx",
                            "sales",
                            "sell_price",
                            "is_pre_launch_price",
                            "snap_active",
                        ]
                    )
                    .collect()
                )
                feat_df = compute_features_for_store(
                    sales_df=sales_df,
                    calendar_df=cal_df,
                    items_df=items_df,
                    stores_df=stores_df,
                    hier_tables=hier_tables,
                    horizon_shift=horizon_shift,
                    active_target_only=active_target_only,
                )
                cpath = chunk_dir / f"chunk_{ci:02d}.parquet"
                feat_df.write_parquet(cpath, compression="zstd", compression_level=3, row_group_size=131072)
                chunk_files.append(cpath)
                total_rows += feat_df.height
                del sales_df, feat_df
                gc.collect()

            # Combine chunk parquets sequentially via PyArrow (zero full Polars concat peak!)
            import pyarrow.parquet as pq

            first_tbl = pq.read_table(chunk_files[0])
            writer = pq.ParquetWriter(tmp, first_tbl.schema, compression="zstd", compression_level=3)
            writer.write_table(first_tbl, row_group_size=131072)
            del first_tbl
            for cpath in chunk_files[1:]:
                tbl = pq.read_table(cpath)
                writer.write_table(tbl, row_group_size=131072)
                del tbl
            writer.close()

            import shutil

            shutil.rmtree(chunk_dir, ignore_errors=True)
            os.replace(tmp, dst)
            nbytes = dst.stat().st_size
            gc.collect()
            mon.set_work_counts(processed_rows=total_rows, output_bytes=nbytes)

        store_reports.append(
            {
                "store_id": sid,
                "rows": total_rows,
                "bytes": nbytes,
                "mb": round(nbytes / (1024**2), 2),
                "resource_metrics": mon.metrics.to_dict(),
            }
        )
        logger.info(
            "Built H%d features for %s: %d rows, %.2f MB, %.2fs, peak RSS %.1f MB",
            horizon_shift,
            sid,
            total_rows,
            nbytes / (1024**2),
            mon.metrics.duration_sec,
            mon.metrics.process_rss_peak_mb,
        )

    return {
        "horizon_shift": horizon_shift,
        "max_d_num": max_d_num,
        "active_target_only": active_target_only,
        "feature_count": len(FEATURE_COLS),
        "stores": store_reports,
        "total_rows": sum(r["rows"] for r in store_reports),
        "total_mb": round(sum(r["mb"] for r in store_reports), 2),
    }
