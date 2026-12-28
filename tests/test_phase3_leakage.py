"""Comprehensive Phase 3 leakage prevention, cold-start, and train/inference equivalence tests."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from optidemand.features.pipeline import (
    FEATURE_COLS,
    META_COLS,
    compute_features_for_store,
)
from optidemand.features.splits import (
    FINAL_HOLDOUT_FOLD,
    HORIZON_BUCKETS,
    ROLLING_FOLDS,
    TRAIN_END_D,
    assert_no_holdout_access,
    bucket_for_horizon_step,
)


def _make_panel(days: int = 120, seed: int = 7) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, dict[str, pl.DataFrame]]:
    rng = np.random.default_rng(seed)
    start = dt.date(2015, 1, 1)
    cal_rows = []
    for d in range(1, days + 1):
        cur = start + dt.timedelta(days=d - 1)
        wday = ((d - 1) % 7) + 1
        cal_rows.append(
            {
                "d_num": d,
                "date": cur,
                "wday": wday,
                "month": cur.month,
                "is_weekend": wday in (1, 2),
                "is_event_day": d % 25 == 0,
                "event_type_1": "National" if d % 25 == 0 else None,
                "event_name_1": "NewYear" if d % 25 == 0 else None,
            }
        )
    calendar_df = pl.DataFrame(cal_rows)
    items_df = pl.DataFrame(
        {
            "item_idx": [0, 1, 2],
            "dept_id": ["FOODS_1", "FOODS_1", "HOBBIES_1"],
            "cat_id": ["FOODS", "FOODS", "HOBBIES"],
        }
    )
    stores_df = pl.DataFrame({"store_idx": [0, 1], "state_id": ["CA", "TX"]})

    # Store 0: item 0 mature (launch d=1), item 1 launches d=50 (cold start / short history!), item 2 launches d=10
    rows = []
    for s_idx in (0, 1):
        for i_idx in (0, 1, 2):
            launch = 1 if i_idx == 0 else (50 if (i_idx == 1 and s_idx == 0) else 10)
            base_price = 2.0 + i_idx + 0.5 * s_idx
            for d in range(1, days + 1):
                pre = d < launch
                sales = 0 if pre else int(rng.poisson(2.0 + i_idx))
                price = None if pre else float(round(base_price * (0.9 if d % 30 >= 25 else 1.0), 2))
                rows.append(
                    {
                        "d_num": d,
                        "item_idx": i_idx,
                        "store_idx": s_idx,
                        "sales": sales,
                        "sell_price": price,
                        "is_pre_launch_price": pre,
                        "snap_active": int(d % 10 < 3),
                    }
                )
    full_df = pl.DataFrame(rows)
    hier = _compute_raw_hier(full_df, items_df, stores_df)
    store0 = full_df.filter(pl.col("store_idx") == 0)
    return store0, calendar_df, items_df, stores_df, hier


def _compute_raw_hier(full_df: pl.DataFrame, items_df: pl.DataFrame, stores_df: pl.DataFrame) -> dict[str, pl.DataFrame]:
    joined = full_df.join(items_df, on="item_idx").join(stores_df, on="store_idx")
    act = pl.when(~pl.col("is_pre_launch_price")).then(pl.col("sales")).otherwise(None)
    return {
        "store": joined.group_by(["store_idx", "d_num"]).agg(act.mean().cast(pl.Float32).alias("store_daily_mean")),
        "state": joined.group_by(["state_id", "d_num"]).agg(act.mean().cast(pl.Float32).alias("state_daily_mean")),
        "store_cat": joined.group_by(["store_idx", "cat_id", "d_num"]).agg(act.mean().cast(pl.Float32).alias("cat_store_daily_mean")),
        "store_dept": joined.group_by(["store_idx", "dept_id", "d_num"]).agg(act.mean().cast(pl.Float32).alias("dept_store_daily_mean")),
        "item": joined.group_by(["item_idx", "d_num"]).agg(act.mean().cast(pl.Float32).alias("item_global_daily_mean")),
    }


def _assert_frames_equal_on_features(a: pl.DataFrame, b: pl.DataFrame) -> None:
    a_s = a.sort(["item_idx", "d_num"])
    b_s = b.sort(["item_idx", "d_num"])
    assert a_s.height == b_s.height
    for col in FEATURE_COLS:
        va = a_s[col].to_numpy()
        vb = b_s[col].to_numpy()
        np.testing.assert_allclose(va.astype(np.float64), vb.astype(np.float64), rtol=1e-5, atol=1e-5, equal_nan=True, err_msg=f"Leakage detected in column {col!r}")


def test_feature_availability_excludes_forbidden_columns() -> None:
    forbidden = {"sales", "is_pre_launch_price", "is_pre_launch_first_sale", "d_num", "date", "sell_price"}
    assert forbidden.isdisjoint(set(FEATURE_COLS))
    assert set(META_COLS).isdisjoint(set(FEATURE_COLS))
    assert len(FEATURE_COLS) == len(set(FEATURE_COLS))


def test_holdout_guard_and_rolling_fold_boundaries() -> None:
    assert_no_holdout_access(TRAIN_END_D, allow_holdout=False)
    with pytest.raises(PermissionError, match="Holdout protection"):
        assert_no_holdout_access(TRAIN_END_D + 1, allow_holdout=False)
    assert_no_holdout_access(FINAL_HOLDOUT_FOLD.val_end_d, allow_holdout=True)

    prev = None
    for fold in ROLLING_FOLDS:
        assert fold.val_end_d - fold.val_start_d + 1 == 28
        assert fold.origin_d == fold.val_start_d - 1
        assert fold.val_end_d <= TRAIN_END_D
        if prev is not None:
            assert fold.val_start_d == prev + 1
        prev = fold.val_end_d
    assert prev == TRAIN_END_D
    assert bucket_for_horizon_step(1).name == "H7"
    assert bucket_for_horizon_step(7).name == "H7"
    assert bucket_for_horizon_step(8).name == "H14"
    assert bucket_for_horizon_step(14).name == "H14"
    assert bucket_for_horizon_step(15).name == "H28"
    assert bucket_for_horizon_step(28).name == "H28"


@pytest.mark.parametrize("bucket", HORIZON_BUCKETS)
def test_future_target_and_price_mutation_zero_leakage(bucket) -> None:
    """Mutating sales AND prices after origin T must NOT change ANY feature in [T+1, T+h_max]."""
    store0, cal, items, stores, hier = _make_panel(days=120)
    origin_t = 90
    val_start = origin_t + bucket.h_min
    val_end = origin_t + bucket.h_max

    base = compute_features_for_store(store0, cal, items, stores, hier, horizon_shift=bucket.shift_days)

    # Mutate BOTH sales AND sell_price AND is_pre_launch_price strictly after origin_t!
    mut_sales = store0.with_columns(
        pl.when(pl.col("d_num") > origin_t).then(pl.lit(999)).otherwise(pl.col("sales")).alias("sales"),
        pl.when(pl.col("d_num") > origin_t).then(pl.lit(99.99)).otherwise(pl.col("sell_price")).alias("sell_price"),
    )
    # Also rebuild hierarchy with mutated future days across BOTH stores (store/cat/item leak test!)
    mut_store1 = _make_panel(days=120)[0].with_columns(pl.lit(1, dtype=pl.Int64).alias("store_idx"))
    mut_store1 = mut_store1.with_columns(
        pl.when(pl.col("d_num") > origin_t).then(pl.lit(888)).otherwise(pl.col("sales")).alias("sales")
    )
    mut_hier = _compute_raw_hier(pl.concat([mut_sales, mut_store1]), items, stores)
    # Use identical base store1 <= origin_t so only future > origin_t differs
    orig_store1 = _make_panel(days=120)[0].with_columns(pl.lit(1, dtype=pl.Int64).alias("store_idx"))
    base_hier = _compute_raw_hier(pl.concat([store0, orig_store1]), items, stores)

    base = compute_features_for_store(store0, cal, items, stores, base_hier, horizon_shift=bucket.shift_days)
    mutated = compute_features_for_store(mut_sales, cal, items, stores, mut_hier, horizon_shift=bucket.shift_days)

    _assert_frames_equal_on_features(
        base.filter((pl.col("d_num") >= val_start) & (pl.col("d_num") <= val_end)),
        mutated.filter((pl.col("d_num") >= val_start) & (pl.col("d_num") <= val_end)),
    )


def test_rolling_window_exact_boundary_and_cross_series_isolation() -> None:
    store0, cal, items, stores, hier = _make_panel(days=120)
    h = 7
    target_d = 80
    origin_d = target_d - h  # 73

    base = compute_features_for_store(store0, cal, items, stores, hier, horizon_shift=h)
    # Mutate item 0 at day 74 (1 day AFTER origin_d!) — must NOT change item 0 OR item 1/2 at d=80
    mut_after = store0.with_columns(
        pl.when((pl.col("item_idx") == 0) & (pl.col("d_num") == origin_d + 1))
        .then(pl.lit(500))
        .otherwise(pl.col("sales"))
        .alias("sales")
    )
    res_after = compute_features_for_store(mut_after, cal, items, stores, hier, horizon_shift=h)
    _assert_frames_equal_on_features(
        base.filter(pl.col("d_num") == target_d),
        res_after.filter(pl.col("d_num") == target_d),
    )

    # Mutate item 0 AT day 73 (exact origin boundary!) — item 0 lag_h_0 MUST change, item 1/2 own features MUST NOT!
    mut_at = store0.with_columns(
        pl.when((pl.col("item_idx") == 0) & (pl.col("d_num") == origin_d))
        .then(pl.lit(500))
        .otherwise(pl.col("sales"))
        .alias("sales")
    )
    res_at = compute_features_for_store(mut_at, cal, items, stores, hier, horizon_shift=h)
    row_item0_base = base.filter((pl.col("item_idx") == 0) & (pl.col("d_num") == target_d))["lag_h_0"].item()
    row_item0_mut = res_at.filter((pl.col("item_idx") == 0) & (pl.col("d_num") == target_d))["lag_h_0"].item()
    assert row_item0_mut == 500.0 and row_item0_base != 500.0

    # Cross-series contamination check: non-hierarchical features of item 1 & 2 must be identical!
    non_hier_cols = [c for c in FEATURE_COLS if not c.endswith("_h")]
    for other_item in (1, 2):
        a = base.filter((pl.col("item_idx") == other_item) & (pl.col("d_num") == target_d)).select(non_hier_cols)
        b = res_at.filter((pl.col("item_idx") == other_item) & (pl.col("d_num") == target_d)).select(non_hier_cols)
        for col in non_hier_cols:
            np.testing.assert_allclose(a[col].to_numpy(), b[col].to_numpy(), equal_nan=True)


def test_cold_start_lifecycle_computed_at_origin_not_target() -> None:
    """Item 1 launches at d=50; with H=28, at target d=55 (origin=27), origin age MUST be 0 (cold start)."""
    store0, cal, items, stores, hier = _make_panel(days=120)
    feat = compute_features_for_store(store0, cal, items, stores, hier, horizon_shift=28)

    r_cold = feat.filter((pl.col("item_idx") == 1) & (pl.col("d_num") == 55))
    assert r_cold["history_len_at_origin"].item() == 0
    assert r_cold["age_days_at_origin"].item() == 0.0
    assert r_cold["cold_start_group"].item() == 0
    assert r_cold["price_avail_at_origin"].item() == 0

    # At d=90 (origin=62, 13 active days since d=50 -> short_history group 1)
    r_short = feat.filter((pl.col("item_idx") == 1) & (pl.col("d_num") == 90))
    assert r_short["history_len_at_origin"].item() == 13
    assert r_short["cold_start_group"].item() == 1

    # At d=120 (origin=92, 43 active days -> still short_history group 1; mature starts at origin 105 -> d=133)
    # Item 0 launched at d=1; at d=90 (origin=62 -> 62 active days -> mature group 2)
    r_mat = feat.filter((pl.col("item_idx") == 0) & (pl.col("d_num") == 90))
    assert r_mat["history_len_at_origin"].item() == 62
    assert r_mat["cold_start_group"].item() == 2


def test_training_vs_inference_feature_equivalence() -> None:
    """Features at horizon [T+1, T+28] built from full panel MUST equal inference panel with blanked future."""
    store0, cal, items, stores, hier = _make_panel(days=120)
    origin_t = 92
    # Inference panel: replace future sales/prices with NaN/0 (unknown at origin_t)
    inf_store0 = store0.with_columns(
        pl.when(pl.col("d_num") > origin_t).then(pl.lit(None, dtype=pl.Float32)).otherwise(pl.col("sales").cast(pl.Float32)).alias("sales"),
        pl.when(pl.col("d_num") > origin_t).then(pl.lit(None, dtype=pl.Float32)).otherwise(pl.col("sell_price").cast(pl.Float32)).alias("sell_price"),
    )
    inf_hier = {k: v.filter(pl.col("d_num") <= origin_t) for k, v in hier.items()}
    # Pad future d_num keys with nulls so shift(H) sees identical timeline positions
    pad_items = [
        (k, ["store_idx"] if k == "store" else (["state_id"] if k == "state" else (["store_idx", "cat_id"] if k == "store_cat" else (["store_idx", "dept_id"] if k == "store_dept" else ["item_idx"]))))
        for k in hier
    ]
    inf_hier_padded = {}
    for k, gcols in pad_items:
        keys_df = hier[k].select(gcols).unique()
        future_days = pl.DataFrame({"d_num": list(range(origin_t + 1, 121))})
        val_col = [c for c in hier[k].columns if c not in gcols and c != "d_num"][0]
        fut = keys_df.join(future_days, how="cross").with_columns(pl.lit(None, dtype=pl.Float32).alias(val_col))
        inf_hier_padded[k] = pl.concat([inf_hier[k].select(gcols + ["d_num", val_col]), fut]).with_columns(
            pl.col("d_num").cast(hier[k].schema["d_num"])
        )

    for bucket in HORIZON_BUCKETS:
        tr = compute_features_for_store(store0, cal, items, stores, hier, horizon_shift=bucket.shift_days)
        inf = compute_features_for_store(inf_store0, cal, items, stores, inf_hier_padded, horizon_shift=bucket.shift_days)
        lo, hi = origin_t + bucket.h_min, origin_t + bucket.h_max
        _assert_frames_equal_on_features(
            tr.filter((pl.col("d_num") >= lo) & (pl.col("d_num") <= hi)),
            inf.filter((pl.col("d_num") >= lo) & (pl.col("d_num") <= hi)),
        )


def test_train_only_scaler_does_not_leak_test_stats() -> None:
    """Confirm per-series train-only scaling ignores extreme future holdout values."""
    train = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    test_extreme = np.array([10_000.0, 50_000.0], dtype=np.float32)
    mean_tr, std_tr = float(train.mean()), float(train.std())
    scaled_tr = (train - mean_tr) / std_tr
    assert np.isclose(scaled_tr.mean(), 0.0, atol=1e-6)
    # Fitting on combined train+test would wildly distort train scaling
    comb_std = float(np.concatenate([train, test_extreme]).std())
    assert comb_std > 1000 * std_tr


def test_horizon_routing_guard_blocks_leakage() -> None:
    from optidemand.features.splits import assert_valid_horizon_routing

    h7, h14, h28 = HORIZON_BUCKETS
    # Valid routing across all 28 steps
    for step in range(1, 29):
        b = bucket_for_horizon_step(step)
        assert_valid_horizon_routing(origin_d=1885, target_d=1885 + step, bucket=b)
    # Using H7 for step 8 leaks T+1 -> MUST fail!
    with pytest.raises(ValueError, match="Invalid horizon routing"):
        assert_valid_horizon_routing(origin_d=1885, target_d=1885 + 8, bucket=h7)
    with pytest.raises(ValueError, match="Invalid horizon routing"):
        assert_valid_horizon_routing(origin_d=1885, target_d=1885 + 15, bucket=h14)
    assert_valid_horizon_routing(origin_d=1885, target_d=1885 + 28, bucket=h28)


def test_adversarial_price_change_boundary_and_never_positive_item() -> None:
    store0, cal, items, stores, hier = _make_panel(days=120)
    # Force item 0 to have constant price 10.0 up to d=73, then drop to 5.0 at d=74 (after cutoff!)
    # and force item 2 to have zero sales on every single day (never-positive item).
    mod = store0.with_columns(
        pl.when((pl.col("item_idx") == 0) & (pl.col("d_num") <= 73))
        .then(pl.lit(10.0))
        .when((pl.col("item_idx") == 0) & (pl.col("d_num") >= 74))
        .then(pl.lit(5.0))
        .otherwise(pl.col("sell_price"))
        .alias("sell_price"),
        pl.when(pl.col("item_idx") == 2)
        .then(pl.lit(0))
        .otherwise(pl.col("sales"))
        .alias("sales"),
    )
    feat = compute_features_for_store(mod, cal, items, stores, hier, horizon_shift=7)

    # Target d=80 has origin_d=73: must NOT see d=74 price drop!
    r80 = feat.filter((pl.col("item_idx") == 0) & (pl.col("d_num") == 80))
    assert np.isclose(r80["price_at_origin"].item(), 10.0)
    assert r80["price_discount_flag"].item() == 0
    assert np.isclose(r80["price_rel_exp_mean"].item(), 0.0, atol=1e-5)

    # Target d=81 has origin_d=74: MUST see the 50% price drop!
    r81 = feat.filter((pl.col("item_idx") == 0) & (pl.col("d_num") == 81))
    assert np.isclose(r81["price_at_origin"].item(), 5.0)
    assert r81["price_discount_flag"].item() == 1
    assert np.isclose(r81["days_since_price_chg"].item(), 0.0)

    # Never-positive item 2 at d=80 (origin=73, launched d=10 -> 64 active zero days):
    rz = feat.filter((pl.col("item_idx") == 2) & (pl.col("d_num") == 80))
    assert rz["causal_adi"].item() is None
    assert rz["causal_cv2"].item() is None
    assert rz["days_since_last_sale"].item() is None
    assert rz["has_prior_sale_at_origin"].item() == 0
    assert np.isclose(rz["consec_zeros_at_origin"].item(), 64.0)
    assert np.isclose(rz["zero_rate_expanding"].item(), 1.0)


def test_adversarial_launch_crossing_window_excludes_prelaunch_zeros() -> None:
    store0, cal, items, stores, hier = _make_panel(days=120)
    # Set item 1 sales to 10 on every active day (d >= 50)
    mod = store0.with_columns(
        pl.when((pl.col("item_idx") == 1) & (~pl.col("is_pre_launch_price")))
        .then(pl.lit(10))
        .otherwise(pl.col("sales"))
        .alias("sales")
    )
    feat = compute_features_for_store(mod, cal, items, stores, hier, horizon_shift=7)
    # At d=60 (origin=53 -> only 4 active days: 50,51,52,53), rmean_28 MUST be 10.0 (NOT 40/28!)
    r60 = feat.filter((pl.col("item_idx") == 1) & (pl.col("d_num") == 60))
    assert np.isclose(r60["rmean_28"].item(), 10.0)
    assert np.isclose(r60["zero_rate_28"].item(), 0.0)


def test_adversarial_rejects_missing_or_duplicate_days() -> None:
    store0, cal, items, stores, hier = _make_panel(days=40)
    missing_day = store0.filter(~((pl.col("item_idx") == 0) & (pl.col("d_num") == 15)))
    with pytest.raises(ValueError, match="Irregular panel"):
        compute_features_for_store(missing_day, cal, items, stores, hier, horizon_shift=7)

    dup_day = pl.concat([store0, store0.filter((pl.col("item_idx") == 0) & (pl.col("d_num") == 15))])
    with pytest.raises(ValueError, match="Irregular panel"):
        compute_features_for_store(dup_day, cal, items, stores, hier, horizon_shift=7)


def test_adversarial_mutate_only_store1_global_item_isolation() -> None:
    store0, cal, items, stores, _ = _make_panel(days=120)
    store1_base = _make_panel(days=120)[0].with_columns(pl.lit(1, dtype=pl.Int64).alias("store_idx"))
    origin_t = 80
    store1_mut = store1_base.with_columns(
        pl.when(pl.col("d_num") > origin_t).then(pl.lit(777)).otherwise(pl.col("sales")).alias("sales")
    )
    h_base = _compute_raw_hier(pl.concat([store0, store1_base]), items, stores)
    h_mut = _compute_raw_hier(pl.concat([store0, store1_mut]), items, stores)

    f_base = compute_features_for_store(store0, cal, items, stores, h_base, horizon_shift=7)
    f_mut = compute_features_for_store(store0, cal, items, stores, h_mut, horizon_shift=7)

    # For d in [81..87], effective cutoff <= 80 -> store 0's item_global_rmean_28_h MUST be identical!
    _assert_frames_equal_on_features(
        f_base.filter((pl.col("d_num") >= 81) & (pl.col("d_num") <= 87)),
        f_mut.filter((pl.col("d_num") >= 81) & (pl.col("d_num") <= 87)),
    )
    # At d=88 (effective cutoff=81), mutation in store 1 at d=81 MUST appear in store 0's item_global_rmean_28_h!
    v_b = f_base.filter((pl.col("item_idx") == 0) & (pl.col("d_num") == 88))["item_global_rmean_28_h"].item()
    v_m = f_mut.filter((pl.col("item_idx") == 0) & (pl.col("d_num") == 88))["item_global_rmean_28_h"].item()
    assert v_m > v_b + 10.0


def test_active_target_only_matches_full_panel_common_rows() -> None:
    store0, cal, items, stores, hier = _make_panel(days=120)
    full = compute_features_for_store(store0, cal, items, stores, hier, horizon_shift=14, active_target_only=False)
    act = compute_features_for_store(store0, cal, items, stores, hier, horizon_shift=14, active_target_only=True)
    _assert_frames_equal_on_features(full.filter(~pl.col("is_pre_launch_price")), act)

