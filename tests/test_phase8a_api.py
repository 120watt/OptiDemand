"""Phase 8A: Tests for pre-import preview, filter-aware EDA, SKU series, quality examples & filtered export."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from optidemand.api.app import create_app
from optidemand.api.settings import APISettings

SAMPLE_CSV = Path("samples/custom_retail_sample.csv")


def _settings(tmp_path: Path) -> APISettings:
    return APISettings(
        environment="test",
        database_url=f"sqlite:///{(tmp_path / 'p8a.db').as_posix()}",
        storage_dir=tmp_path / "storage",
        enable_dispatcher=False,
        auto_migrate=True,
        job_os_headroom_gb=0.1,
        job_default_worker_rss_gb=0.2,
        job_min_free_disk_gb=0.05,
        job_poll_interval_sec=0.1,
    )


def _synthetic_df(periods: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(808)
    dates = pd.date_range("2025-01-01", periods=periods, freq="D")
    rows: list[dict] = []
    for store, cat, base in (("NORTH_A", "BEVERAGES", 10.0), ("SOUTH_B", "SNACKS", 5.0)):
        for i, dt in enumerate(dates):
            # Intentional calendar gap on days 15..16 for NORTH_A / SKU_1
            if store == "NORTH_A" and i in (15, 16):
                continue
            qty = 0 if (i % 9 == 0) else max(0, int(round(base + 2.0 * np.sin(2 * np.pi * i / 7.0) + rng.normal(0, 1.0))))
            price = np.nan if (store == "SOUTH_B" and i == 4) else (4.50 if store == "NORTH_A" else 3.25)
            rows.append({
                "date": dt.date().isoformat(),
                "store_id": store,
                "item_id": "SKU_1" if store == "NORTH_A" else "=BAD_FORMULA_SKU",
                "units_sold": qty,
                "unit_price": price,
                "promo_flag": int(i % 14 == 0),
                "holiday_flag": int(i in (0, 30)),
                "category": cat,
                "region": "N" if store == "NORTH_A" else "S",
            })
    return pd.DataFrame(rows)


def test_preview_csv_parquet_missing_cols_and_zero_db_writes(tmp_path: Path) -> None:
    with TestClient(create_app(_settings(tmp_path))) as cl:
        # 1. Clean sample CSV preview — does NOT create any dataset
        r_ok = cl.post(
            "/api/v1/datasets/preview",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["preview_only"] is True
        assert body["mapping_ready"] is True
        assert body["file_format"] == "csv"
        assert len(body["preview_rows"]) == 10
        assert "unit_price" in body["source_columns"]
        assert body["effective_mapping"]["price"] == "unit_price"
        assert body["validation_summary"]["accepted_rows"] == body["validation_summary"]["raw_rows"]
        assert cl.get("/api/v1/datasets").json()["total"] == 0

        # 2. Parquet preview (with explicit column mapping)
        pq_path = tmp_path / "sample.parquet"
        _synthetic_df(40).rename(columns={"units_sold": "quantity"}).to_parquet(pq_path, index=False)
        r_pq = cl.post(
            "/api/v1/datasets/preview",
            files={"file": ("sample.parquet", pq_path.read_bytes(), "application/octet-stream")},
            data={"column_mapping_json": json.dumps({"quantity": "quantity"})},
        )
        assert r_pq.status_code == 200
        assert r_pq.json()["file_format"] == "parquet"
        assert r_pq.json()["mapping_ready"] is True
        assert r_pq.json()["validation_summary"]["missing_calendar_dates_in_span"] == 2

        # 3. Missing required columns returns mapping_ready=False cleanly
        bad_csv = b"day,product,qty\n2025-01-01,A,3\n"
        r_miss = cl.post(
            "/api/v1/datasets/preview",
            files={"file": ("miss.csv", bad_csv, "text/csv")},
        )
        assert r_miss.status_code == 200
        mb = r_miss.json()
        assert mb["mapping_ready"] is False
        assert set(mb["missing_required_fields"]) == {"date", "store_id", "item_id", "quantity"}

        # 4. Invalid rows reported with reasons and JSON-safe values
        inv_csv = (
            b"date,store_id,item_id,quantity,unit_price\n"
            b"2025-01-01,S1,I1,5,2.5\n"
            b"not-a-date,S1,I1,-3,inf\n"
            b"2025-01-02,,I1,abc,1.0\n"
        )
        r_inv = cl.post(
            "/api/v1/datasets/preview",
            files={"file": ("inv.csv", inv_csv, "text/csv")},
            data={"column_mapping_json": json.dumps({"quantity": "quantity", "price": "unit_price"})},
        )
        assert r_inv.status_code == 200
        ib = r_inv.json()
        assert ib["validation_summary"]["accepted_rows"] == 1
        assert ib["validation_summary"]["rejected_rows"] == 2
        assert len(ib["sample_invalid_rows"]) == 2
        assert "negative_quantity" in ib["sample_invalid_rows"][0]["reasons"]
        assert "invalid_or_null_date" in ib["sample_invalid_rows"][0]["reasons"]
        assert ib["sample_invalid_rows"][0]["values"]["unit_price"] is None  # inf sanitized

        # Confirm preview NEVER persisted anything
        assert cl.get("/api/v1/datasets").json()["total"] == 0


def test_filter_aware_eda_and_equal_length_prior_comparison(tmp_path: Path) -> None:
    df = _synthetic_df(90)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    with TestClient(create_app(_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("synth.csv", csv_bytes, "text/csv")},
            data={"name": "Synth P8A"},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        # Full span: no prior period exists -> previous_period_comparison MUST be null
        r_full = cl.get(f"/api/v1/datasets/{ds_id}/eda")
        assert r_full.status_code == 200
        ef = r_full.json()
        assert ef["previous_period_comparison"] is None
        assert ef["missing_calendar_dates_in_span"] == 2
        assert len(ef["monthly_seasonality"]) == 3
        assert len(ef["weekly_seasonality"]) == 7
        assert len(ef["zero_streak_distribution"]) == 5
        assert len(ef["category_breakdown"]) == 2
        assert len(ef["store_breakdown"]) == 2
        assert len(ef["intermittency_matrix"]) == 2
        assert ef["holiday_summary"]["available"] is True
        assert ef["promo_summary"]["available"] is True
        assert ef["price_summary"]["available"] is True
        assert len(ef["active_assortment_series"]) > 0
        assert set(ef["available_filters"]["stores"]) == {"NORTH_A", "SOUTH_B"}

        # Last 28 days: valid equal-length preceding 28-day window DOES exist
        r_sub = cl.get(
            f"/api/v1/datasets/{ds_id}/eda",
            params={"start_date": "2025-03-04", "end_date": "2025-03-31", "stores": "NORTH_A"},
        )
        assert r_sub.status_code == 200
        es = r_sub.json()
        assert es["stores"] == ["NORTH_A"]
        assert es["previous_period_comparison"] is not None
        assert es["previous_period_comparison"]["period_days"] == 28

        # Empty filter slice returns clean consistent zeroed shape
        r_empty = cl.get(f"/api/v1/datasets/{ds_id}/eda", params={"stores": "NONEXISTENT"})
        assert r_empty.status_code == 200
        assert r_empty.json()["row_count"] == 0
        assert r_empty.json()["avg_daily_total_quantity"] == 0.0
        assert r_empty.json()["previous_period_comparison"] is None

        # Invalid date & reversed range return 422 (never 500)
        assert cl.get(f"/api/v1/datasets/{ds_id}/eda", params={"start_date": "bad-date"}).status_code == 422
        assert (
            cl.get(f"/api/v1/datasets/{ds_id}/eda", params={"start_date": "2025-03-10", "end_date": "2025-03-01"}).status_code
            == 422
        )


def test_sku_series_gaps_as_null_and_matching_forecasts(tmp_path: Path) -> None:
    df = _synthetic_df(90)
    with TestClient(create_app(_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("synth.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
            data={"name": "Series P8A"},
        )
        ds_id = up.json()["id"]

        # Un-trained dataset: gaps on 2025-01-16 and 2025-01-17 MUST be null, never 0
        r_s = cl.get(
            f"/api/v1/datasets/{ds_id}/series",
            params={"store_id": "NORTH_A", "item_id": "SKU_1", "history_days": 90},
        )
        assert r_s.status_code == 200
        sb = r_s.json()
        assert sb["missing_dates_represented_as_null"] is True
        d_idx = sb["dates"].index("2025-01-16")
        assert sb["actual"][d_idx] is None
        assert sb["actual"][d_idx + 1] is None
        assert sb["available_models"] == []

        # Train seasonal naive & confirm matching val_predictions + future_predictions appear
        rf = cl.post(f"/api/v1/datasets/{ds_id}/features", json={})
        assert rf.status_code == 200
        rt = cl.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={"models": ["seasonal_naive_7"], "horizon_days": 14, "validation_days": 14},
        )
        assert rt.status_code == 200
        r_s2 = cl.get(
            f"/api/v1/datasets/{ds_id}/series",
            params={
                "store_id": "NORTH_A",
                "item_id": "SKU_1",
                "history_days": 60,
                "model_name": "seasonal_naive_7",
                "horizon_days": 21,
            },
        )
        assert r_s2.status_code == 200
        s2 = r_s2.json()
        assert "seasonal_naive_7" in s2["available_models"]
        assert len(s2["val_predictions"]["seasonal_naive_7"]["values"]) == 60
        # Future predictions must NOT silently extrapolate past trained 14 days
        fp = s2["future_predictions"]["seasonal_naive_7"]
        assert len(fp["values"]) == 14
        assert fp["trained_horizon_days"] == 14
        assert fp["requested_horizon_days"] == 21
        assert fp["returned_days"] == 14
        assert fp["truncated_days"] == 7
        assert fp["extrapolated_days"] == 0

        # Unknown SKU returns 404
        assert cl.get(f"/api/v1/datasets/{ds_id}/series", params={"store_id": "NOPE", "item_id": "NOPE"}).status_code == 404


def test_codex_review_025_data_integrity_regressions(tmp_path: Path) -> None:
    """Regressions for Codex Review 025 H1-H4, M1-M6, L1."""
    with TestClient(create_app(_settings(tmp_path))) as cl:
        # M1: Preview aggregates duplicate keys before counting zeros & calendar gaps
        dup_csv = (
            b"date,store_id,item_id,units_sold\n"
            b"2025-01-01,S1,I1,0\n"
            b"2025-01-01,S1,I1,5\n"
            b"2025-01-03,S1,I1,3\n"
        )
        rp = cl.post("/api/v1/datasets/preview", files={"file": ("dup.csv", dup_csv, "text/csv")})
        assert rp.status_code == 200
        vs = rp.json()["validation_summary"]
        assert vs["duplicate_key_rows_to_aggregate"] == 2
        assert vs["observed_zero_sales_rows"] == 0  # 0 + 5 = 5 after canonical aggregation!
        assert vs["missing_calendar_dates_in_span"] == 1  # 2025-01-02 missing!

        # L1: Duplicate mapping detection runs even when a required column is missing
        r_dup_miss = cl.post(
            "/api/v1/datasets/preview",
            files={"file": ("dm.csv", b"date,store_id,units_sold\n2025-01-01,S1,2\n", "text/csv")},
            data={"column_mapping_json": json.dumps({"item_id": "store_id", "quantity": "absent_col"})},
        )
        assert r_dup_miss.status_code == 200
        assert r_dup_miss.json()["mapping_ready"] is False
        assert "store_id" in r_dup_miss.json()["duplicate_mapping_targets"]

        # M2: Corrupt Parquet decode fails cleanly with 400 and cleans up temp file
        bad_pq = tmp_path / "corrupt.parquet"
        bad_pq.write_bytes(b"PAR1" + b"\x00" * 32 + b"PAR1")
        r_bpq = cl.post("/api/v1/datasets/preview", files={"file": ("corrupt.parquet", bad_pq.read_bytes(), "application/octet-stream")})
        assert r_bpq.status_code == 400

        # H1 + H2 + H4 + M3 + M4: EDA honesty on sparse / single-day / category-change data
        sparse_df = pd.DataFrame([
            {"date": "2025-01-06", "store_id": "S1", "item_id": "I1", "units_sold": 0, "promo_flag": 1, "holiday_flag": 1, "category": "CAT_A"},
            {"date": "2025-01-08", "store_id": "S1", "item_id": "I1", "units_sold": 0, "promo_flag": 1, "holiday_flag": 1, "category": "CAT_A"},
            {"date": "2025-01-10", "store_id": "S1", "item_id": "I1", "units_sold": 0, "promo_flag": 1, "holiday_flag": 1, "category": "CAT_B"},
            {"date": "2025-01-12", "store_id": "S1", "item_id": "I1", "units_sold": 0, "promo_flag": 1, "holiday_flag": 1, "category": "CAT_B"},
        ])
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sparse.csv", sparse_df.to_csv(index=False).encode("utf-8"), "text/csv")},
            data={"name": "Sparse Honesty"},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        # H4: Timezone-aware, NaT, ISO week, and out-of-range dates return 422 cleanly (never 500 or silent empty)
        assert cl.get(f"/api/v1/datasets/{ds_id}/eda", params={"start_date": "2025-01-06T00:00:00Z"}).status_code == 422
        assert cl.get(f"/api/v1/datasets/{ds_id}/eda", params={"start_date": "NaT"}).status_code == 422
        assert cl.get(f"/api/v1/datasets/{ds_id}/eda", params={"start_date": "2025-W02-3"}).status_code == 422
        assert cl.get(f"/api/v1/datasets/{ds_id}/eda", params={"start_date": "0001-01-01"}).status_code == 422
        assert cl.get(f"/api/v1/datasets/{ds_id}/eda", params={"start_date": "1700-01-01"}).status_code == 422
        assert cl.get(f"/api/v1/datasets/{ds_id}/export-filtered", params={"end_date": "2025-01-06T00:00:00+00:00"}).status_code == 422

        eda = cl.get(f"/api/v1/datasets/{ds_id}/eda").json()
        # M4: Series identity is (store_id, item_id) -> 1 series despite category change, 3 missing days
        assert eda["unique_series_count"] == 1
        assert eda["missing_calendar_dates_in_span"] == 3
        # M3: Zero streaks break on calendar gaps -> four isolated 1-day streaks, ZERO 3-6d streaks
        sb = {b["bucket"]: b["streak_count"] for b in eda["zero_streak_distribution"]}
        assert sb["1-2d"] == 4
        assert sb["3-6d"] == 0
        # H2: Unobserved weekdays and absent promo/holiday comparison groups are None (never 0.0)
        ws = {w["day_of_week"]: w["mean_quantity"] for w in eda["weekly_seasonality"]}
        assert ws["Mon"] == 0.0
        assert ws["Tue"] is None
        assert eda["promo_summary"]["mean_qty_non_promo"] is None
        assert eda["holiday_summary"]["mean_qty_regular"] is None
        # H1: Incomplete prior window suppresses comparison (None, never fake +200%)
        eda_inc = cl.get(f"/api/v1/datasets/{ds_id}/eda", params={"start_date": "2025-01-09", "end_date": "2025-01-12"}).json()
        assert eda_inc["previous_period_comparison"] is None

        # H3: Export rejects > max_rows cleanly (413) instead of silently truncating
        from optidemand.api.errors import APIError
        from optidemand.api.services.analytics import export_filtered_dataset_csv
        pq_path = tmp_path / "big.parquet"
        sparse_df.rename(columns={"units_sold": "quantity"}).to_parquet(pq_path, index=False)
        try:
            export_filtered_dataset_csv(pq_path, max_rows=2)
            raise AssertionError("Expected APIError 413 for oversized export")
        except APIError as exc:
            assert exc.status_code == 413
            assert exc.code == "export_too_large"
        # Export within limit returns X-Export-Truncated: false header
        rx_ok = cl.get(f"/api/v1/datasets/{ds_id}/export-filtered")
        assert rx_ok.status_code == 200
        assert rx_ok.headers["x-export-truncated"] == "false"
        assert rx_ok.headers["x-export-row-count"] == "4"

        # M6: Malformed 1D & empty forecast arrays never crash compute_sku_series, category matches EDA "last", future-only model included
        from optidemand.api.services.analytics import compute_sku_series
        mdir = tmp_path / "models_m6"
        mdir.mkdir()
        np.save(mdir / "forecast_bad1d.npy", np.ones((1,)), allow_pickle=False)
        (mdir / "forecast_empty.npy").write_bytes(b"")
        np.save(mdir / "forecast_futonly.npy", np.ones((1, 7)), allow_pickle=False)
        pq_m6 = tmp_path / "m6.parquet"
        sparse_df.rename(columns={"units_sold": "quantity"}).assign(price=1.0).to_parquet(pq_m6, index=False)
        out_m6 = compute_sku_series(pq_m6, mdir, horizon_days=10)
        assert out_m6["sku_meta"]["category"] == "CAT_B"
        assert "bad1d" not in out_m6["future_predictions"]
        assert "empty" not in out_m6["future_predictions"]
        assert "futonly" in out_m6["future_predictions"]
        assert "futonly" in out_m6["available_models"]
        assert out_m6["future_predictions"]["futonly"]["truncated_days"] == 3
        assert out_m6["future_predictions"]["futonly"]["extrapolated_days"] == 0


def test_quality_examples_version_diff_and_filtered_export_neutralization(tmp_path: Path) -> None:
    df1 = _synthetic_df(60)
    df2 = _synthetic_df(75)
    with TestClient(create_app(_settings(tmp_path))) as cl:
        up1 = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("v1.csv", df1.to_csv(index=False).encode("utf-8"), "text/csv")},
            data={"name": "Quality DS"},
        )
        assert up1.status_code == 201
        ds_id = up1.json()["id"]

        up2 = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("v2.csv", df2.to_csv(index=False).encode("utf-8"), "text/csv")},
            data={"name": "Quality DS", "dataset_id": ds_id},
        )
        assert up2.status_code == 201

        rq = cl.get(f"/api/v1/datasets/{ds_id}/quality-examples", params={"version": 2, "compare_version": 1})
        assert rq.status_code == 200
        qb = rq.json()
        assert len(qb["sample_missing_date_gaps"]) == 1
        assert qb["sample_missing_date_gaps"][0]["missing_days"] == 2
        assert len(qb["sample_zero_sales_rows"]) > 0
        assert len(qb["sample_missing_price_rows"]) == 1
        assert qb["version_diff"]["version_a"] == 1
        assert qb["version_diff"]["version_b"] == 2
        assert qb["version_diff"]["row_count_delta"] == 30
        assert qb["version_diff"]["fingerprint_changed"] is True

        # Filtered export: formula prefix neutralized and filter respected
        rx = cl.get(f"/api/v1/datasets/{ds_id}/export-filtered", params={"version": 2, "stores": "SOUTH_B"})
        assert rx.status_code == 200
        assert "text/csv" in rx.headers["content-type"]
        rows = list(csv.DictReader(io.StringIO(rx.text)))
        assert len(rows) == 75
        assert {r["store_id"] for r in rows} == {"SOUTH_B"}
        # Formula-like item_id MUST be neutralized with leading apostrophe
        assert rows[0]["item_id"].startswith("'")
