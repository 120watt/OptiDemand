"""Checkpoint 5D: Scalable /skus (>200 series), native LightGBM /explain & Import edge cases."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from optidemand.api.app import create_app
from optidemand.api.settings import APISettings

SAMPLE_CSV = Path("samples/custom_retail_sample.csv")


def _make_settings(tmp_path: Path, **overrides) -> APISettings:
    db_file = tmp_path / "p5d.db"
    cfg = dict(
        environment="test",
        database_url=f"sqlite:///{db_file.as_posix()}",
        storage_dir=tmp_path / "storage",
        enable_dispatcher=False,
        auto_migrate=True,
        job_os_headroom_gb=0.1,
        job_default_worker_rss_gb=0.2,
        job_min_free_disk_gb=0.05,
        job_poll_interval_sec=0.1,
    )
    cfg.update(overrides)
    return APISettings(**cfg)


def test_scalable_sku_search_pagination_beyond_200_series(tmp_path: Path):
    """Part 3.1: Verify 250 distinct series can be searched, filtered, and paginated beyond 200."""
    csv_path = tmp_path / "many_skus.csv"
    rows = []
    for k in range(250):
        store = f"S{k % 5}"
        cat = "CAT_A" if k % 2 == 0 else "CAT_B"
        # Give SKU_249 lowest volume (still reachable via search & pagination!)
        qty = 260 - k
        rows.append({
            "date": "2025-01-01",
            "store_id": store,
            "item_id": f"SKU_{k:03d}",
            "units_sold": qty,
            "category": cat,
        })
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("many.csv", csv_path.read_bytes(), "text/csv")},
            data={"name": "250 SKUs"},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        p1 = cl.get(f"/api/v1/datasets/{ds_id}/skus", params={"limit": 50, "offset": 0}).json()
        assert p1["total"] == 250
        assert len(p1["items"]) == 50
        assert p1["items"][0]["item_id"] == "SKU_000"  # highest volume

        # Reach item 249 on page 5 (offset 200) — beyond the old 100/200 cap!
        p5 = cl.get(f"/api/v1/datasets/{ds_id}/skus", params={"limit": 50, "offset": 200}).json()
        assert any(i["item_id"] == "SKU_249" for i in p5["items"])

        # Search partial SKU_249 directly
        sq = cl.get(f"/api/v1/datasets/{ds_id}/skus", params={"q": "SKU_249"}).json()
        assert sq["total"] == 1
        assert sq["items"][0]["item_id"] == "SKU_249"

        # Store + category filter
        sf = cl.get(f"/api/v1/datasets/{ds_id}/skus", params={"store": "S4", "category": "CAT_A"}).json()
        assert sf["total"] > 0
        assert all(i["store_id"] == "S4" and i["category"] == "CAT_A" for i in sf["items"])


def test_native_lightgbm_explainability_and_missing_model_guard(tmp_path: Path):
    """Part 3.5: Native LightGBM gain + pred_contrib on custom upload (zero M5 SHAP reuse)."""
    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Explain Sample"},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        # Before training LightGBM -> honest available=False
        ex0 = cl.get(f"/api/v1/datasets/{ds_id}/explain")
        assert ex0.status_code == 200
        assert ex0.json()["available"] is False

        # Train LightGBM
        tr = cl.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={"models": ["lgbm_tweedie"], "horizon_days": 14, "validation_days": 14, "num_boost_round": 25},
        )
        assert tr.status_code == 200

        ex = cl.get(f"/api/v1/datasets/{ds_id}/explain", params={"horizon_step": 1})
        assert ex.status_code == 200, ex.text
        d = ex.json()
        assert d["available"] is True
        assert d["dataset_scope"] == "custom_upload"
        assert d["method"] == "lightgbm_native_gain_and_pred_contrib"
        assert "NOT causal" in d["causal_warning"]
        fi = d["feature_importance"]
        assert len(fi) == 11
        assert abs(sum(r["gain_share_pct"] for r in fi) - 100.0) < 0.2
        sc = d["sku_contributions"]
        assert sc["store_id"] == "STORE_SOUTH"  # matches leading SKU rule!
        assert sc["item_id"] == "ACME_SKU_001"
        assert len(sc["contributions"]) == 11


def test_import_wizard_edge_cases_and_failed_atomicity(tmp_path: Path):
    """Part 3.4: Empty file, missing required column, bad date, bad extension, oversized, failed v2 leaves v1 intact."""
    with TestClient(create_app(_make_settings(tmp_path, max_upload_bytes=1024 * 128))) as cl:
        # 1. Empty CSV
        assert cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("empty.csv", b"", "text/csv")},
            data={"name": "Empty"},
        ).status_code in (400, 422)

        # 2. Missing required column
        assert cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("missing.csv", b"date,store_id,units_sold\n2025-01-01,S1,5\n", "text/csv")},
            data={"name": "Missing"},
        ).status_code in (400, 422)

        # 3. Bad delimiter / unparseable schema
        assert cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("semi.csv", b"date;store_id;item_id;units_sold\n2025-01-01;S1;I1;5\n", "text/csv")},
            data={"name": "Semi"},
        ).status_code in (400, 422)

        # 4. Unsupported extension
        assert cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("bad.exe", b"MZ\x90\x00", "application/octet-stream")},
            data={"name": "Exe"},
        ).status_code in (400, 415, 422)

        # 5. Oversized request -> 413
        big = b"date,store_id,item_id,units_sold\n" + b"2025-01-01,S1,I1,1\n" * 10000
        assert cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("big.csv", big, "text/csv")},
            data={"name": "Big"},
        ).status_code == 413

        # 6. Valid v1, then failed v2 leaves v1 intact and active!
        v1 = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Atomic DS"},
        )
        assert v1.status_code == 201
        ds_id = v1.json()["id"]

        bad_v2 = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("bad.csv", b"date,store_id,item_id,units_sold\nnot-a-date,S1,I1,5\n", "text/csv")},
            data={"name": "Atomic DS", "dataset_id": ds_id},
        )
        assert bad_v2.status_code in (400, 422)
        after = cl.get(f"/api/v1/datasets/{ds_id}").json()
        assert after["current_version"] == 1
        assert len(cl.get(f"/api/v1/datasets/{ds_id}/versions").json()) == 1
