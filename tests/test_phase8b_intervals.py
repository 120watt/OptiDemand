"""Checkpoint 5B.1: Backend forecast interval horizon alignment and honesty tests."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from optidemand.api.app import create_app
from optidemand.api.settings import APISettings

SAMPLE_CSV = Path("samples/custom_retail_sample.csv")


def _make_settings(tmp_path: Path) -> APISettings:
    db_file = tmp_path / "p8b.db"
    return APISettings(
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


def test_direct_horizon_intervals_and_extrapolated_tail_contract(tmp_path: Path):
    """Verify 7d, 14d, and 28d interval contract on a 14d-trained LightGBM + SN7 dataset."""
    with TestClient(create_app(_make_settings(tmp_path))) as cl:
        up = cl.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "Interval Check"},
        )
        assert up.status_code == 201, up.text
        ds_id = up.json()["id"]

        tr = cl.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={
                "models": ["seasonal_naive_7", "lgbm_tweedie"],
                "horizon_days": 14,
                "validation_days": 14,
                "num_boost_round": 25,
                "seed": 42,
                "run_async": False,
            },
        )
        assert tr.status_code == 200, tr.text

        # 7d & 14d direct horizons: fully calibrated
        for h in (7, 14):
            r = cl.get(
                f"/api/v1/datasets/{ds_id}/forecasts",
                params={"model_name": "lgbm_tweedie", "horizon_days": h, "limit": 1},
            )
            assert r.status_code == 200, r.text
            d = r.json()
            assert d["model_used"] == "lgbm_tweedie"
            assert d["fallback_used"] is False
            assert d["directly_predicted_days"] == h
            assert d["extrapolated_days"] == 0
            assert d["interval_calibration_applicable"] is True
            assert d["direct_horizon_intervals_available"] is True
            assert d["calibrated_interval_days"] == h
            s0 = d["series"][0]
            assert len(s0["p10"]) == h
            assert len(s0["p90"]) == h
            assert all(v is not None for v in s0["p10"])
            assert all(v is not None for v in s0["p90"])
            assert all(lo <= hi for lo, hi in zip(s0["p10"], s0["p90"], strict=True))

        # 28d request on 14d-trained LightGBM: direct days calibrated, tail strictly null
        r28 = cl.get(
            f"/api/v1/datasets/{ds_id}/forecasts",
            params={"model_name": "lgbm_tweedie", "horizon_days": 28, "limit": 1},
        )
        assert r28.status_code == 200, r28.text
        d28 = r28.json()
        assert d28["model_used"] == "lgbm_tweedie"
        assert d28["directly_predicted_days"] == 14
        assert d28["extrapolated_days"] == 14
        assert d28["interval_calibration_applicable"] is False
        assert d28["direct_horizon_intervals_available"] is True
        assert d28["calibrated_interval_days"] == 14
        assert d28["intervals_source"] == "model_validation_residual_quantiles_direct_days_1_to_14_only"
        s28 = d28["series"][0]
        assert len(s28["p10"]) == 28
        assert len(s28["p90"]) == 28
        assert all(v is not None for v in s28["p10"][:14])
        assert all(v is not None for v in s28["p90"][:14])
        assert all(v is None for v in s28["p10"][14:])
        assert all(v is None for v in s28["p90"][14:])

        # Seasonal Naive 7 check across 7, 14, 28d
        for h in (7, 14, 28):
            rsn = cl.get(
                f"/api/v1/datasets/{ds_id}/forecasts",
                params={"model_name": "seasonal_naive_7", "horizon_days": h, "limit": 1},
            )
            assert rsn.status_code == 200, rsn.text
            dsn = rsn.json()
            assert dsn["model_used"] == "seasonal_naive_7"
            assert dsn["direct_horizon_intervals_available"] is True
            assert dsn["calibrated_interval_days"] == dsn["directly_predicted_days"]

        # Untrained model falls back and must NOT expose intervals
        rfb = cl.get(
            f"/api/v1/datasets/{ds_id}/forecasts",
            params={"model_name": "croston_sba", "horizon_days": 14, "limit": 1},
        )
        assert rfb.status_code == 200, rfb.text
        dfb = rfb.json()
        assert dfb["fallback_used"] is True
        assert dfb["interval_calibration_applicable"] is False
        assert dfb["direct_horizon_intervals_available"] is False
        assert dfb["calibrated_interval_days"] == 0
        assert "p10" not in dfb["series"][0]
        assert "p90" not in dfb["series"][0]
