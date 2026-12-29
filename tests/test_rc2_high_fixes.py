"""Regression tests for the 6 HIGH audit fixes (Lab NaN/C34, legacy listing, timestamps, panel/matrix caps)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from optidemand.api.main import create_app
from optidemand.api.repositories.experiments import ExperimentRepository
from optidemand.api.services import forecasting as fc
from optidemand.api.services.ingestion import _calendar_dates
from optidemand.api.settings import APISettings
from optidemand.inventory.lab_server import app as lab_app


def _make_settings(tmp_path: Path) -> APISettings:
    return APISettings(
        environment="test",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        storage_dir=tmp_path / "storage",
        enable_dispatcher=False,
    )


def test_lab_server_rejects_nan_and_exposes_rc2_c34_banner():
    client = TestClient(lab_app)
    r_nan = client.post(
        "/api/optimize",
        content=b'{"budget": NaN}',
        headers={"Content-Type": "application/json"},
    )
    assert r_nan.status_code == 422

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "RC2-C34" in r_html.text
    assert "$457,680.69" in r_html.text
    assert "$484,673.72" in r_html.text


def test_calendar_dates_accepts_4digit_timestamps_and_rejects_ambiguous_or_2digit():
    # UCI-style M/D/YYYY H:MM timestamps
    s_mdy = _calendar_dates(pd.Series(["12/1/2010 8:26", "12/15/2010 14:05", "01/02/25", "20250230"]))
    assert s_mdy.iloc[0].strftime("%Y-%m-%d") == "2010-12-01"
    assert s_mdy.iloc[1].strftime("%Y-%m-%d") == "2010-12-15"
    assert pd.isna(s_mdy.iloc[2])  # 2-digit year rejected
    assert pd.isna(s_mdy.iloc[3])  # invalid calendar date rejected

    # Day-first D/M/YYYY when unambiguous (>12 in first field only)
    s_dmy = _calendar_dates(pd.Series(["15/12/2010 09:00", "01/12/2010"]))
    assert s_dmy.iloc[0].strftime("%Y-%m-%d") == "2010-12-15"
    assert s_dmy.iloc[1].strftime("%Y-%m-%d") == "2010-12-01"

    # Mixed contradictory DMY + MDY in same file rejected instead of guessing
    s_mix = _calendar_dates(pd.Series(["15/01/2025", "01/15/2025"]))
    assert s_mix.isna().all()

    # ISO timestamp with timezone
    s_iso_ts = _calendar_dates(pd.Series(["2025-03-04T18:30:00Z", "2025-03-05 07:15:22"]))
    assert s_iso_ts.iloc[0].strftime("%Y-%m-%d") == "2025-03-04"
    assert s_iso_ts.iloc[1].strftime("%Y-%m-%d") == "2025-03-05"


def test_no_valid_rows_error_lists_accepted_date_formats(tmp_path: Path):
    with TestClient(create_app(_make_settings(tmp_path))) as client:
        r = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("bad.csv", b"date,store_id,item_id,units_sold\n01/02/25,S1,I1,5\n", "text/csv")},
            data={"name": "BadDates"},
        )
        assert r.status_code == 400
        err = r.json()["error"]
        assert err["code"] == "no_valid_rows"
        assert "accepted_date_formats" in err["details"]


def test_legacy_unverified_row_does_not_poison_historical_models_listing(tmp_path: Path):
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        rows = "\n".join(f"2025-01-{d:02d},S1,I1,{d}" for d in range(1, 31))
        up = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("d.csv", f"date,store_id,item_id,units_sold\n{rows}\n".encode(), "text/csv")},
            data={"name": "LegacyList"},
        )
        ds_id = up.json()["id"]
        assert client.post(f"/api/v1/datasets/{ds_id}/train", json={"models": ["seasonal_naive_7"]}).status_code == 200

        # Insert a fake pre-RC2 unverified historical row directly
        with app.state.session_factory() as db:
            repo = ExperimentRepository(db)
            exp = repo.create_experiment(
                owner_id="local",
                dataset_id=ds_id,
                dataset_version=1,
                kind="train_models",
                config={},
            )
            repo.create_model_artifact(
                owner_id="local",
                experiment_id=exp.id,
                dataset_id=ds_id,
                dataset_version=1,
                model_name="moving_average_28",
                artifact_format="json_params",
                artifact_relpath="missing/legacy_meta.json",
                artifact_sha256="0" * 64,
                metrics={},
                feature_cols=["history_quantity"],
                train_rows=10,
            )

        # latest_only=True stays strictly fail-closed 409!
        r_strict = client.get(f"/api/v1/datasets/{ds_id}/models?version=1&latest_only=true")
        assert r_strict.status_code == 409

        # latest_only=False returns BOTH rows and tags legacy row honestly!
        r_hist = client.get(f"/api/v1/datasets/{ds_id}/models?version=1&latest_only=false")
        assert r_hist.status_code == 200
        by_name = {m["model_name"]: m for m in r_hist.json()}
        assert by_name["seasonal_naive_7"]["integrity_status"] == "verified"
        assert by_name["moving_average_28"]["integrity_status"] == "unverified_legacy"
        assert by_name["moving_average_28"]["integrity_error"]


def test_lgbm_matrix_cap_skips_when_baselines_requested(tmp_path: Path, monkeypatch):
    with TestClient(create_app(_make_settings(tmp_path))) as client:
        rows = "\n".join(f"2025-01-{d:02d},S1,I1,{d}" for d in range(1, 31))
        rows += "\n" + "\n".join(f"2025-02-{d:02d},S1,I1,{d}" for d in range(1, 20))
        up = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("d.csv", f"date,store_id,item_id,units_sold\n{rows}\n".encode(), "text/csv")},
            data={"name": "CapSkip"},
        )
        ds_id = up.json()["id"]
        monkeypatch.setattr(fc, "MAX_TRAINING_BYTES", 1024)

        # Single LGBM request still fails fast with 422
        r_only = client.post(f"/api/v1/datasets/{ds_id}/train", json={"models": ["lgbm_tweedie"]})
        assert r_only.status_code == 422 and r_only.json()["error"]["code"] == "training_matrix_too_large"

        # Mixed request skips LGBM cleanly and trains seasonal_naive_7!
        r_mix = client.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={"models": ["lgbm_tweedie", "seasonal_naive_7"]},
        )
        assert r_mix.status_code == 200
        statuses = {m["model_name"]: m["status"] for m in r_mix.json()["model_results"]}
        assert statuses["lgbm_tweedie"] == "skipped_matrix_too_large"
        assert statuses["seasonal_naive_7"] == "trained"
