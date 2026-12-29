"""Assignment A regression tests using real uploads, native boosters and scoped DB records."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, func, select

from optidemand.api.app import create_app
from optidemand.api.db.models import Experiment, ModelArtifact, ResultRecord
from optidemand.api.errors import APIError
from optidemand.api.repositories.datasets import DatasetRepository
from optidemand.api.repositories.experiments import ExperimentRepository
from optidemand.api.repositories.jobs import JobRepository
from optidemand.api.services import analytics
from optidemand.api.services import forecasting as fc
from optidemand.api.services.worker import execute_job
from optidemand.api.settings import APISettings

BASE = "/api/v1/datasets"
LGB = "lgbm_tweedie"
SN = "seasonal_naive_7"
LAST = "last_value_naive"
IDENTITY = (
    "dataset_id",
    "dataset_version",
    "model_name",
    "model_artifact_id",
    "experiment_id",
    "artifact_sha256",
    "manifest_sha256",
    "forecast_origin_date",
    "trained_horizon_days",
    "validation_days",
)


@pytest.fixture
def client(tmp_path):
    settings = APISettings(
        environment="test",
        database_url=f"sqlite:///{tmp_path.as_posix()}/test.db",
        storage_dir=tmp_path / "storage",
        enable_dispatcher=False,
        auto_migrate=True,
    )
    with TestClient(create_app(settings)) as cl:
        yield cl


def sample(days=90, zero=False):
    rows = []
    for k, (store, item, scale, cat) in enumerate(
        [
            ("A", "001", 0.1, "B|C"),
            ("A|B", "1", 300, "C"),
            ("B", "001", 1, "C"),
            ("C", "1", 25, "D"),
        ]
    ):
        for t in range(days):
            if k == 0 and days - t in (1, 7, 14) or k == 1 and t % 17 == 0:
                continue
            rows.append(
                (
                    date(2025, 1, 1) + timedelta(days=t),
                    store,
                    item,
                    0 if zero else scale * ((t * 13 + k) % 11),
                    cat,
                )
            )
    return (
        pd.DataFrame(rows, columns=["date", "store_id", "item_id", "units_sold", "category"])
        .to_csv(index=False)
        .encode()
    )


def upload(cl, data=None, **fields):
    r = cl.post(
        BASE + "/upload",
        files={"file": ("rc.csv", data if data is not None else sample(), "text/csv")},
        data={"name": "RC2", **fields},
    )
    assert r.status_code == 201, r.text
    return BASE + "/" + r.json()["id"]


def train(cl, url, models, h=7, **extra):
    r = cl.post(
        url + "/train",
        json={
            "models": models,
            "horizon_days": h,
            "validation_days": 7,
            "num_boost_round": 20,
            **extra,
        },
    )
    assert r.status_code == (202 if extra.get("run_async") else 200), r.text
    return r.json()


def get(cl, url, **params):
    r = cl.get(url, params=params)
    assert r.status_code == 200, r.text
    return r.json()


def paths(cl, url, model):
    state = cl.app.state
    dataset = url.split("/")[-1]
    with state.session_factory() as db:
        ver = DatasetRepository(db).get_version("local", dataset, 1)
        row = ExperimentRepository(db).get_latest_model("local", dataset, 1, model)
        return state.storage.resolve_safe(ver.parquet_relpath), state.storage.resolve_safe(
            row.artifact_relpath
        )


def error(r, status, code):
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code


def test_atomic_retraining_and_failure(client, monkeypatch):
    url = upload(client)
    commits = []
    event.listen(client.app.state.engine, "commit", lambda conn: commits.append(True))
    first = train(client, url, [SN, LGB])
    assert len(commits) == 1
    _, path = paths(client, url, LGB)
    assert path.parent.name == first["experiment_id"]
    before = {p: p.read_bytes() for p in path.parent.iterdir()}
    old = get(client, url + "/forecasts")

    def fail(*args, **kwargs):
        raise APIError(422, "test_failure", "simulated failure")

    for obj, attr in [(fc, "_save_npy_atomic"), (ExperimentRepository, "create_result")]:
        with monkeypatch.context() as m:
            m.setattr(obj, attr, fail)
            error(
                client.post(url + "/train", json={"models": [LGB], "seed": 13}), 422, "test_failure"
            )
        assert get(client, url + "/forecasts") == old
        assert list(path.parent.parent.iterdir()) == [path.parent]
        with client.app.state.session_factory() as db:
            for cls, n in [(Experiment, 1), (ResultRecord, 1), (ModelArtifact, 2)]:
                assert db.scalar(select(func.count()).select_from(cls)) == n
    train(client, url, [LGB], 14, seed=123)
    assert get(client, url + "/forecasts")["trained_horizon_days"] == 14
    assert get(client, url + "/forecasts", model_artifact_id=old["model_artifact_id"]) == old
    assert all(p.read_bytes() == b for p, b in before.items())
    models = get(client, url + "/models")
    assert len(models) == 2 and all(
        m["is_latest"] and m["id"] == m["model_artifact_id"] for m in models
    )
    history = get(client, url + "/models", latest_only=False)
    assert len(history) == 3 and [r["id"] for r in history if not r["is_latest"]] == [
        old["model_artifact_id"]
    ]


def test_independent_async_runs_and_fallback(client):
    url = upload(client)
    state = client.app.state
    cfg = state.settings
    folders = []
    for name in [SN, LAST]:
        job = train(client, url, [name], run_async=True)
        with state.session_factory() as db:
            claimed, token = JobRepository(db).claim_next_queued_job(lease_sec=60)
            assert claimed.id == job["job_id"]
        assert (
            execute_job(
                job_id=job["job_id"],
                worker_token=token,
                database_url=cfg.database_url,
                storage_dir=cfg.storage_dir,
                lease_sec=60,
                environment="test",
            )
            == 0
        )
        folders.append(paths(client, url, name)[1].parent)
    assert folders[0] != folders[1]
    ser = get(client, url + "/series", include_val_pred=False, include_extension=True)
    assert ser["val_predictions"] == {} and set(ser["future_predictions"]) == {SN, LAST}
    assert get(client, url + "/forecasts")["model_name"] == SN
    sn = ser["future_predictions"][SN]
    assert sn["extension"] == dict(
        dates=get(client, url + "/forecasts")["dates"][7:],
        values=sn["values"],
        method="periodic_7d_tail_repeat",
        calibrated=False,
    )
    direct = get(client, url + "/series", model_name=SN)
    assert (
        direct["available_models"] == [SN] and "extension" not in direct["future_predictions"][SN]
    )
    assert direct["future_predictions"][SN]["truncated_days"] == 7
    fallback = get(client, url + "/forecasts", model_name=LGB)
    assert fallback["fallback_used"] and fallback["model_name"] == SN
    assert all(fallback[key] is None for key in IDENTITY[3:7])
    assert set(fallback["point_source"]) == {"fallback"}
    for route in ("series", "forecasts", "explain", "calibration"):
        error(
            client.get(url + "/" + route, params={"model_artifact_id": "mdl_missing"}),
            404,
            "artifact_not_found",
        )
        error(
            client.get(
                url + "/" + route,
                params={"model_artifact_id": sn["model_artifact_id"], "model_name": LGB},
            ),
            422,
            "artifact_model_mismatch",
        )
    other = upload(client)
    error(
        client.get(other + "/forecasts", params={"model_artifact_id": sn["model_artifact_id"]}),
        404,
        "artifact_not_found",
    )


def test_bundle_tampering_and_origins(client):
    url = upload(client)
    train(client, url, [LGB, SN])
    parquet, model = paths(client, url, LGB)
    directory = model.parent
    meta = directory / f"forecast_{LGB}_meta.json"
    val = directory / f"val_pred_{LGB}.npy"
    bad_meta = json.dumps({**json.loads(meta.read_text()), "origin_date": "bad"}).encode()
    for file, replacement in [
        (model, b"bad booster"),
        (parquet, b"bad parquet"),
        (meta, bad_meta),
        (val, b"truncated"),
        (directory / f"forecast_{LGB}.npy", (directory / f"forecast_{SN}.npy").read_bytes()),
        (directory / f"val_pred_{LGB}_meta.json", b"{}"),
        (directory / f"{LGB}_manifest.json", b"{}"),
    ]:
        original = file.read_bytes()
        file.write_bytes(replacement)
        for route in ("series", "forecasts", "explain", "calibration", "models"):
            error(client.get(url + "/" + route), 409, "artifact_integrity_error")
        file.write_bytes(original)
    # Even a re-hashed, internally inconsistent manifest must be rejected.
    manifest = directory / f"{LGB}_manifest.json"
    original = json.loads(manifest.read_text())
    for patch in (
        {"sku_keys_sha256": "0" * 64},
        {"forecast_origin_date": "bad"},
        {"n_skus": 9},
        {"feature_cols": original["feature_cols"][::-1]},
    ):
        manifest.write_text(json.dumps({**original, **patch}))
        with client.app.state.session_factory() as db:
            row = ExperimentRepository(db).get_latest_model("local", url.split("/")[-1], 1, LGB)
            row.metrics_json = {**row.metrics_json, "manifest_sha256": fc.sha256_file(manifest)}
            db.commit()
        error(client.get(url + "/forecasts"), 409, "artifact_integrity_error")


def test_native_parity_and_cross_endpoint_identity(client):
    url = upload(client)
    train(client, url, [LGB], 28)
    model = get(client, url + "/models")[0]
    aid = model["id"]
    args = {"model_artifact_id": aid}
    cal = get(client, url + "/calibration", **args)["models"][0]
    assert cal["evaluated_sample_count"] == sum(model["metrics"]["validation_samples_by_step"])
    assert cal["calibration_method"] == "pooled_validation_residual_quantiles"
    forecast = get(client, url + "/forecasts", horizon_days=28, **args)
    assert forecast["calibrated_interval_days"] == forecast["validation_days"] == 7
    assert (
        forecast["direct_horizon_intervals_available"]
        and not forecast["interval_calibration_applicable"]
    )
    assert forecast["trained_horizon_days"] == 28 and forecast["directly_predicted_days"] == 28
    parquet, path = paths(client, url, LGB)
    saved = np.load(path.parent / f"forecast_{LGB}.npy", allow_pickle=False, mmap_mode="r")
    panel = fc.load_custom_panel(parquet)
    assert panel.group_codes[0] != panel.group_codes[1]
    discrepancies = []
    for i, row in enumerate(forecast["series"]):
        assert row["p10"][7:] == row["p90"][7:] == [None] * 21
        sku = {k: row[k] for k in ("store_id", "item_id")}
        series = get(client, url + "/series", **sku, horizon_days=28, **args)
        future = series["future_predictions"][LGB]
        assert future["values"] == row["point_forecast"] == saved[i].tolist()
        for step in (1, 2, 7, 14, 21, 28):
            explanation = get(client, url + "/explain", **sku, horizon_step=step, **args)
            for entry in (cal, forecast, series["val_predictions"][LGB], future, explanation):
                assert all(entry[key] == model[key] for key in IDENTITY)
            sc = explanation["sku_contributions"]
            assert sc["target_date"] == forecast["dates"][step - 1]
            assert sc["link_function"] == "exp" and "Non-causal" in sc["note"]
            values = {r["feature"]: r["value"] for r in sc["contributions"]}
            if i == 0:
                assert all(values[k] is None for k in ("lag_1", "lag_7", "lag_14"))
            raw = sc["predicted_raw_margin"]
            additive = sc["base_raw_margin"] + sum(
                c["contribution_margin"] for c in sc["contributions"]
            )
            units = math.exp(raw)
            expected = float(saved[i, step - 1])
            assert expected == sc["saved_forecast_units"]
            assert math.isclose(additive, raw, abs_tol=1e-9, rel_tol=1e-9)
            assert math.isclose(units, expected, abs_tol=1e-6, rel_tol=1e-6)
            discrepancies.append(
                (
                    abs(additive - raw),
                    abs(additive - raw) / max(abs(raw), 1e-15),
                    abs(units - expected),
                    abs(units - expected) / expected,
                )
            )
    assert len(discrepancies) == 24
    print("RC2 SHAP n=24 max raw abs/rel, units abs/rel", np.max(discrepancies, axis=0).tolist())
    error(client.get(url + "/explain?store_id=missing"), 404, "sku_not_found")


def test_step_support_truncation_and_strict_horizon(client):
    url = upload(client, sample(40))
    train(client, url, [LGB], 28)
    model = get(client, url + "/models")[0]
    counts = model["training_rows_by_step"]
    assert counts[-2:] == [0, 0] and counts[25] > 0 and sum(counts) == model["train_rows"]
    assert model["trained_horizon_days"] == 26
    truncated = get(client, url + "/forecasts", horizon_days=28, include_extension=False)
    assert truncated["returned_days"] == 26 and truncated["truncated_days"] == 2
    assert (
        len(truncated["point_source"])
        == len(truncated["dates"])
        == len(truncated["series"][0]["p10"])
        == 26
    )
    error(
        client.get(url + "/forecasts?horizon_days=28&strict_horizon=true"),
        422,
        "horizon_not_trained",
    )
    error(client.get(url + "/explain?horizon_step=27"), 422, "horizon_not_trained")
    train(client, url, [LGB], 7)
    error(client.get(url + "/explain?horizon_step=8"), 422, "horizon_not_trained")
    assert get(client, url + "/explain", model_artifact_id=model["id"], horizon_step=8)["available"]


def test_invalid_quantiles_and_missing_validation_day(client):
    url = upload(client)
    train(client, url, [SN])
    for invalid in ({}, {"q10": "1"}, {"q10": True}, {"q10": float("nan")}, {"q10": 1, "q90": -1}):
        with client.app.state.session_factory() as db:
            r = ExperimentRepository(db).get_latest_model("local", url.split("/")[-1], 1, SN)
            rq = {**dict.fromkeys(("q10", "q50", "q90", "q95"), 0), **invalid} if invalid else {}
            r.metrics_json = {**r.metrics_json, "calibration": {"residual_quantiles": rq}}
            db.commit()
        resp = get(client, url + "/forecasts", horizon_days=7)
        assert resp["calibrated_interval_days"] == 0 and not resp["interval_calibration_applicable"]
        assert resp["series"][0]["p10"] == resp["series"][0]["p90"] == [None] * 7
        assert get(client, url + "/calibration")["models"][0]["calibration"] is None
    data = b"date,store_id,item_id,units_sold\n20250101,A,A,1\n20250130,A,A,2\n"
    sparse = upload(client, data)
    train(client, sparse, [SN])
    resp = get(client, sparse + "/forecasts", horizon_days=7)
    assert resp["calibrated_interval_days"] == 1 and resp["series"][0]["p10"][:6] == [None] * 6


def test_degenerate_training_folds_and_finite_json(client):
    one = upload(client, sample(1))
    error(client.post(one + "/train", json={}), 422, "insufficient_history")
    url = upload(client, sample(zero=True))
    result = train(client, url, [LGB, LAST, SN])
    assert result["model_results"][0]["status"] == "skipped_all_zero_labels"
    assert (
        result["best_model_by_rmse"] == LAST == train(client, url, [SN, LAST])["best_model_by_rmse"]
    )
    sparse = upload(client, b"date,store_id,item_id,units_sold\n20250101,A,A,1\n20250130,A,A,2\n")
    backtest = client.post(
        sparse + "/backtest", json={"horizon_days": 7, "n_folds": 2, "models": [SN]}
    ).json()
    metrics = backtest["folds"][0]["metrics"][SN]
    assert metrics["status"] == "skipped_empty_validation" and metrics["n"] == 0
    assert all(metrics[k] is None for k in ("mae", "rmse", "bias"))
    json.dumps([result, backtest], allow_nan=False)


def test_expansion_guard_precedes_allocation_and_batch_consistency(client, monkeypatch):
    with pytest.raises(APIError, match="14,000,000") as exc:
        fc._check_expansion(500_000 * 28)
    assert exc.value.status_code == 422
    url = upload(client)
    train(client, url, [SN])
    panel = fc.load_custom_panel(paths(client, url, SN)[0])
    x, y = fc._build_direct_lgbm_matrix(panel, 14, 50, 7)
    assert len(y) == sum(fc._step_support(panel, 14, 50, 7))
    monkeypatch.setattr(fc, "BATCH_ROWS", 13)
    xb, yb = fc._build_direct_lgbm_matrix(panel, 14, 50, 7)
    np.testing.assert_array_equal(x, xb)
    np.testing.assert_array_equal(y, yb)
    monkeypatch.setattr(fc, "MAX_TRAINING_BYTES", 1024)
    error(client.post(url + "/train", json={"models": [LGB]}), 422, "training_matrix_too_large")


@pytest.mark.parametrize("custom", [True, False])
def test_identity_safe_csv_mixed_dates_preview_upload(client, custom):
    header = "d,s,i,q" if custom else "date,store_id,item_id,units_sold"
    data = (
        header + "\n20250101,001,01,2\n2025-01-01,001,01,3\n20250101,1,1,4\n"
        "20250102,001,01,8\n01/02/25,1,1,5\n20250230,1,1,9\n"
    ).encode()
    fields = (
        {"column_mapping_json": json.dumps(dict(date="d", store_id="s", item_id="i", quantity="q"))}
        if custom
        else {}
    )
    preview = client.post(
        BASE + "/preview", files={"file": ("rc.csv", data, "text/csv")}, data=fields
    ).json()
    assert preview["preview_rows"][0]["s" if custom else "store_id"] == "001"
    assert preview["validation_summary"]["invalid_dates"] == 2
    url = upload(client, data, **fields)
    ver = get(client, url + "/versions")[0]
    assert ver["validation_report"]["invalid_dates"] == 2
    assert ver["unique_series_count"] == 2 and ver["row_count"] == 3
    ser = get(client, url + "/series", store_id="001", item_id="01")
    assert ser["dates"] == ["2025-01-01", "2025-01-02"] and ser["actual"] == [5, 8]


def test_canonical_ties_category_and_scoped_catalog(client):
    data = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=42),
            "store_id": "S",
            "item_id": "A",
            "units_sold": 0.1,
            "category": ["old"] * 41 + ["latest"],
        }
    )
    data.loc[42] = [pd.Timestamp("2025-01-01"), "S", "B", 4.2, "other"]
    url = upload(client, data.iloc[::-1].to_csv(index=False).encode())
    analytics._catalog_snapshot.cache_clear()
    for offset in (0, 1):
        assert (
            get(client, url + "/skus", offset=offset, limit=1, q="S")["items"][0]["item_id"]
            == "AB"[offset]
        )
    ser = get(client, url + "/series", store_id="S")
    assert ser["sku_meta"]["category"] == "latest" and ser["sku_meta"]["item_id"] == "A"
    assert analytics._catalog_snapshot.cache_info().misses == 1
    assert get(client, url + "/eda")["top_series"][0]["item_id"] == "A"
    train(client, url, [SN])
    pq, _ = paths(client, url, SN)
    panel = fc.load_custom_panel(pq)
    assert (
        fc.resolve_sku_idx(panel.meta_df, "S") == 0 and panel.meta_df.category.iloc[0] == "latest"
    )
    for key in [
        ("other", "id", 1, "hash"),
        ("local", "id", 1, "hash"),
        ("local", "id", 2, "hash"),
        ("local", "id", 2, "changed"),
        ("local", "different", 2, "changed"),
    ]:
        cat = analytics.get_catalog(pq, key)
        view = cat.ranked.to_pandas()
        view.loc[0, "category"] = "mutated"
        assert analytics.get_catalog(pq, key).ranked.to_pandas().category.iloc[0] == "latest"
    info = analytics._catalog_snapshot.cache_info()
    assert info.misses == 6 and info.currsize == info.maxsize == 4


def test_eda_boundary_and_disjoint_assortment(client):
    data = (
        b"date,store_id,item_id,units_sold\n20250101,A,I,1\n20250102,A,I,1\n"
        b"20250103,B,I,3\n20250104,B,I,3\n20250115,C,I,1\n"
    )
    url = upload(client, data)
    eda = get(client, url + "/eda", start_date="2025-01-05", end_date="2025-01-25")
    assert eda["within_span_coverage_pct"] == 100 and eda["requested_window_coverage_pct"] == 4.76
    cmp = get(client, url + "/eda", start_date="2025-01-03", end_date="2025-01-04")[
        "previous_period_comparison"
    ]
    assert (
        not cmp["like_for_like"]
        and cmp["matched_sku_count"] == cmp["matched_assortment_coverage_pct"] == 0
    )


def test_unrounded_ranking(client, monkeypatch):
    url = upload(client, sample(zero=True))

    def predict(model, panel, origin_t, horizon):
        return np.full((len(panel.meta_df), horizon), 1.000001 if model == SN else 1.000002)

    monkeypatch.setattr(fc, "_predict_baseline_model", predict)
    result = train(client, url, [LAST, SN])
    assert [r["metrics"]["rmse"] for r in result["model_results"]] == [1.0, 1.0]
    assert result["best_model_by_rmse"] == SN


def test_reader_is_pinned_across_retraining(client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    url = upload(client)
    train(client, url, [SN], 7)
    before = get(client, url + "/forecasts")
    selected, proceed = Event(), Event()
    verify = fc._verified_bundle

    def wait_after_selection(*args):
        selected.set()
        assert proceed.wait(15)
        return verify(*args)

    monkeypatch.setattr(fc, "_verified_bundle", wait_after_selection)
    with ThreadPoolExecutor(max_workers=1) as pool:
        reading = pool.submit(get, client, url + "/forecasts")
        try:
            assert selected.wait(10)
            train(client, url, [SN], 14)
        finally:
            proceed.set()
        assert reading.result() == before
    assert get(client, url + "/forecasts")["trained_horizon_days"] == 14


def test_half_million_rows_cache_and_expansion(tmp_path, monkeypatch):
    path = tmp_path / "panel.parquet"
    data = pd.DataFrame(
        {
            "store_id": "S",
            "item_id": np.repeat(np.arange(5000).astype(str), 100),
            "category": "A",
            "quantity": 1.0,
            "price": 1.0,
            "date": np.tile(pd.date_range("2025-01-01", periods=100), 5000),
        }
    )
    data.to_parquet(path, index=False)
    del data
    key = ("owner", "ds", 1, fc.sha256_file(path))
    first = analytics.list_dataset_skus(path, catalog_key=key)
    assert first["total"] == 5000
    with monkeypatch.context() as m:

        def fail(*args, **kwargs):
            pytest.fail("repeated read or expanded matrix allocation")

        m.setattr(pd, "read_parquet", fail)
        for offset in [0, 10, 30]:
            second = analytics.list_dataset_skus(
                path, catalog_key=key, q="2", offset=offset, limit=10
            )
            assert len(second["items"]) == 10
    monkeypatch.setattr(fc, "_build_direct_lgbm_matrix", fail)
    with pytest.raises(APIError) as exc:
        fc.train_and_evaluate_custom_models(
            path, tmp_path / "models", requested_models=[LGB], horizon_days=28
        )
    assert exc.value.code == "training_matrix_too_large" and exc.value.status_code == 422
    assert exc.value.details["expanded_rows"] == 5000 * sum(range(59, 87))
    assert not (tmp_path / "models").exists()
