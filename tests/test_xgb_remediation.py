"""Regression tests for CVE-2026-92786 remediation: XGBoost Tweedie runtime & optional LightGBM."""

from __future__ import annotations

import builtins
import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from optidemand.api.app import create_app
from optidemand.api.errors import APIError
from optidemand.api.services.forecasting import _load_optional_lightgbm, explain_custom_xgb
from optidemand.api.settings import APISettings
from optidemand.forecasting.hurdle import seasonal_tsb_7

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = REPO_ROOT / "samples" / "custom_retail_sample.csv"


def _settings(tmp_path: Path) -> APISettings:
    return APISettings(
        environment="test",
        database_url=f"sqlite:///{(tmp_path / 'xgb.db').as_posix()}",
        storage_dir=tmp_path / "storage",
        local_datasets_dir=tmp_path / "imports",
        samples_dir=REPO_ROOT / "samples",
        enable_dispatcher=False,
    )


def test_app_extra_excludes_lightgbm_and_uses_xgboost_cpu() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    app_deps = [d.lower() for d in extras["app"]]
    ml_deps = [d.lower() for d in extras["ml"]]
    assert not any(d.startswith("lightgbm") for d in app_deps), "lightgbm must not be in .[app]"
    assert any(d.startswith("xgboost-cpu") for d in app_deps), "xgboost-cpu must be in .[app]"
    assert any(d.startswith("xgboost-cpu") for d in ml_deps), "ml extra must match xgboost-cpu"
    assert not any(d.startswith("xgboost>=") for d in ml_deps), (
        "avoid xgboost vs xgboost-cpu collision"
    )
    assert any(d.startswith("lightgbm") for d in ml_deps), "keep lightgbm optional in .[ml]"


def test_seasonal_tsb_and_missing_lightgbm_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def block_lgb(name, *args, **kwargs):
        if name == "lightgbm" or name.startswith("lightgbm."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_lgb)
    rng = np.random.default_rng(7)
    sales = rng.poisson(2.0, size=(2, 35)).astype(np.float64)
    mask = np.ones_like(sales, dtype=bool)
    out = seasonal_tsb_7(sales, mask, np.array([0, 1]), horizon=7)
    assert out.shape == (2, 7) and np.isfinite(out).all() and (out >= 0).all()

    with pytest.raises(APIError) as exc_info:
        _load_optional_lightgbm()
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "optional_dependency_missing"
    assert "CVE-2026-92786" in exc_info.value.message


@pytest.mark.parametrize(
    "name,fmt,method",
    [
        ("xgb_tweedie", "xgb_json", "xgboost_native_gain_and_pred_contribs"),
        ("lgbm_tweedie", "lgb_txt", "lightgbm_native_gain_and_pred_contrib"),
    ],
)
def test_native_model_workflow(tmp_path: Path, name: str, fmt: str, method: str) -> None:
    if name == "lgbm_tweedie":
        pytest.importorskip("lightgbm")
    s = _settings(tmp_path)
    with TestClient(create_app(s)) as client:
        up = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")},
            data={"name": "XGB Sample"},
        )
        assert up.status_code == 201
        ds_id = up.json()["id"]

        tr = client.post(
            f"/api/v1/datasets/{ds_id}/train",
            json={
                "models": ["seasonal_naive_7", name],
                "horizon_days": 14,
                "validation_days": 14,
                "num_boost_round": 40,
            },
        )
        assert tr.status_code == 200
        tj = tr.json()
        xgb_res = next(m for m in tj["model_results"] if m["model_name"] == name)
        assert xgb_res["status"] == "trained"
        assert xgb_res["artifact_format"] == fmt
        assert math.isfinite(xgb_res["metrics"]["rmse"])
        assert f"{name}_features_used" in tj["feature_usage_disclosure"]

        fc = client.get(
            f"/api/v1/datasets/{ds_id}/forecasts", params={"model_name": name, "horizon_days": 14}
        )
        assert fc.status_code == 200
        fj = fc.json()
        assert fj["model_used"] == name
        assert fj["direct_horizon_intervals_available"] is True
        lead = fj["series"][0]

        ex = client.get(
            f"/api/v1/datasets/{ds_id}/explain",
            params={
                "model_name": name,
                "store_id": lead["store_id"],
                "item_id": lead["item_id"],
                "horizon_step": 1,
            },
        )
        assert ex.status_code == 200
        ej = ex.json()
        assert ej["available"] is True
        assert ej["model_name"] == name
        assert ej["method"] == method
        sc = ej["sku_contributions"]
        contrib_sum = sc["base_raw_margin"] + sum(
            c["contribution_margin"] for c in sc["contributions"]
        )
        assert math.isclose(contrib_sum, sc["predicted_raw_margin"], rel_tol=1e-5, abs_tol=1e-5)
        assert math.isclose(
            math.exp(sc["predicted_raw_margin"]),
            sc["saved_forecast_units"],
            rel_tol=1e-5,
            abs_tol=1e-5,
        )

        sim = client.post(
            f"/api/v1/datasets/{ds_id}/inventory/simulate",
            json={"model_name": name, "eval_days": 14},
        )
        assert sim.status_code == 200
        assert sim.json()["model_used"] == f"{name}_oof_val"
        assert sim.json()["fallback_used"] is False


def test_invalid_xgb_json(tmp_path: Path) -> None:
    # Malformed crafted booster JSON is rejected fail-closed with HTTP 409
    bad_json = tmp_path / "crafted.xgb.json"
    bad_json.write_text(
        json.dumps(
            {"learner": {"gradient_booster": {"model": {"trees": [{"left_children": [-9999999]}]}}}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(APIError) as exc_info:
        explain_custom_xgb(tmp_path / "unused.parquet", bad_json)
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "artifact_integrity_error"


def test_workflows_use_node24_actions_and_block_lightgbm_in_container() -> None:
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    rel = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    for text in (ci, rel):
        for old in (
            "actions/checkout@v4",
            "actions/setup-python@v5",
            "actions/setup-node@v4",
            "actions/upload-artifact@v4",
            "actions/download-artifact@v4",
            "docker/login-action@v3",
        ):
            assert old not in text, f"Outdated Node 20 action remains: {old}"
        assert "find_spec('lightgbm') is None" in text
