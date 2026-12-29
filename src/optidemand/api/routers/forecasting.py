"""Forecasting, backtesting, calibration, and strictly isolated read-only M5 benchmark routes."""

from __future__ import annotations

import json
from datetime import date as _date
from datetime import timedelta as _timedelta
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from optidemand.api.db.base import as_utc
from optidemand.api.errors import APIError
from optidemand.api.repositories.datasets import DatasetRepository
from optidemand.api.repositories.experiments import (
    ExperimentRepository,
    resolve_published_models_dir,
)
from optidemand.api.repositories.jobs import JobRepository
from optidemand.api.schemas.forecasting import (
    BacktestRequest,
    ModelArtifactResponse,
    TrainRequest,
)
from optidemand.api.security import resolve_owner, validate_safe_id
from optidemand.api.services.forecasting import (
    explain_custom_lgbm,
    load_custom_panel,
    load_forecast_with_metadata,
    run_custom_backtest,
    train_and_evaluate_custom_models,
)

router = APIRouter(tags=["Forecasting & Benchmarks"])


def _get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def _read_m5_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise APIError(404, "benchmark_missing", f"Preserved M5 benchmark artifact missing: {path.name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"dataset_scope": "m5_official_benchmark", "read_only": True, "data": data}


@router.post("/datasets/{dataset_id}/train")
def train_models(
    dataset_id: str,
    body: TrainRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
):
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, body.version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    if body.run_async:
        job, created = JobRepository(db).submit_job(
            owner_id=owner_id,
            job_type="train_models",
            dataset_id=ds_id,
            dataset_version=ver.version,
            payload=body.model_dump(exclude={"run_async", "idempotency_key"}),
            idempotency_key=body.idempotency_key,
        )
        return JSONResponse(status_code=202 if created else 200, content={"job_id": job.id, "status": job.status})

    storage = request.app.state.storage
    if not storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
        raise APIError(409, "artifact_integrity_error", "Canonical Parquet SHA-256 mismatch.")
    vdir = storage.dataset_version_dir(owner_id, ds_id, ver.version)
    models_dir = vdir / "models"
    out = train_and_evaluate_custom_models(
        storage.resolve_safe(ver.parquet_relpath),
        models_dir,
        requested_models=list(body.models),
        horizon_days=body.horizon_days,
        validation_days=body.validation_days,
        seed=body.seed,
        num_boost_round=body.num_boost_round,
    )
    exp_repo = ExperimentRepository(db)
    exp = exp_repo.create_experiment(
        owner_id=owner_id,
        dataset_id=ds_id,
        dataset_version=ver.version,
        kind="train_models",
        config=body.model_dump(exclude={"run_async", "idempotency_key"}),
    )
    for art in out["artifacts"]:
        exp_repo.create_model_artifact(
            owner_id=owner_id,
            experiment_id=exp.id,
            dataset_id=ds_id,
            dataset_version=ver.version,
            model_name=art["model_name"],
            artifact_format=art["artifact_format"],
            artifact_relpath=storage.relpath(art["artifact_path"]),
            artifact_sha256=art["artifact_sha256"],
            metrics=art["metrics"],
            feature_cols=art["feature_cols"],
            train_rows=art["train_rows"],
        )
    summary = {k: v for k, v in out.items() if k != "artifacts"}
    summary["experiment_id"] = exp.id
    res_rec = exp_repo.create_result(
        owner_id=owner_id,
        dataset_id=ds_id,
        dataset_version=ver.version,
        experiment_id=exp.id,
        result_type="model_training",
        summary=summary,
    )
    summary["result_id"] = res_rec.id
    return summary


@router.post("/datasets/{dataset_id}/backtest")
def backtest_dataset(
    dataset_id: str,
    body: BacktestRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, body.version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    if not storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
        raise APIError(409, "artifact_integrity_error", "Canonical Parquet SHA-256 mismatch.")
    return run_custom_backtest(
        storage.resolve_safe(ver.parquet_relpath),
        models=body.models,
        horizon_days=body.horizon_days,
        n_folds=body.n_folds,
    )


@router.get("/datasets/{dataset_id}/models", response_model=list[ModelArtifactResponse])
def list_dataset_models(
    dataset_id: str,
    version: int | None = Query(None, ge=1),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> list[ModelArtifactResponse]:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    if DatasetRepository(db).get_dataset(owner_id, ds_id) is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    rows = ExperimentRepository(db).list_models(owner_id, ds_id, version=version)
    return [
        ModelArtifactResponse(
            id=r.id,
            experiment_id=r.experiment_id,
            dataset_id=r.dataset_id,
            dataset_version=r.dataset_version,
            model_name=r.model_name,
            artifact_format=r.artifact_format,
            artifact_sha256=r.artifact_sha256,
            metrics=r.metrics_json,
            feature_cols=r.feature_cols_json,
            train_rows=r.train_rows,
            created_at=as_utc(r.created_at),  # type: ignore[arg-type]
        )
        for r in rows
    ]


@router.get("/datasets/{dataset_id}/forecasts")
def get_dataset_forecasts(
    dataset_id: str,
    request: Request,
    version: int | None = Query(None, ge=1),
    model_name: str | None = Query(None),
    horizon_days: int = Query(14, ge=1, le=28),
    strict_model: bool = Query(False, description="When true, return HTTP 422 instead of falling back if model_name is unavailable."),
    strict_horizon: bool = Query(False, description="When true, return HTTP 422 if horizon_days exceeds trained_horizon_days."),
    store_id: str | None = Query(None),
    item_id: str | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    exp_repo = ExperimentRepository(db)
    vdir = storage.dataset_version_dir(owner_id, ds_id, ver.version)
    models_dir = resolve_published_models_dir(storage, exp_repo, owner_id, ds_id, ver.version, model_name, vdir / "models")
    panel = load_custom_panel(storage.resolve_safe(ver.parquet_relpath))
    fc_res = load_forecast_with_metadata(
        panel, models_dir, model_name, horizon_days, strict_model=strict_model, strict_horizon=strict_horizon
    )

    # Validate explicit store_id / item_id filters exist (avoid silently returning empty list!)
    if store_id is not None or item_id is not None:
        mask = np.ones(len(panel.meta_df), dtype=bool)
        if store_id is not None:
            mask &= panel.meta_df["store_id"].to_numpy() == store_id
        if item_id is not None:
            mask &= panel.meta_df["item_id"].to_numpy() == item_id
        if not np.any(mask):
            raise APIError(404, "sku_not_found", f"No matching series for store_id={store_id!r}, item_id={item_id!r}.")

    # Pull empirical residual quantiles ONLY when directly predicted (never calibrate extrapolated tail!)
    latest = exp_repo.get_latest_model(owner_id, ds_id, ver.version, model_name=fc_res.model_used)
    rq = ((latest.metrics_json or {}).get("calibration") or {}).get("residual_quantiles") if latest else None
    direct_d = fc_res.directly_predicted_days

    rows = []
    for i, r in enumerate(panel.meta_df.itertuples(index=False)):
        if store_id and r.store_id != store_id:
            continue
        if item_id and r.item_id != item_id:
            continue
        pv = np.round(fc_res.preds[i, :horizon_days], 3)
        entry: dict[str, Any] = {
            "store_id": str(r.store_id),
            "item_id": str(r.item_id),
            "category": str(r.category),
            "point_forecast": pv.tolist(),
        }
        if rq and direct_d > 0:
            lo_list: list[float | None] = []
            hi_list: list[float | None] = []
            for h_i in range(horizon_days):
                if h_i < direct_d:
                    q10_f = float(rq["q10"])
                    q90_f = float(rq["q90"])
                    if np.isfinite(q10_f) and np.isfinite(q90_f) and q10_f <= q90_f:
                        lo_v = round(max(float(fc_res.preds[i, h_i]) + q10_f, 0.0), 3)
                        hi_v = round(max(float(fc_res.preds[i, h_i]) + q90_f, lo_v), 3)
                        lo_list.append(lo_v)
                        hi_list.append(hi_v)
                    else:
                        lo_list.append(None)
                        hi_list.append(None)
                else:
                    # Do NOT present extrapolated tail days as independently calibrated intervals!
                    lo_list.append(None)
                    hi_list.append(None)
            entry["p10"] = lo_list
            entry["p90"] = hi_list
        rows.append(entry)
        if len(rows) >= limit:
            break

    if not rq or direct_d == 0:
        intervals_src = "unavailable_for_fallback"
    elif fc_res.extrapolated_days > 0:
        intervals_src = f"model_validation_residual_quantiles_direct_days_1_to_{direct_d}_only"
    else:
        intervals_src = "model_validation_residual_quantiles"

    origin_str = fc_res.origin_date or (panel.dates[-1] if panel.dates else None)
    horizon_dates: list[str] = []
    if origin_str:
        try:
            start_dt = _date.fromisoformat(origin_str) + _timedelta(days=1)
            horizon_dates = [(start_dt + _timedelta(days=k)).isoformat() for k in range(horizon_days)]
        except ValueError:
            horizon_dates = []

    meta_out = fc_res.as_meta()
    has_direct_intervals = bool(rq and direct_d > 0 and any(
        isinstance(e.get("p10"), list) and any(v is not None for v in e["p10"][:direct_d])
        for e in rows
    ))
    meta_out["direct_horizon_intervals_available"] = has_direct_intervals
    meta_out["calibrated_interval_days"] = int(direct_d) if has_direct_intervals else 0
    meta_out["interval_calibration_applicable"] = bool(fc_res.interval_calibration_applicable and has_direct_intervals)
    return {
        "dataset_scope": "custom_upload",
        "dataset_id": ds_id,
        "dataset_version": ver.version,
        "model_artifact_id": latest.id if latest else None,
        "dates": horizon_dates,
        **meta_out,
        "horizon_days": horizon_days,
        "intervals_source": intervals_src,
        "series": rows,
    }


@router.get("/datasets/{dataset_id}/explain")
def get_dataset_explainability(
    dataset_id: str,
    request: Request,
    version: int | None = Query(None, ge=1),
    store_id: str | None = Query(None),
    item_id: str | None = Query(None),
    horizon_step: int = Query(1, ge=1, le=28),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    """Return native LightGBM gain importance and per-SKU TreeSHAP log-link contributions for custom data."""
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    if not storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
        raise APIError(409, "artifact_integrity_error", "Canonical Parquet SHA-256 mismatch.")
    exp_repo = ExperimentRepository(db)
    latest = exp_repo.get_latest_model(owner_id, ds_id, ver.version, model_name="lgbm_tweedie")
    if latest is None or latest.artifact_format != "lgb_txt":
        return {
            "dataset_scope": "custom_upload",
            "dataset_id": ds_id,
            "dataset_version": ver.version,
            "model_artifact_id": None,
            "available": False,
            "reason": "Train LightGBM (Tweedie p=1.2) on this dataset version to inspect native feature contributions.",
        }
    if not storage.verify_sha256(latest.artifact_relpath, latest.artifact_sha256):
        raise APIError(409, "artifact_integrity_error", "LightGBM artifact SHA-256 mismatch.")
    out = explain_custom_lgbm(
        storage.resolve_safe(ver.parquet_relpath),
        storage.resolve_safe(latest.artifact_relpath),
        store_id=store_id,
        item_id=item_id,
        horizon_step=horizon_step,
    )
    out.update({
        "dataset_scope": "custom_upload",
        "dataset_id": ds_id,
        "dataset_version": ver.version,
        "model_artifact_id": latest.id,
        "experiment_id": latest.experiment_id,
    })
    return out


@router.get("/datasets/{dataset_id}/calibration")
def get_dataset_calibration(
    dataset_id: str,
    version: int | None = Query(None, ge=1),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    models = ExperimentRepository(db).list_models(owner_id, ds_id, version=ver.version)
    return {
        "dataset_scope": "custom_upload",
        "dataset_id": ds_id,
        "dataset_version": ver.version,
        "models": [
            {
                "model_name": m.model_name,
                "calibration": (m.metrics_json or {}).get("calibration"),
                "rmse": (m.metrics_json or {}).get("rmse"),
                "wmape": (m.metrics_json or {}).get("wmape"),
            }
            for m in models
        ],
    }


# ---- Strictly separate read-only official M5 benchmark endpoints ----

@router.get("/benchmarks/m5/summary")
def m5_summary(request: Request) -> dict[str, Any]:
    bd = request.app.state.settings.m5_benchmarks_dir
    return _read_m5_json(bd / "phase5_final_holdout_report.json")


@router.get("/benchmarks/m5/attribution")
def m5_attribution(request: Request) -> dict[str, Any]:
    bd = request.app.state.settings.m5_benchmarks_dir
    return _read_m5_json(bd / "phase6d_policy_attribution.json")


@router.get("/benchmarks/m5/calibration")
def m5_calibration(request: Request) -> dict[str, Any]:
    bd = request.app.state.settings.m5_benchmarks_dir
    return _read_m5_json(bd / "phase6e_ltd_calibration.json")


@router.get("/benchmarks/m5/full-scale")
def m5_full_scale(request: Request) -> dict[str, Any]:
    bd = request.app.state.settings.m5_benchmarks_dir
    return _read_m5_json(bd / "phase6d_full30k_112d.json")
