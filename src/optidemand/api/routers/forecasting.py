"""Forecasting, backtesting, calibration, and strictly isolated read-only M5 benchmark routes."""

from __future__ import annotations

import json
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
    load_custom_panel,
    load_or_fallback_forecast,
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
    preds, used_model, fallback = load_or_fallback_forecast(panel, models_dir, model_name, horizon_days)

    # Pull empirical residual quantiles from registered model if available
    latest = exp_repo.get_latest_model(owner_id, ds_id, ver.version, model_name=used_model)
    rq = ((latest.metrics_json or {}).get("calibration") or {}).get("residual_quantiles") if latest else None

    rows = []
    for i, r in enumerate(panel.meta_df.itertuples(index=False)):
        if store_id and r.store_id != store_id:
            continue
        if item_id and r.item_id != item_id:
            continue
        pv = np.round(preds[i, :horizon_days], 3)
        entry: dict[str, Any] = {
            "store_id": str(r.store_id),
            "item_id": str(r.item_id),
            "category": str(r.category),
            "point_forecast": pv.tolist(),
        }
        if rq:
            lo = np.round(np.maximum(preds[i, :horizon_days] + float(rq["q10"]), 0.0), 3)
            hi = np.round(np.maximum(preds[i, :horizon_days] + float(rq["q90"]), lo), 3)
            entry["p10"] = lo.tolist()
            entry["p90"] = hi.tolist()
        rows.append(entry)
        if len(rows) >= limit:
            break

    return {
        "dataset_scope": "custom_upload",
        "dataset_id": ds_id,
        "dataset_version": ver.version,
        "model_used": used_model,
        "fallback_used": fallback,
        "horizon_days": horizon_days,
        "intervals_source": "model_validation_residual_quantiles" if rq else "unavailable_for_fallback",
        "series": rows,
    }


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
