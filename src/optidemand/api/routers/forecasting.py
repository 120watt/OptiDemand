"""Forecasting, backtesting, calibration, and strictly isolated read-only M5 benchmark routes."""

from __future__ import annotations

import json
import math
import uuid
from datetime import date as _date
from datetime import timedelta as _timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from optidemand.api.db.base import as_utc
from optidemand.api.errors import APIError
from optidemand.api.repositories.datasets import DatasetRepository
from optidemand.api.repositories.experiments import ExperimentRepository
from optidemand.api.repositories.jobs import JobRepository
from optidemand.api.schemas.forecasting import (
    BacktestRequest,
    CalibrationResponse,
    ExplanationResponse,
    ExplanationUnavailable,
    ForecastResponse,
    ModelArtifactResponse,
    TrainRequest,
)
from optidemand.api.security import resolve_owner, validate_safe_id
from optidemand.api.services.forecasting import (
    _verified_bundle,
    explain_custom_lgbm,
    explain_custom_xgb,
    get_catalog,
    load_custom_panel,
    load_forecast_with_metadata,
    resolve_artifacts,
    run_custom_backtest,
    staged_training,
    verified_parquet,
)

router = APIRouter(tags=["Forecasting & Benchmarks"])


def _get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def _read_m5_json(
    local_path: Path,
    bundled_path: Path | None = None,
    *,
    historical_superseded: dict[str, Any] | None = None,
    correction_status: str = "immutable_frozen",
) -> dict[str, Any]:
    """Load full local M5 artifact when present; otherwise fall back to tracked aggregate summary."""
    artifact_source: str
    if local_path.exists():
        data = json.loads(local_path.read_text(encoding="utf-8"))
        artifact_source = "local_full_artifact"
        # Enrich local RC2-C34 JSON with bundled historical_superseded & UI-compatible aliases if absent.
        if bundled_path is not None and bundled_path.exists():
            bundled = json.loads(bundled_path.read_text(encoding="utf-8"))
            if "headline_cube_shapley" in data and "shapley_attribution" not in data:
                data["shapley_attribution"] = {"headline_cube": data["headline_cube_shapley"]}
            if "baseline_reconciliation" not in data and "baseline_reconciliation" in bundled:
                data["baseline_reconciliation"] = bundled["baseline_reconciliation"]
            if "historical_superseded" not in data and "historical_superseded" in bundled:
                data["historical_superseded"] = bundled["historical_superseded"]
    elif bundled_path is not None and bundled_path.exists():
        data = json.loads(bundled_path.read_text(encoding="utf-8"))
        artifact_source = "bundled_aggregate_summary"
    else:
        raise APIError(
            404,
            "benchmark_missing",
            f"Preserved M5 benchmark artifact missing: {local_path.name}",
        )
    if historical_superseded is not None and "historical_superseded" not in data:
        data["historical_superseded"] = historical_superseded
    return {
        "dataset_scope": "m5_official_benchmark",
        "read_only": True,
        "artifact_source": artifact_source,
        "computed_in_current_session": False,
        "correction_status": correction_status,
        "data": data,
    }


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
    if ver.date_min == ver.date_max:
        raise APIError(
            422, "insufficient_history", "Training requires at least two distinct calendar days."
        )
    if body.run_async:
        job, created = JobRepository(db).submit_job(
            owner_id=owner_id,
            job_type="train_models",
            dataset_id=ds_id,
            dataset_version=ver.version,
            payload=body.model_dump(exclude={"run_async", "idempotency_key"}),
            idempotency_key=body.idempotency_key,
        )
        return JSONResponse(
            status_code=202 if created else 200, content={"job_id": job.id, "status": job.status}
        )

    storage = request.app.state.storage
    path = verified_parquet(storage, ver)
    vdir = storage.dataset_version_dir(owner_id, ds_id, ver.version)
    experiment_id = f"exp_{uuid.uuid4().hex[:20]}"
    models_dir = vdir / "models" / experiment_id
    with staged_training(
        path,
        models_dir,
        requested_models=list(body.models),
        horizon_days=body.horizon_days,
        validation_days=body.validation_days,
        seed=body.seed,
        num_boost_round=body.num_boost_round,
        expected_sha256=ver.parquet_sha256,
    ) as out:
        exp_repo = ExperimentRepository(db, defer_commit=True)
        exp = exp_repo.create_experiment(
            experiment_id=experiment_id,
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
    db.commit()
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
    request: Request,
    latest_only: bool = Query(True),
    version: int | None = Query(None, ge=1),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> list[ModelArtifactResponse]:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    repo = ExperimentRepository(db)
    if latest_only:
        # Strict fail-closed verification for latest active models used by serving endpoints.
        _, _, bundles = resolve_artifacts(storage, repo, ver, latest_only=True)
        seen: set[str] = set()
        models: list[ModelArtifactResponse] = []
        for b in bundles:
            r = b.row
            models.append(
                ModelArtifactResponse(
                    **b.identity,
                    id=r.id,
                    is_latest=r.model_name not in seen,
                    integrity_status="verified",
                    validation_start_date=b.meta["validation_start_date"],
                    validation_end_date=b.meta["validation_end_date"],
                    training_rows_by_step=b.meta["training_rows_by_step"],
                    artifact_format=r.artifact_format,
                    metrics=_safe_metrics(r.metrics_json),
                    feature_cols=r.feature_cols_json,
                    train_rows=r.train_rows,
                    created_at=as_utc(r.created_at),
                )
            )
            seen.add(r.model_name)
        return models

    # Historical listing (latest_only=False): surface pre-RC2 unverified legacy rows honestly
    # instead of poisoning the entire listing with HTTP 409. Serving routes stay strictly fail-closed.
    path = verified_parquet(storage, ver)
    catalog = get_catalog(path, (ver.owner_id, ver.dataset_id, ver.version, ver.parquet_sha256))
    rows = repo.select_models(ver.owner_id, ver.dataset_id, ver.version, latest_only=False)
    seen = set()
    models = []
    for r in rows:
        is_latest = r.model_name not in seen
        seen.add(r.model_name)
        try:
            b = _verified_bundle(storage, ver, r, catalog)
            models.append(
                ModelArtifactResponse(
                    **b.identity,
                    id=r.id,
                    is_latest=is_latest,
                    integrity_status="verified",
                    validation_start_date=b.meta["validation_start_date"],
                    validation_end_date=b.meta["validation_end_date"],
                    training_rows_by_step=b.meta["training_rows_by_step"],
                    artifact_format=r.artifact_format,
                    metrics=_safe_metrics(r.metrics_json),
                    feature_cols=r.feature_cols_json,
                    train_rows=r.train_rows,
                    created_at=as_utc(r.created_at),
                )
            )
        except APIError as exc:
            models.append(
                ModelArtifactResponse(
                    dataset_id=ds_id,
                    dataset_version=ver.version,
                    model_name=r.model_name,
                    model_artifact_id=r.id,
                    experiment_id=r.experiment_id,
                    artifact_sha256=r.artifact_sha256,
                    manifest_sha256=(r.metrics_json or {}).get("manifest_sha256"),
                    forecast_origin_date=catalog.end,
                    trained_horizon_days=None,
                    validation_days=None,
                    id=r.id,
                    is_latest=is_latest,
                    integrity_status="unverified_legacy",
                    integrity_error=exc.message,
                    artifact_format=r.artifact_format,
                    metrics=_safe_metrics(r.metrics_json or {}),
                    feature_cols=r.feature_cols_json or [],
                    train_rows=r.train_rows,
                    created_at=as_utc(r.created_at),
                )
            )
    return models


def _quantiles(metrics: dict[str, Any]) -> tuple[float, float] | None:
    try:
        rq = metrics["calibration"]["residual_quantiles"]
        values = [rq[k] for k in ("q10", "q50", "q90", "q95")]
        if all(type(x) in (int, float) and math.isfinite(x) for x in values) and values == sorted(
            values
        ):
            return float(values[0]), float(values[2])
    except (KeyError, TypeError, OverflowError):
        pass
    return None


def _safe_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return metrics if _quantiles(metrics) else {**metrics, "calibration": None}


@router.get(
    "/datasets/{dataset_id}/forecasts",
    response_model=ForecastResponse,
    response_model_exclude_unset=True,
)
def get_dataset_forecasts(
    dataset_id: str,
    request: Request,
    version: int | None = Query(None, ge=1),
    model_name: str | None = Query(None),
    model_artifact_id: str | None = Query(None),
    include_extension: bool | None = Query(None),
    horizon_days: int = Query(14, ge=1, le=28),
    strict_model: bool = Query(
        False,
        description="When true, return HTTP 422 instead of falling back if model_name is unavailable.",
    ),
    strict_horizon: bool = Query(
        False,
        description="When true, return HTTP 422 if horizon_days exceeds trained_horizon_days.",
    ),
    store_id: str | None = Query(None),
    item_id: str | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    if model_name is not None:
        from optidemand.api.schemas.forecasting import SUPPORTED_MODELS

        if model_name not in SUPPORTED_MODELS:
            raise APIError(
                422,
                "invalid_model_name",
                f"Unsupported model_name '{model_name}'.",
                {"supported_models": list(SUPPORTED_MODELS)},
            )
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    path, catalog, bundles = resolve_artifacts(
        storage,
        ExperimentRepository(db),
        ver,
        single=True,
        model_name=model_name,
        model_artifact_id=model_artifact_id,
    )
    bundle = bundles[0] if bundles else None
    panel = load_custom_panel(path)
    fc = load_forecast_with_metadata(
        panel,
        None,
        model_name,
        horizon_days,
        strict_model=strict_model,
        strict_horizon=strict_horizon,
        bundle=bundle,
        include_extension=include_extension is not False,
    )
    identity = (
        bundle.identity
        if bundle
        else {
            "dataset_id": ds_id,
            "dataset_version": ver.version,
            "model_name": fc.model_used,
            "model_artifact_id": None,
            "experiment_id": None,
            "artifact_sha256": None,
            "manifest_sha256": None,
            "validation_days": None,
        }
    )
    returned = fc.preds.shape[1]
    direct = fc.directly_predicted_days
    origin = _date.fromisoformat(catalog.end)
    dates = [(origin + _timedelta(days=i + 1)).isoformat() for i in range(returned)]
    quantiles = _quantiles(bundle.row.metrics_json) if bundle else None
    eligible = [False] * returned
    if bundle and quantiles:
        for i, count in enumerate(bundle.meta["validation_samples_by_step"][:direct]):
            eligible[i] = count > 0
    rows = []
    for i, r in enumerate(panel.meta_df.itertuples(index=False)):
        if (store_id is not None and r.store_id != store_id) or (
            item_id is not None and r.item_id != item_id
        ):
            continue
        points = fc.preds[i].tolist()
        entry = {
            "store_id": str(r.store_id),
            "item_id": str(r.item_id),
            "category": str(r.category),
            "point_forecast": points,
        }
        if bundle:
            lo, hi = [None] * returned, [None] * returned
            for j, point in enumerate(points):
                if eligible[j] and quantiles:
                    lower, upper = point + quantiles[0], point + quantiles[1]
                    if math.isfinite(lower) and math.isfinite(upper) and lower <= upper:
                        lo[j], hi[j] = max(0.0, lower), max(0.0, upper)
                    else:
                        eligible[j] = False
            entry.update(p10=lo, p90=hi)
        rows.append(entry)
        if len(rows) >= limit:
            break
    if not rows:
        raise APIError(404, "sku_not_found", "No matching series.")
    calibrated = sum(eligible)
    source = "pooled_validation_residual_quantiles" if calibrated else "unavailable_for_fallback"
    if include_extension is None and calibrated == direct and 0 < direct < returned:
        source = f"model_validation_residual_quantiles_direct_days_1_to_{direct}_only"
    return {
        "dataset_scope": "custom_upload",
        **identity,
        **fc.as_meta(),
        "horizon_days": horizon_days,
        "returned_days": returned,
        "truncated_days": horizon_days - returned,
        "dates": dates,
        "point_source": ["direct"] * direct
        + ["extension" if bundle else "fallback"] * (returned - direct),
        "intervals_source": source,
        "calibrated_interval_days": calibrated,
        "direct_horizon_intervals_available": calibrated > 0,
        "interval_calibration_applicable": calibrated == returned,
        "series": rows,
    }


@router.get(
    "/datasets/{dataset_id}/explain", response_model=ExplanationResponse | ExplanationUnavailable
)
def get_dataset_explainability(
    dataset_id: str,
    request: Request,
    version: int | None = Query(None, ge=1),
    model_name: str | None = Query(None),
    store_id: str | None = Query(None),
    item_id: str | None = Query(None),
    horizon_step: int = Query(1, ge=1, le=28),
    model_artifact_id: str | None = Query(None),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    """Return native GBDT gain importance and per-SKU TreeSHAP log-link contributions for custom data."""
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    if model_name is not None and model_name not in ("xgb_tweedie", "lgbm_tweedie"):
        raise APIError(
            422,
            "invalid_model_name",
            f"Explainability supports 'xgb_tweedie' or optional 'lgbm_tweedie', got '{model_name}'.",
        )
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    repo = ExperimentRepository(db)
    path = None
    bundles = []
    if model_artifact_id is not None and model_name is None:
        path, _, bundles = resolve_artifacts(
            storage,
            repo,
            ver,
            model_name=None,
            model_artifact_id=model_artifact_id,
        )
        if bundles and bundles[0].row.model_name not in ("xgb_tweedie", "lgbm_tweedie"):
            raise APIError(
                422,
                "invalid_model_name",
                f"Explainability supports 'xgb_tweedie' or optional 'lgbm_tweedie', got '{bundles[0].row.model_name}'.",
            )
    else:
        candidates = [model_name] if model_name else ["xgb_tweedie", "lgbm_tweedie"]
        for cand in candidates:
            path, _, bundles = resolve_artifacts(
                storage,
                repo,
                ver,
                model_name=cand,
                model_artifact_id=model_artifact_id,
            )
            if bundles:
                break
    if not bundles or path is None:
        return {
            "dataset_scope": "custom_upload",
            "dataset_id": ds_id,
            "dataset_version": ver.version,
            "model_artifact_id": None,
            "available": False,
            "reason": "Train XGBoost (Tweedie p=1.2) on this dataset version to inspect native feature contributions.",
        }
    bundle = bundles[0]
    if (
        horizon_step > bundle.meta["trained_horizon_days"]
        or not bundle.meta["training_rows_by_step"][horizon_step - 1]
    ):
        raise APIError(
            422, "horizon_not_trained", "No direct training support for this horizon step."
        )
    explainer_fn = (
        explain_custom_xgb if bundle.row.model_name == "xgb_tweedie" else explain_custom_lgbm
    )
    out = explainer_fn(
        path,
        bundle.primary,
        store_id=store_id,
        item_id=item_id,
        horizon_step=horizon_step,
        saved=bundle.forecast,
    )
    return {
        "dataset_scope": "custom_upload",
        **bundle.identity,
        **out,
        "feature_schema_version": bundle.meta["feature_schema_version"],
    }


@router.get("/datasets/{dataset_id}/calibration", response_model=CalibrationResponse)
def get_dataset_calibration(
    dataset_id: str,
    request: Request,
    model_name: str | None = Query(None),
    model_artifact_id: str | None = Query(None),
    version: int | None = Query(None, ge=1),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    _, _, bundles = resolve_artifacts(
        request.app.state.storage,
        ExperimentRepository(db),
        ver,
        model_name=model_name,
        model_artifact_id=model_artifact_id,
    )
    return {
        "dataset_scope": "custom_upload",
        "dataset_id": ds_id,
        "dataset_version": ver.version,
        "models": [
            {
                **b.identity,
                "validation_start_date": b.meta["validation_start_date"],
                "validation_end_date": b.meta["validation_end_date"],
                "evaluated_sample_count": b.meta["evaluated_sample_count"],
                "calibration_method": b.meta["calibration_method"],
                "calibration": _safe_metrics(b.row.metrics_json)["calibration"],
                "rmse": b.row.metrics_json.get("rmse"),
                "wmape": b.row.metrics_json.get("wmape"),
            }
            for b in bundles
        ],
    }


# ---- Strictly separate read-only official M5 benchmark endpoints ----


@router.get("/benchmarks/m5/summary")
def m5_summary(request: Request) -> dict[str, Any]:
    s = request.app.state.settings
    return _read_m5_json(
        s.m5_benchmarks_dir / "phase5_final_holdout_report.json",
        s.bundled_benchmarks_dir / "holdout_summary.json",
        correction_status="immutable_frozen_holdout",
    )


@router.get("/benchmarks/m5/attribution")
def m5_attribution(request: Request) -> dict[str, Any]:
    """Serve RC2-C34 timing-corrected Shapley attribution as primary; preserve Phase 6 as superseded."""
    s = request.app.state.settings
    return _read_m5_json(
        s.m5_benchmarks_dir / "rc2_c34_attribution.json",
        s.bundled_benchmarks_dir / "c34_attribution_summary.json",
        correction_status="rc2_c34_corrected_primary",
    )


@router.get("/benchmarks/m5/calibration")
def m5_calibration(request: Request) -> dict[str, Any]:
    s = request.app.state.settings
    return _read_m5_json(
        s.m5_benchmarks_dir / "phase6e_ltd_calibration.json",
        s.bundled_benchmarks_dir / "calibration_summary.json",
        correction_status="retrospective_pre_fold4_calibration",
    )


@router.get("/benchmarks/m5/full-scale")
def m5_full_scale(request: Request) -> dict[str, Any]:
    """Serve RC2-C34 timing-corrected 10-store 30,490-SKU x 112d results as primary."""
    s = request.app.state.settings
    return _read_m5_json(
        s.m5_benchmarks_dir / "rc2_c34_full30k_112d.json",
        s.bundled_benchmarks_dir / "c34_full30k_112d_summary.json",
        correction_status="rc2_c34_corrected_primary",
    )
