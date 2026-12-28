"""Inventory planning, simulation, Monte Carlo, MILP optimization, and safe export routes."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response
from sqlalchemy.orm import Session

from optidemand.api.errors import APIError
from optidemand.api.repositories.datasets import DatasetRepository
from optidemand.api.repositories.experiments import (
    ExperimentRepository,
    resolve_published_models_dir,
    to_json_safe,
)
from optidemand.api.schemas.inventory import (
    CustomMonteCarloRequest,
    CustomOptimizeRequest,
    CustomSimulateRequest,
    SkuRecommendRequest,
)
from optidemand.api.security import neutralize_csv_cell, resolve_owner, validate_safe_id
from optidemand.api.services.inventory import (
    recommend_sku_order,
    run_custom_monte_carlo,
    run_custom_optimization,
    simulate_custom_inventory,
)

router = APIRouter(tags=["Inventory & Exports"])


def _get_db(request: Request):
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def _resolve_verified_dataset(
    request: Request,
    db: Session,
    owner_id: str,
    dataset_id: str,
    version: int | None,
    preferred_model: str | None = None,
):
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    storage = request.app.state.storage
    if not storage.verify_sha256(ver.parquet_relpath, ver.parquet_sha256):
        raise APIError(409, "artifact_integrity_error", "Canonical Parquet SHA-256 mismatch.")
    vdir = storage.dataset_version_dir(owner_id, ds_id, ver.version)
    models_dir = resolve_published_models_dir(
        storage, ExperimentRepository(db), owner_id, ds_id, ver.version, preferred_model, vdir / "models"
    )
    has_price = bool((ver.validation_report_json or {}).get("optional_columns_present", {}).get("price", False))
    return ds_id, ver, storage.resolve_safe(ver.parquet_relpath), models_dir, has_price


@router.post("/datasets/{dataset_id}/inventory/recommend")
def inventory_recommend(
    dataset_id: str,
    body: SkuRecommendRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id, ver, pq_path, models_dir, has_price = _resolve_verified_dataset(request, db, owner_id, dataset_id, body.version, body.model_name)
    out = recommend_sku_order(pq_path, models_dir, body, has_price)
    rec = ExperimentRepository(db).create_result(
        owner_id=owner_id, dataset_id=ds_id, dataset_version=ver.version, result_type="inventory_recommendation", summary=out
    )
    out["result_id"] = rec.id
    return out


@router.post("/datasets/{dataset_id}/inventory/simulate")
def inventory_simulate(
    dataset_id: str,
    body: CustomSimulateRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id, ver, pq_path, models_dir, has_price = _resolve_verified_dataset(request, db, owner_id, dataset_id, body.version, body.model_name)
    out = simulate_custom_inventory(pq_path, models_dir, body, has_price)
    rec = ExperimentRepository(db).create_result(
        owner_id=owner_id, dataset_id=ds_id, dataset_version=ver.version, result_type="inventory_simulation", summary=out
    )
    out["result_id"] = rec.id
    return out


@router.post("/datasets/{dataset_id}/inventory/monte-carlo")
def inventory_monte_carlo(
    dataset_id: str,
    body: CustomMonteCarloRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id, ver, pq_path, models_dir, has_price = _resolve_verified_dataset(request, db, owner_id, dataset_id, body.version, body.model_name)
    out = run_custom_monte_carlo(pq_path, models_dir, body, has_price)
    rec = ExperimentRepository(db).create_result(
        owner_id=owner_id, dataset_id=ds_id, dataset_version=ver.version, result_type="monte_carlo", summary=out
    )
    out["result_id"] = rec.id
    return out


@router.post("/datasets/{dataset_id}/inventory/optimize")
def inventory_optimize(
    dataset_id: str,
    body: CustomOptimizeRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id, ver, pq_path, models_dir, has_price = _resolve_verified_dataset(request, db, owner_id, dataset_id, body.version, body.model_name)
    out = to_json_safe(run_custom_optimization(pq_path, models_dir, body, has_price))
    rec = ExperimentRepository(db).create_result(
        owner_id=owner_id, dataset_id=ds_id, dataset_version=ver.version, result_type="budget_optimization", summary=out
    )
    out["result_id"] = rec.id
    return out


@router.get("/datasets/{dataset_id}/inventory/attribution")
def inventory_attribution_status(
    dataset_id: str,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    if DatasetRepository(db).get_dataset(owner_id, ds_id) is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    return {
        "dataset_scope": "custom_upload",
        "dataset_id": ds_id,
        "status": "not_generated_for_custom_dataset",
        "note": (
            "Full 2x2x2 Shapley attribution requires a multi-origin 112-day rolling panel. "
            "Use GET /api/v1/benchmarks/m5/attribution for the read-only M5 research study."
        ),
    }


@router.get("/exports/{result_id}")
def export_result(
    result_id: str,
    fmt: str = Query("json", pattern="^(json|csv)$"),
    mode: str = Query(
        "actionable",
        pattern="^(actionable|diagnostic)$",
        description="For infeasible optimization CSV exports, 'actionable' returns HTTP 409; pass 'diagnostic' for a clearly labelled non-actionable report.",
    ),
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> Response:
    rid = validate_safe_id(result_id, "result_id")
    rec = ExperimentRepository(db).get_result(owner_id, rid)
    if rec is None:
        raise APIError(404, "result_not_found", f"Result '{rid}' not found.")

    summary = rec.summary_json or {}
    # Fail-closed guard: legacy or unverified optimization records missing explicit flags are blocked!
    is_infeasible_opt = rec.result_type == "budget_optimization" and not (
        summary.get("solution_available") is True and summary.get("actionable_export_allowed") is True
    )

    if fmt == "json":
        return Response(
            content=json.dumps(
                {
                    "result_id": rec.id,
                    "result_type": rec.result_type,
                    "export_mode": "DIAGNOSTIC_NOT_ACTIONABLE" if is_infeasible_opt else mode.upper(),
                    "summary": summary,
                },
                indent=2,
            ),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{rid}.json"'},
        )

    if is_infeasible_opt and mode == "actionable":
        raise APIError(
            409,
            "optimization_infeasible",
            "Cannot export actionable order recommendations for an infeasible or unverified optimization result.",
            {
                "result_id": rid,
                "feasibility_status": summary.get("feasibility_status"),
                "diagnostics": summary.get("diagnostics"),
                "suggestion": "Retry with ?fmt=csv&mode=diagnostic to download a clearly labelled non-actionable diagnostic CSV.",
            },
        )

    # Neutralize spreadsheet formula injection on string cells (Review 015 M9) while keeping numbers numeric!
    if is_infeasible_opt:
        diag = summary.get("diagnostics") or {}
        rows = [
            {
                "export_mode": "DIAGNOSTIC_NOT_ACTIONABLE",
                "result_id": rec.id,
                "feasibility_status": summary.get("feasibility_status"),
                "infeasibility_class": diag.get("infeasibility_class"),
                "solver_status": diag.get("solver_status"),
                "violated_constraints": "; ".join(str(x) for x in (diag.get("violated_constraints") or [])),
                "max_attainable_fill_rate_within_limits": diag.get("max_attainable_fill_rate_within_limits"),
                "min_required_budget_for_requested_fill": diag.get("min_required_budget_for_requested_fill"),
                "capacity_excess_units": diag.get("capacity_excess_units"),
                "reason": diag.get("reason") or "",
                "notes": "; ".join(str(x) for x in (diag.get("moq_case_pack_notes") or [])),
            }
        ]
    elif isinstance(summary.get("recommendations"), list) and summary["recommendations"]:
        rows = summary["recommendations"]
    elif isinstance(summary.get("model_results"), list) and summary["model_results"]:
        rows = [
            {
                "model_name": r.get("model_name"),
                "status": r.get("status"),
                "rmse": (r.get("metrics") or {}).get("rmse"),
                "mae": (r.get("metrics") or {}).get("mae"),
                "wmape": (r.get("metrics") or {}).get("wmape"),
                "bias": (r.get("metrics") or {}).get("bias"),
            }
            for r in summary["model_results"]
        ]
    else:
        rows = [{"result_id": rec.id, "result_type": rec.result_type, "summary_json": json.dumps(summary)}]

    buf = io.StringIO()
    cols = list(rows[0].keys())
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: neutralize_csv_cell(v) for k, v in row.items()})
    fname = f"{rid}_DIAGNOSTIC.csv" if is_infeasible_opt else f"{rid}.csv"
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
