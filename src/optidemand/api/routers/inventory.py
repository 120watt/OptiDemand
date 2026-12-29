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
    to_json_safe,
)
from optidemand.api.schemas.inventory import (
    ComparisonRequest,
    ComparisonResponse,
    CustomMonteCarloRequest,
    CustomOptimizeRequest,
    CustomSimulateRequest,
    InventoryResponse,
    OptimizationResponse,
    RecommendationResponse,
    SkuRecommendRequest,
)
from optidemand.api.security import neutralize_csv_cell, resolve_owner, validate_safe_id
from optidemand.api.services.forecasting import resolve_artifacts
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


def _run_inventory(
    request: Request, db: Session, owner_id: str, dataset_id: str, body, service, result_type: str
):
    ds_id = validate_safe_id(dataset_id, "dataset_id")
    ver = DatasetRepository(db).get_version(owner_id, ds_id, body.version)
    if ver is None:
        raise APIError(404, "dataset_not_found", f"Dataset '{ds_id}' not found.")
    repo = ExperimentRepository(db)
    path, catalog, bundles = resolve_artifacts(
        request.app.state.storage,
        repo,
        ver,
        model_name=body.model_name,
        model_artifact_id=body.model_artifact_id,
        single=True,
    )
    bundle = bundles[0] if bundles else None
    has_price = bool(
        (ver.validation_report_json or {}).get("optional_columns_present", {}).get("price", False)
    )
    out = to_json_safe(service(path, bundle, body, has_price))
    simulation = isinstance(body, CustomSimulateRequest)
    if bundle and not (simulation and out["fallback_used"]):
        out.update(bundle.identity)
    else:
        out.update(
            {
                "dataset_id": ds_id,
                "dataset_version": ver.version,
                "model_name": "moving_average_28" if simulation else "seasonal_naive_7",
                "model_artifact_id": None,
                "experiment_id": None,
                "artifact_sha256": None,
                "manifest_sha256": None,
                "forecast_origin_date": out["prediction_origin"] if simulation else catalog.end,
                "trained_horizon_days": None,
                "validation_days": None,
            }
        )
    rec = repo.create_result(
        owner_id=owner_id,
        dataset_id=ds_id,
        dataset_version=ver.version,
        experiment_id=out["experiment_id"],
        result_type=result_type,
        summary=out,
    )
    return {**out, "result_id": rec.id}


@router.post("/datasets/{dataset_id}/inventory/recommend", response_model=RecommendationResponse)
def inventory_recommend(
    dataset_id: str,
    body: SkuRecommendRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    return _run_inventory(
        request, db, owner_id, dataset_id, body, recommend_sku_order, "inventory_recommendation"
    )


@router.post("/datasets/{dataset_id}/inventory/simulate", response_model=InventoryResponse)
def inventory_simulate(
    dataset_id: str,
    body: CustomSimulateRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    return _run_inventory(
        request, db, owner_id, dataset_id, body, simulate_custom_inventory, "inventory_simulation"
    )


@router.post("/datasets/{dataset_id}/inventory/monte-carlo", response_model=InventoryResponse)
def inventory_monte_carlo(
    dataset_id: str,
    body: CustomMonteCarloRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    return _run_inventory(
        request, db, owner_id, dataset_id, body, run_custom_monte_carlo, "monte_carlo"
    )


@router.post(
    "/datasets/{dataset_id}/inventory/monte-carlo/compare", response_model=ComparisonResponse
)
def compare_monte_carlo(
    dataset_id: str,
    body: ComparisonRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
):
    return _run_inventory(
        request, db, owner_id, dataset_id, body, run_custom_monte_carlo, "monte_carlo_comparison"
    )


@router.post("/datasets/{dataset_id}/inventory/optimize", response_model=OptimizationResponse)
def inventory_optimize(
    dataset_id: str,
    body: CustomOptimizeRequest,
    request: Request,
    owner_id: str = Depends(resolve_owner),
    db: Session = Depends(_get_db),
) -> dict[str, Any]:
    return _run_inventory(
        request, db, owner_id, dataset_id, body, run_custom_optimization, "budget_optimization"
    )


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


def _optimization_export(result_type: str, summary: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Only independently verified standalone or nested orders can be actionable."""
    if result_type == "full_workflow":
        summary = summary.get("optimize") if isinstance(summary.get("optimize"), dict) else {}
    elif result_type != "budget_optimization":
        return summary, True
    verified = (
        summary.get("solution_available") is True
        and summary.get("actionable_export_allowed") is True
        and (summary.get("diagnostics") or {}).get("independent_verification_passed") is True
        and summary.get("feasibility_status")
        in {"feasible_optimal_on_grid", "feasible_incumbent_timeout", "feasible_tolerance_on_grid"}
        and isinstance(summary.get("recommendations"), list)
        and bool(summary["recommendations"])
    )
    return summary, verified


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

    original = rec.summary_json or {}
    summary, allowed = _optimization_export(rec.result_type, original)
    diagnostic = mode == "diagnostic" or not allowed
    metadata = summary.get("forecast_metadata") or {}
    model = summary.get("model_name") or summary.get("model_used")
    provenance = {
        "result_id": rec.id,
        "result_type": rec.result_type,
        "export_mode": "DIAGNOSTIC_NOT_ACTIONABLE" if diagnostic else "ACTIONABLE",
        "dataset_id": rec.dataset_id,
        "dataset_version": rec.dataset_version,
        "model_name": model,
        **{
            k: summary.get(k, metadata.get(k))
            for k in (
                "model_artifact_id",
                "experiment_id",
                "artifact_sha256",
                "manifest_sha256",
                "forecast_origin_date",
                "trained_horizon_days",
                "validation_days",
            )
        },
    }
    if (
        rec.result_type == "full_workflow"
        and rec.experiment_id
        and metadata.get("trained_horizon_days")
    ):
        # The worker commits these records in the same transaction. Never substitute the latest run.
        models = ExperimentRepository(db).list_models(owner_id, rec.dataset_id, rec.dataset_version)
        row = next(
            (m for m in models if m.experiment_id == rec.experiment_id and m.model_name == model),
            None,
        )
        if row:
            provenance.update(
                model_artifact_id=row.id,
                experiment_id=row.experiment_id,
                artifact_sha256=row.artifact_sha256,
                manifest_sha256=row.metrics_json.get("manifest_sha256"),
                validation_days=row.metrics_json.get("validation_days"),
            )

    if fmt == "json":
        return Response(
            content=json.dumps(
                {
                    **provenance,
                    "summary": original,
                },
                indent=2,
            ),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{rid}.json"'},
        )

    if not allowed and mode == "actionable":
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
    if diagnostic and rec.result_type in ("full_workflow", "budget_optimization"):
        diag = summary.get("diagnostics") or {}
        rows = [
            {
                "export_mode": "DIAGNOSTIC_NOT_ACTIONABLE",
                "result_id": rec.id,
                "feasibility_status": summary.get("feasibility_status"),
                "infeasibility_class": diag.get("infeasibility_class"),
                "solver_status": diag.get("solver_status"),
                "violated_constraints": "; ".join(
                    str(x) for x in (diag.get("violated_constraints") or [])
                ),
                "max_attainable_fill_rate_within_limits": diag.get(
                    "max_attainable_fill_rate_within_limits"
                ),
                "min_required_budget_for_requested_fill": diag.get(
                    "min_required_budget_for_requested_fill"
                ),
                "min_required_budget_for_requested_fill_exact": diag.get(
                    "min_required_budget_for_requested_fill_exact"
                ),
                "min_required_budget_certified_exact": diag.get(
                    "min_required_budget_certified_exact"
                ),
                "min_required_budget_best_bound": diag.get("min_required_budget_best_bound"),
                "max_attainable_fill_certified_exact": diag.get(
                    "max_attainable_fill_certified_exact"
                ),
                "independent_verification_passed": diag.get("independent_verification_passed"),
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
        rows = [
            {
                "result_id": rec.id,
                "result_type": rec.result_type,
                "summary_json": json.dumps(summary),
            }
        ]

    rows = [{**provenance, **row} for row in rows]
    buf = io.StringIO()
    cols = list(rows[0].keys())
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: neutralize_csv_cell(v) for k, v in row.items()})
    fname = f"{rid}_DIAGNOSTIC.csv" if diagnostic else f"{rid}.csv"
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
