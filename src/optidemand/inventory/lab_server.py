"""Live local FastAPI backend for the Manual Checkpoint 3B Interactive Inventory Lab.

Phase 6D upgrades:
  - Preserves exact deterministic behavior on verified scenarios (`CA_1, n=25, pack=2, moq=2`).
  - Separates unconstrained reference vs constrained methods honestly (unrounded float64 checks!).
  - Supports percentage fill-rate input (`min_fill_rate_pct` 0..100%) or decimal (`min_fill_rate` 0..1)
    with explicit validation rejecting contradictory inputs.
  - Exposes 7 presets (`GET /api/optimize/presets`), rich infeasibility diagnostics, binding
    constraints & slack, tie recognition, same-grid budget trade-off curve, and Phase 6D
    attribution & MC robustness reports in `/api/overview`.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
from functools import lru_cache
from typing import Any, Literal

import numpy as np
import pandas as pd
import plotly.offline
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from optidemand.data.config import load_data_config
from optidemand.evaluation.registry import current_git_commit
from optidemand.inventory.config import (
    InventoryPolicyParams,
    apply_order_constraints,
    derive_sku_costs,
)
from optidemand.inventory.lab_ui import render_inventory_lab_html
from optidemand.inventory.monte_carlo import (
    CumulativeResidualPool,
    StressScenario,
    compute_sku_protection_plan,
    run_mc_policy_comparison,
)
from optidemand.inventory.optimizer import build_candidate_grid, compare_allocation_methods
from optidemand.inventory.policies import (
    POLICY_NAMES,
    PolicyDecisionConfig,
    compute_protection_days,
    run_policy_backtest,
)

app = FastAPI(title="OptiDemand Checkpoint 3C Inventory Lab", version="0.6.5")


def _json_safe_err(value: Any) -> Any:
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return str(value)
    if isinstance(value, Exception):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe_err(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_err(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def _safe_validation_error(_request: Any, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": _json_safe_err(exc.errors())})

OPTIMIZE_PRESETS: dict[str, dict[str, Any]] = {
    "zero_procurement": {
        "label": "Zero Procurement ($0)",
        "description": "Tests why ordering $0 remains feasible when no minimum fill floor is imposed.",
        "payload": {"store_filter": "CA_1", "n_skus": 25, "budget": 0, "min_fill_rate_pct": None, "total_capacity": None, "case_pack_size": 2, "min_order_qty": 2},
    },
    "extremely_restrictive": {
        "label": "Extremely Restrictive ($25)",
        "description": "Verified tight-budget scenario (only ~$23.10 spend feasible under MOQ=2, pack=2).",
        "payload": {"store_filter": "CA_1", "n_skus": 25, "budget": 25, "min_fill_rate_pct": None, "total_capacity": None, "case_pack_size": 2, "min_order_qty": 2},
    },
    "moderate_budget": {
        "label": "Moderate Budget ($1,500)",
        "description": "Verified mid-budget scenario (~20% of unconstrained spend).",
        "payload": {"store_filter": "CA_1", "n_skus": 25, "budget": 1500, "min_fill_rate_pct": None, "total_capacity": None, "case_pack_size": 2, "min_order_qty": 2},
    },
    "generous_budget": {
        "label": "Generous Budget ($8,000)",
        "description": "Exceeds unconstrained spend ($7,323.29); budget is non-binding.",
        "payload": {"store_filter": "CA_1", "n_skus": 25, "budget": 8000, "min_fill_rate_pct": None, "total_capacity": None, "case_pack_size": 2, "min_order_qty": 2},
    },
    "high_service": {
        "label": "High Service (95% Fill)",
        "description": "Enforces >=95% expected portfolio fill rate with adequate budget ($6,000).",
        "payload": {"store_filter": "CA_1", "n_skus": 25, "budget": 6000, "min_fill_rate_pct": 95, "total_capacity": None, "case_pack_size": 2, "min_order_qty": 2},
    },
    "restrictive_capacity": {
        "label": "Restrictive Capacity (4,500 units)",
        "description": "Opening stock is 4,088 units — only 412 inbound units fit total warehouse capacity.",
        "payload": {"store_filter": "CA_1", "n_skus": 25, "budget": 5000, "min_fill_rate_pct": None, "total_capacity": 4500, "case_pack_size": 2, "min_order_qty": 2},
    },
    "infeasible_scenario": {
        "label": "Demonstrably Infeasible ($25 + 95% Fill)",
        "description": "Verified infeasible scenario triggering minimum-budget & max-attainable-fill diagnostics.",
        "payload": {"store_filter": "CA_1", "n_skus": 25, "budget": 25, "min_fill_rate_pct": 95, "total_capacity": None, "case_pack_size": 2, "min_order_qty": 2},
    },
}


_LOG = logging.getLogger(__name__)


def _read_optional_json(path, errors: dict[str, str] | None = None) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object at root.")
        return data
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        _LOG.warning("Failed to read optional report %s: %s", path.name, exc)
        if errors is not None:
            errors[path.name] = str(exc)
        return None


def _load_reports(bench_dir, manifests_dir=None, roll_dir=None) -> tuple[dict[str, Any], dict[str, str]]:
    errors: dict[str, str] = {}
    p5_full = _read_optional_json(bench_dir / "phase5_final_holdout_report.json", errors)
    p5_compact = None
    if p5_full:
        p5_compact = {
            "frozen_manifest_commit": p5_full.get("frozen_manifest_commit"),
            "holdout_period": p5_full.get("holdout_period"),
            "inference_time_sec_all30_models": p5_full.get("inference_time_sec_all30_models"),
            "leaderboard_top": (p5_full.get("leaderboard_all10_holdout") or [])[:5],
        }
    roll_sum = None
    if roll_dir is not None:
        rm = _read_optional_json(roll_dir / "rolling_forecast_manifest.json", errors)
        if rm:
            roll_sum = {
                "stores": rm.get("stores"),
                "n_skus": rm.get("n_skus"),
                "sim_days": rm.get("sim_days"),
                "retrain_origins": rm.get("retrain_origins"),
                "weekly_origins_count": len(rm.get("weekly_origins") or []),
                "baselines_sec": rm.get("baselines_sec"),
                "shard_count": rm.get("shard_count"),
                "max_shard_peak_rss_mb": rm.get("max_shard_peak_rss_mb"),
                "total_shard_duration_sec": rm.get("total_shard_duration_sec"),
                "oof_168_metrics": rm.get("oof_168_metrics"),
            }
    recon = _read_optional_json(manifests_dir / "m5_phase2c_reconciliation.json", errors) if manifests_dir is not None else None
    reports = {
        "app_meta": {
            "current_app_commit": current_git_commit(),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count_logical": os.cpu_count(),
        },
        "phase6a": json.loads((bench_dir / "phase6a_inventory_simulation.json").read_text(encoding="utf-8")),
        "phase6b": json.loads((bench_dir / "phase6b_monte_carlo.json").read_text(encoding="utf-8")),
        "phase6c": json.loads((bench_dir / "phase6c_budget_optimization.json").read_text(encoding="utf-8")),
        "resources": json.loads((bench_dir / "phase6_resources.json").read_text(encoding="utf-8")),
        "phase6d_attribution": _read_optional_json(bench_dir / "phase6d_policy_attribution.json", errors),
        "phase6d_mc_audit": _read_optional_json(bench_dir / "phase6d_mc_robustness_audit.json", errors),
        "phase6e_ltd_calibration": _read_optional_json(bench_dir / "phase6e_ltd_calibration.json", errors),
        "phase6d_full30k": (
            _read_optional_json(bench_dir / "phase6d_full30k_112d.json", errors)
            or _read_optional_json(bench_dir / "phase6d_full30k_112d_readiness.json", errors)
        ),
        "phase6d_full30k_readiness": _read_optional_json(bench_dir / "phase6d_full30k_112d_readiness.json", errors),
        "phase6d_full30k_progress": _read_optional_json(bench_dir / "phase6d_full30k_112d_progress.json", errors),
        "rc2_c34_full30k": _read_optional_json(bench_dir / "rc2_c34_full30k_112d.json", errors),
        "rc2_c34_attribution": _read_optional_json(bench_dir / "rc2_c34_attribution.json", errors),
        "rc2_c34_timing_notice": (
            "RC2-C34 timing correction: frozen Phase 6 M5 scripts indexed weekly forecasts 7 days early "
            "(weekly[t // 7] -> d_1802..d_1814 instead of d_1809..d_1821 at review d_1808; no future-target leakage). "
            "Frozen phase6* reports below are preserved unaltered; see rc2_c34_full30k and rc2_c34_attribution "
            "for the separately versioned corrected EOD (t+1)//7 recomputation."
        ),
        "dataset_reconciliation": recon,
        "phase5_holdout_summary": p5_compact,
        "rolling_manifest_summary": roll_sum,
    }
    return reports, errors


@lru_cache(maxsize=1)
def _load_state() -> dict[str, Any]:
    cfg = load_data_config()
    roll_dir = cfg.root / "data" / "interim" / "phase6_rolling"
    bench_dir = cfg.benchmarks_dir

    meta_df = pd.read_parquet(roll_dir / "meta_sub3.parquet").reset_index(drop=True)
    y_sim = np.load(roll_dir / "y_sim_168.npy").astype(np.float64)
    prices = np.load(roll_dir / "origin_prices_d1745.npy").astype(np.float64)
    hist_mean = np.load(roll_dir / "hist_mean_d1745.npy").astype(np.float64)
    hist_std = np.load(roll_dir / "hist_std_d1745.npy").astype(np.float64)
    regimes = np.load(roll_dir / "regimes_d1745.npy", allow_pickle=False).astype(str)
    w_lgbm = np.load(roll_dir / "weekly_lgbm.npy").astype(np.float64)
    w_ma28 = np.load(roll_dir / "weekly_ma28.npy").astype(np.float64)
    w_sn7 = np.load(roll_dir / "weekly_snaive7.npy").astype(np.float64)
    w_stsb = np.load(roll_dir / "weekly_stsb7.npy").astype(np.float64)
    tsb_path = roll_dir / "weekly_tsb.npy"
    w_tsb = np.load(tsb_path).astype(np.float64) if tsb_path.exists() else None
    if w_tsb is not None and w_tsb.shape != w_lgbm.shape:
        w_tsb = None
    oof_lgbm_168 = np.load(roll_dir / "oof_lgbm_168.npy").astype(np.float64)

    pool_112 = CumulativeResidualPool(
        y_sim[:, :112], oof_lgbm_168[:, :112],
        store_ids=meta_df["store_id"].to_numpy(),
        regimes=regimes,
    )
    pool_140 = CumulativeResidualPool(
        y_sim[:, :140], oof_lgbm_168[:, :140],
        store_ids=meta_df["store_id"].to_numpy(),
        regimes=regimes,
    )
    key_map = {
        (str(meta_df.iloc[i]["store_id"]), str(meta_df.iloc[i]["item_id"])): i
        for i in range(len(meta_df))
    }

    return {
        "meta_df": meta_df,
        "key_map": key_map,
        "y_sim": y_sim,
        "prices": prices,
        "hist_mean": hist_mean,
        "hist_std": hist_std,
        "regimes": regimes,
        "w_lgbm": w_lgbm,
        "w_ma28": w_ma28,
        "w_sn7": w_sn7,
        "w_stsb": w_stsb,
        "w_tsb": w_tsb,
        "pool_112": pool_112,
        "pool_140": pool_140,
        "active_order": np.argsort(-hist_mean),
        "bench_dir": bench_dir,
        "manifests_dir": cfg.manifests_dir,
        "roll_dir": roll_dir,
    }


def _make_sku_provider(weekly_arr: np.ndarray, idx: int, start_week: int = 16):
    def _prov(t: int, h: int) -> np.ndarray:
        w = min(max(start_week + (t // 7), 0), weekly_arr.shape[0] - 1)
        mat = weekly_arr[w, idx : idx + 1, :]
        if h <= mat.shape[1]:
            return mat[:, :h]
        return np.tile(mat[:, -7:], (1, int(np.ceil(h / 7))))[:, :h]

    return _prov


def _make_frozen_origin_sku_provider(weekly_arr: np.ndarray, idx: int, origin_week: int = 20):
    arr = weekly_arr[origin_week, idx : idx + 1, :28]
    h_max = arr.shape[1]

    def _prov(t: int, h: int) -> np.ndarray:
        rem = h_max - t
        if rem >= h:
            return arr[:, t : t + h]
        parts = []
        if rem > 0:
            parts.append(arr[:, t:])
        need = h - max(rem, 0)
        parts.append(np.tile(arr[:, -7:], (1, int(np.ceil(need / 7))))[:, :need])
        return np.concatenate(parts, axis=1)

    return _prov


class SkuPlanRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    store_id: Literal["CA_1", "TX_2", "WI_2"] = "CA_1"
    item_id: str
    policy_name: str = "lgbm_uncertainty_aware"
    mode: Literal["lost_sales", "backorder"] = "lost_sales"
    current_inventory: float = Field(default=25.0, ge=0.0)
    outstanding_orders: float = Field(default=0.0, ge=0.0)
    lead_time_days: int = Field(default=7, ge=0, le=21)
    review_period_days: int = Field(default=7, ge=1, le=14)
    target_service_level: float = Field(default=0.90, gt=0.01, lt=0.999)
    target_fill_rate: float | None = Field(default=0.95, gt=0.01, lt=0.999)
    assumed_gross_margin: float = Field(default=0.30, ge=0.05, lt=0.90)
    annual_holding_rate: float = Field(default=0.25, ge=0.0, le=2.0)
    fixed_ordering_cost: float = Field(default=2.0, ge=0.0)
    lost_margin_multiplier: float = Field(default=1.0, ge=0.0, le=10.0)
    min_order_qty: int = Field(default=0, ge=0)
    case_pack_size: int = Field(default=1, ge=1)
    max_storage_capacity: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _check_protection_horizon(self) -> SkuPlanRequest:
        p_days = compute_protection_days(self.lead_time_days, self.review_period_days)
        if p_days > 28:
            raise ValueError(f"Protection period P = R + max(L-1, 0) = {p_days} exceeds 28-day forecast horizon.")
        return self


class MonteCarloRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    store_id: Literal["CA_1", "TX_2", "WI_2"] = "CA_1"
    item_id: str
    mode: Literal["lost_sales", "backorder"] = "lost_sales"
    current_inventory: float = Field(default=25.0, ge=0.0)
    lead_time_days: int = Field(default=7, ge=0, le=21)
    review_period_days: int = Field(default=7, ge=1, le=14)
    target_service_level: float = Field(default=0.90, gt=0.01, lt=0.999)
    demand_multiplier: float = Field(default=1.0, gt=0.1, le=3.0)
    lead_time_delta_days: int = Field(default=0, ge=-5, le=14)
    variable_delay: bool = False
    holding_cost_multiplier: float = Field(default=1.0, ge=0.1, le=5.0)
    shortage_penalty_multiplier: float = Field(default=1.0, ge=0.1, le=5.0)
    n_paths: int = Field(default=200, ge=20, le=1000)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @model_validator(mode="after")
    def _check_effective_protection(self) -> MonteCarloRequest:
        eff_lt = self.lead_time_days + self.lead_time_delta_days
        if eff_lt < 0:
            raise ValueError(f"Effective lead time (L + delta = {eff_lt}) must be >= 0.")
        max_delay = 3 if self.variable_delay else 0
        p_days = compute_protection_days(eff_lt + max_delay, self.review_period_days)
        if p_days > 28:
            suffix = " including max variable delay (+3d)" if self.variable_delay else ""
            raise ValueError(f"Max realizable protection period P = {p_days}{suffix} exceeds 28-day forecast horizon.")
        return self


class OptimizeRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    budget: float = Field(default=2500.0, ge=0.0)
    n_skus: int = Field(default=100, ge=5, le=1000)
    total_capacity: float | None = Field(default=None, ge=0.0)
    # Accept EITHER percentage (preferred UI input 0..100) OR decimal (0..1 API compatibility)
    min_fill_rate_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    min_fill_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    lead_time_days: int = Field(default=7, ge=0, le=21)
    review_period_days: int = Field(default=7, ge=1, le=14)
    fixed_ordering_cost: float = Field(default=2.0, ge=0.0)
    min_order_qty: int = Field(default=2, ge=0)
    case_pack_size: int = Field(default=2, ge=1)
    assumed_gross_margin: float = Field(default=0.30, ge=0.05, lt=0.90)
    store_filter: Literal["ALL", "CA_1", "TX_2", "WI_2"] = "ALL"

    @model_validator(mode="after")
    def _validate_all(self) -> OptimizeRequest:
        p_days = compute_protection_days(self.lead_time_days, self.review_period_days)
        if p_days > 28:
            raise ValueError(f"Protection period P = {p_days} exceeds 28-day forecast horizon.")
        if self.min_fill_rate is not None and self.min_fill_rate_pct is not None:
            if abs(self.min_fill_rate * 100.0 - self.min_fill_rate_pct) > 1e-4:
                raise ValueError("Provide either min_fill_rate_pct (0-100) or min_fill_rate (0-1), not conflicting values.")
        return self

    def resolved_min_fill_rate(self) -> float | None:
        if self.min_fill_rate_pct is not None:
            return float(self.min_fill_rate_pct) / 100.0
        if self.min_fill_rate is not None:
            return float(self.min_fill_rate)
        return None


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(render_inventory_lab_html())


@app.get("/static/plotly.min.js")
def plotly_js() -> Response:
    js = plotly.offline.get_plotlyjs()
    return Response(content=js, media_type="application/javascript")


_DOWNLOAD_ALLOWLIST: dict[str, str] = {
    "phase6a": "phase6a_inventory_simulation.json",
    "phase6b": "phase6b_monte_carlo.json",
    "phase6c": "phase6c_budget_optimization.json",
    "phase6d_attribution": "phase6d_policy_attribution.json",
    "phase6d_mc_audit": "phase6d_mc_robustness_audit.json",
    "phase6e_ltd_calibration": "phase6e_ltd_calibration.json",
    "phase6d_full30k": "phase6d_full30k_112d.json",
    "phase6d_full30k_readiness": "phase6d_full30k_112d_readiness.json",
    "phase6d_full30k_progress": "phase6d_full30k_112d_progress.json",
    "resources": "phase6_resources.json",
    "phase5_holdout": "phase5_final_holdout_report.json",
}


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    st = _load_state()
    reports, report_errors = _load_reports(st["bench_dir"], st["manifests_dir"], st["roll_dir"])
    if report_errors:
        reports["report_errors"] = report_errors
    return reports


@app.get("/api/full-scale-progress")
def api_full_scale_progress() -> dict[str, Any]:
    st = _load_state()
    bd = st["bench_dir"]
    errs: dict[str, str] = {}
    return {
        "progress": _read_optional_json(bd / "phase6d_full30k_112d_progress.json", errs),
        "readiness": _read_optional_json(bd / "phase6d_full30k_112d_readiness.json", errs),
        "complete": _read_optional_json(bd / "phase6d_full30k_112d.json", errs) is not None,
    }


@app.get("/api/download/{report_name}")
def api_download_report(report_name: str) -> Response:
    if report_name == "dataset_reconciliation":
        path = _load_state()["manifests_dir"] / "m5_phase2c_reconciliation.json"
        fname = path.name
    elif report_name in _DOWNLOAD_ALLOWLIST:
        fname = _DOWNLOAD_ALLOWLIST[report_name]
        path = _load_state()["bench_dir"] / fname
    else:
        raise HTTPException(status_code=404, detail=f"Unknown downloadable report: {report_name}")
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Report not generated yet: {fname}")
    return Response(
        content=path.read_text(encoding="utf-8"),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/api/optimize/presets")
def api_optimize_presets() -> dict[str, Any]:
    return {"presets": OPTIMIZE_PRESETS}


@app.get("/api/skus")
def api_skus(
    store: str = Query("CA_1"),
    cat: str = Query("ALL"),
    q: str = Query(""),
    limit: int = Query(150, ge=10, le=500),
) -> dict[str, Any]:
    st = _load_state()
    df = st["meta_df"]
    mask = np.ones(len(df), dtype=bool)
    if store != "ALL":
        mask &= df["store_id"].to_numpy() == store
    if cat != "ALL":
        mask &= df["cat_id"].to_numpy() == cat
    if q.strip():
        ql = q.strip().upper()
        mask &= np.array([ql in str(x).upper() for x in df["item_id"].to_numpy()])
    idxs = np.flatnonzero(mask)
    idxs = idxs[np.argsort(-st["hist_mean"][idxs])][:limit]
    items = [
        {
            "store_id": str(df.iloc[i]["store_id"]),
            "item_id": str(df.iloc[i]["item_id"]),
            "dept_id": str(df.iloc[i]["dept_id"]),
            "cat_id": str(df.iloc[i]["cat_id"]),
            "regime": str(st["regimes"][i]),
            "mean_daily_90d": round(float(st["hist_mean"][i]), 3),
            "retail_price": round(float(st["prices"][i]), 2),
        }
        for i in idxs
    ]
    return {"count": int(np.sum(mask)), "items": items}


@app.post("/api/sku-plan")
def api_sku_plan(req: SkuPlanRequest) -> dict[str, Any]:
    st = _load_state()
    key = (req.store_id, req.item_id)
    if key not in st["key_map"]:
        raise HTTPException(status_code=404, detail=f"SKU {key} not found in 3-store panel.")
    if req.policy_name not in POLICY_NAMES:
        raise HTTPException(status_code=400, detail=f"Invalid policy_name: {req.policy_name}")
    idx = st["key_map"][key]

    params = InventoryPolicyParams(
        mode=req.mode,
        lead_time_days=req.lead_time_days,
        review_period_days=req.review_period_days,
        review_offset=0,
        target_service_level=req.target_service_level,
        assumed_gross_margin=req.assumed_gross_margin,
        annual_holding_rate=req.annual_holding_rate,
        fixed_ordering_cost=req.fixed_ordering_cost,
        lost_margin_multiplier=req.lost_margin_multiplier,
        min_order_qty=req.min_order_qty,
        case_pack_size=req.case_pack_size,
        max_storage_capacity=req.max_storage_capacity,
        warm_up_days=0,
    )
    p_days = compute_protection_days(req.lead_time_days, req.review_period_days)
    costs = derive_sku_costs(float(st["prices"][idx]), params)

    w_start = 20
    pool = st["pool_140"]
    yhat_p_all = np.sum(np.maximum(st["w_lgbm"][w_start, :, :p_days], 0.0), axis=1)
    d_samples_all = pool.sample_protection_demand(yhat_p_all, protection_days=p_days, n_paths=1000, seed=42)
    d_samp_sku = d_samples_all[idx]

    inv_pos = float(req.current_inventory) + float(req.outstanding_orders)
    plan = compute_sku_protection_plan(
        d_samp_sku,
        inventory_position=inv_pos,
        target_cycle_sl=req.target_service_level,
        target_fill_rate=req.target_fill_rate,
        min_order_qty=req.min_order_qty,
        case_pack_size=req.case_pack_size,
    )
    rec_pre_cap = float(plan["recommended_order_qty"])
    rec_post_cap = float(
        apply_order_constraints(
            np.array([plan["raw_recommended_order_qty"]], dtype=np.float64),
            np.array([float(req.current_inventory)], dtype=np.float64),
            np.array([float(req.outstanding_orders)], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            params,
        )[0]
    )
    plan["recommended_order_qty_pre_capacity"] = round(rec_pre_cap, 4)
    plan["recommended_order_qty"] = round(rec_post_cap, 4)
    plan["capacity_clamped"] = bool(rec_post_cap < rec_pre_cap - 1e-9)
    # Recompute post-order shortage metrics from the FINAL capacity-constrained order quantity!
    plan["shortage_prob_after_order_pre_cap"] = plan["shortage_prob_after_order"]
    plan["expected_shortage_after_order_pre_cap"] = plan["expected_shortage_after_order"]
    post_pos_final = float(req.current_inventory) + float(req.outstanding_orders) + rec_post_cap
    plan["shortage_prob_after_order"] = round(float(np.mean(d_samp_sku > post_pos_final + 1e-9)), 4)
    plan["expected_shortage_after_order"] = round(float(np.mean(np.maximum(d_samp_sku - post_pos_final, 0.0))), 4)
    plan["capacity_note"] = (
        f"Clamped from {rec_pre_cap:.1f} to {rec_post_cap:.1f} due to storage cap ({req.max_storage_capacity})."
        if plan["capacity_clamped"]
        else ("Within storage capacity." if req.max_storage_capacity is not None else "No storage cap set.")
    )

    # Structured constraint & step-by-step adjustment breakdown for Product Planner UI (Part 2)
    raw_q = float(plan["raw_recommended_order_qty"])
    after_moq = max(raw_q, float(req.min_order_qty)) if (raw_q > 0.0 and req.min_order_qty > 0) else raw_q
    after_pack = float(np.ceil(after_moq / req.case_pack_size - 1e-12) * req.case_pack_size) if (after_moq > 0.0 and req.case_pack_size > 1) else after_moq
    headroom = None if req.max_storage_capacity is None else max(0.0, float(req.max_storage_capacity) - float(req.current_inventory) - float(req.outstanding_orders))
    s_csl = float(plan["order_up_to_cycle_sl"])
    s_fill = float(plan["order_up_to_fill_rate"]) if plan.get("order_up_to_fill_rate") is not None else None
    if s_fill is None:
        binding_svc = "cycle_service_level_only"
    elif abs(s_csl - s_fill) <= 1e-6:
        binding_svc = "tied"
    elif s_fill > s_csl:
        binding_svc = "fill_rate"
    else:
        binding_svc = "cycle_service_level"
    plan["binding_service_constraint"] = binding_svc
    plan["adjustments"] = {
        "raw_order_qty": round(raw_q, 4),
        "after_moq_qty": round(after_moq, 4),
        "moq_applied": bool(after_moq > raw_q + 1e-9),
        "after_case_pack_qty": round(after_pack, 4),
        "case_pack_applied": bool(after_pack > after_moq + 1e-9),
        "after_capacity_qty": round(rec_post_cap, 4),
        "capacity_applied": bool(rec_post_cap < after_pack - 1e-9),
        "available_capacity_headroom": round(headroom, 2) if headroom is not None else None,
        "min_order_qty": int(req.min_order_qty),
        "case_pack_size": int(req.case_pack_size),
        "max_storage_capacity": req.max_storage_capacity,
    }

    hist_cnt, hist_edges = np.histogram(d_samp_sku, bins=24)

    d_56 = st["y_sim"][idx : idx + 1, 112:168]
    providers = {
        "ma28": _make_sku_provider(st["w_ma28"], idx, start_week=16),
        "snaive7": _make_sku_provider(st["w_sn7"], idx, start_week=16),
        "lgbm": _make_sku_provider(st["w_lgbm"], idx, start_week=16),
        "stsb7": _make_sku_provider(st["w_stsb"], idx, start_week=16),
    }

    def _emp_ss_sku(t: int, pdays: int, sl: float) -> np.ndarray:
        active_pool = st["pool_112"] if t < 28 else st["pool_140"]
        yc = np.sum(np.maximum(providers["lgbm"](t, pdays), 0.0), axis=1)
        return np.array([active_pool.empirical_safety_stock_quantile(pdays, sl, np.where(np.arange(len(yhat_p_all)) == idx, yc[0], yhat_p_all))[idx]])

    init_pipe = None
    if req.outstanding_orders > 0:
        arr_d = min(max(1, req.lead_time_days // 2), 14)
        init_pipe = np.zeros((1, arr_d + 1), dtype=np.float64)
        init_pipe[0, arr_d] = float(req.outstanding_orders)

    sim_res = run_policy_backtest(
        policy_name=req.policy_name,
        demand=d_56,
        retail_prices=np.array([float(st["prices"][idx])]),
        params=params,
        hist_daily_mean=np.array([float(st["hist_mean"][idx])]),
        hist_daily_std=np.array([float(st["hist_std"][idx])]),
        forecast_providers=providers,
        cum_error_quantile_fn=_emp_ss_sku,
        initial_on_hand=np.array([float(req.current_inventory)]),
        initial_pipeline=init_pipe,
        decision_cfg=PolicyDecisionConfig(policy_name=req.policy_name),
        record_sku_traces=True,
    )
    tr = sim_res["traces"]
    ledger = [
        {
            "day": int(1858 + t),
            "open_oh": round(float(tr["opening_on_hand"][0, t]), 2),
            "receipts": round(float(tr["receipts_scheduled"][0, t] + tr["receipts_same_day"][0, t]), 2),
            "demand": round(float(tr["demand"][0, t]), 2),
            "fulfilled_imm": round(float(tr["fulfilled_immediate"][0, t]), 2),
            "fulfilled_bo": round(float(tr["fulfilled_backorder"][0, t]), 2),
            "lost_sales": round(float(tr["lost_sales"][0, t]), 2),
            "new_bo": round(float(tr["new_backorder"][0, t]), 2),
            "order_qty": round(float(tr["order_qty"][0, t]), 2),
            "close_oh": round(float(tr["closing_on_hand"][0, t]), 2),
            "close_oo": round(float(tr["closing_on_order"][0, t]), 2),
            "close_bo": round(float(tr["closing_backorder"][0, t]), 2),
            "inv_pos": round(float(tr["inventory_position_post"][0, t]), 2),
            "hold_cost": round(float(tr["holding_cost"][0, t]), 3),
            "ord_cost": round(float(tr["ordering_cost"][0, t]), 2),
            "short_cost": round(float(tr["shortage_cost"][0, t] + tr["backorder_cost"][0, t]), 2),
        }
        for t in range(56)
    ]

    row = st["meta_df"].iloc[idx]
    return {
        "sku": {
            "store_id": str(row["store_id"]),
            "item_id": str(row["item_id"]),
            "dept_id": str(row["dept_id"]),
            "cat_id": str(row["cat_id"]),
            "regime": str(st["regimes"][idx]),
            "retail_price": round(float(st["prices"][idx]), 2),
            "assumed_unit_cost": round(float(costs.unit_cost[0]), 2),
            "holding_per_unit_day": round(float(costs.holding_per_day[0]), 5),
            "lost_sale_penalty": round(float(costs.lost_sale_penalty[0]), 3),
        },
        "protection_period_days": p_days,
        "protection_formula": f"P = R + max(L - 1, 0) = {req.review_period_days} + max({req.lead_time_days} - 1, 0) = {p_days} days",
        "origin_d": 1885,
        "history_56d": {
            "days": list(range(1830, 1886)),
            "actual": [round(float(x), 2) for x in st["y_sim"][idx, 84:140]],
        },
        "forecasts_28d": {
            "days": list(range(1886, 1914)),
            "actual": [round(float(x), 2) for x in st["y_sim"][idx, 140:168]],
            "lgbm": [round(float(x), 3) for x in st["w_lgbm"][20, idx, :28]],
            "snaive7": [round(float(x), 3) for x in st["w_sn7"][20, idx, :28]],
            "ma28": [round(float(x), 3) for x in st["w_ma28"][20, idx, :28]],
            "stsb7": [round(float(x), 3) for x in st["w_stsb"][20, idx, :28]],
            **(
                {"tsb": [round(float(x), 3) for x in st["w_tsb"][20, idx, :28]]}
                if st.get("w_tsb") is not None
                else {}
            ),
        },
        "ltd_histogram": {"counts": [int(c) for c in hist_cnt], "edges": [round(float(e), 2) for e in hist_edges]},
        "plan": plan,
        "sim_metrics": sim_res["metrics"],
        "final_thresholds": sim_res["final_thresholds"],
        "ledger_56d": ledger,
    }


@app.post("/api/monte-carlo")
def api_monte_carlo(req: MonteCarloRequest) -> dict[str, Any]:
    st = _load_state()
    key = (req.store_id, req.item_id)
    if key not in st["key_map"]:
        raise HTTPException(status_code=404, detail=f"SKU {key} not found.")
    idx = st["key_map"][key]
    params = InventoryPolicyParams(
        mode=req.mode,
        lead_time_days=req.lead_time_days,
        review_period_days=req.review_period_days,
        target_service_level=req.target_service_level,
        warm_up_days=0,
    )
    scen = StressScenario(
        name="custom_interactive",
        description="User-configured live stress scenario",
        synthetic_stress=(
            req.demand_multiplier != 1.0
            or req.lead_time_delta_days != 0
            or req.variable_delay
            or req.holding_cost_multiplier != 1.0
            or req.shortage_penalty_multiplier != 1.0
        ),
        demand_multiplier=req.demand_multiplier,
        lead_time_delta_days=req.lead_time_delta_days,
        variable_delay_probs=((0, 0.50), (1, 0.25), (2, 0.15), (3, 0.10)) if req.variable_delay else None,
        holding_cost_multiplier=req.holding_cost_multiplier,
        shortage_penalty_multiplier=req.shortage_penalty_multiplier,
    )
    sub_pool = CumulativeResidualPool(
        st["y_sim"][idx : idx + 1, :140],
        st["pool_140"].yhat_daily[idx : idx + 1, :140],
        store_ids=[req.store_id],
        regimes=[str(st["regimes"][idx])],
    )
    prov = {
        "ma28": _make_frozen_origin_sku_provider(st["w_ma28"], idx, origin_week=20),
        "snaive7": _make_frozen_origin_sku_provider(st["w_sn7"], idx, origin_week=20),
        "lgbm": _make_frozen_origin_sku_provider(st["w_lgbm"], idx, origin_week=20),
        "stsb7": _make_frozen_origin_sku_provider(st["w_stsb"], idx, origin_week=20),
    }
    return run_mc_policy_comparison(
        policies=("seasonal_naive_7", "lgbm_forecast_driven", "lgbm_uncertainty_aware", "ss_policy"),
        yhat_daily=st["w_lgbm"][20, idx : idx + 1, :28],
        retail_prices=np.array([float(st["prices"][idx])]),
        base_params=params,
        hist_daily_mean=np.array([float(st["hist_mean"][idx])]),
        hist_daily_std=np.array([float(st["hist_std"][idx])]),
        pool=sub_pool,
        forecast_providers=prov,
        n_paths=req.n_paths,
        batch_size=100,
        seed=req.seed,
        scenario=scen,
        initial_on_hand=np.array([float(req.current_inventory)]),
        record_fan_sku_idx=0,
    )


@app.post("/api/optimize")
def api_optimize(req: OptimizeRequest) -> dict[str, Any]:
    st = _load_state()
    df = st["meta_df"]
    if req.store_filter != "ALL":
        pool_idx = np.flatnonzero(df["store_id"].to_numpy() == req.store_filter)
        pool_idx = pool_idx[np.argsort(-st["hist_mean"][pool_idx])][: req.n_skus]
    else:
        pool_idx = st["active_order"][: req.n_skus]

    p_days = compute_protection_days(req.lead_time_days, req.review_period_days)
    yh_p = np.sum(np.maximum(st["w_lgbm"][20, :, :p_days], 0.0), axis=1)
    sub_pool = CumulativeResidualPool(
        st["y_sim"][pool_idx, :140],
        st["pool_140"].yhat_daily[pool_idx, :140],
        store_ids=df["store_id"].to_numpy()[pool_idx],
        regimes=st["regimes"][pool_idx],
    )
    d_samp = sub_pool.sample_protection_demand(yh_p[pool_idx], p_days, n_paths=120, seed=42)
    ip = np.round(st["hist_mean"][pool_idx] * 7.0)
    params = InventoryPolicyParams(
        mode="lost_sales",
        lead_time_days=req.lead_time_days,
        review_period_days=req.review_period_days,
        target_service_level=0.90,
        assumed_gross_margin=req.assumed_gross_margin,
        fixed_ordering_cost=req.fixed_ordering_cost,
        min_order_qty=req.min_order_qty,
        case_pack_size=req.case_pack_size,
    )
    cats = [str(df.iloc[i]["cat_id"]) for i in pool_idx]
    min_fill = req.resolved_min_fill_rate()
    grid = build_candidate_grid(d_samp, ip, ip, st["prices"][pool_idx], params, categories=cats, max_candidates_per_sku=8)
    comp = compare_allocation_methods(
        grid,
        budget=req.budget,
        total_capacity=req.total_capacity,
        min_portfolio_fill_rate=min_fill,
        time_limit_sec=15.0,
        mip_rel_gap=0.001,
        include_tradeoff_curve=(len(pool_idx) <= 250),
    )

    milp_raw = comp["raw_results"]["milp_highs"]
    rec_orders = []
    deferred_list = []
    recommendations_suppressed_reason: str | None = None
    if milp_raw.get("user_constraints_satisfied") and "selected_q" in milp_raw:
        sq = milp_raw["selected_q"]
        sk = milp_raw["selected_k"]
        for pos_i, g_idx in enumerate(pool_idx):
            q_val = float(sq[pos_i])
            item_info = {
                "store_id": str(df.iloc[g_idx]["store_id"]),
                "item_id": str(df.iloc[g_idx]["item_id"]),
                "cat_id": str(df.iloc[g_idx]["cat_id"]),
                "expected_demand_p": round(float(grid.expected_demands[pos_i]), 2),
                "opening_ip": round(float(ip[pos_i]), 2),
                "unit_cost": round(float(grid.unit_costs[pos_i]), 2),
                "order_qty": round(q_val, 2),
                "spend": round(float(grid.spends[pos_i][sk[pos_i]]), 2),
                "expected_shortage": round(float(grid.expected_shortages[pos_i][sk[pos_i]]), 2),
            }
            if q_val > 0:
                rec_orders.append(item_info)
            else:
                deferred_list.append(item_info)
    elif "selected_q" in milp_raw:
        recommendations_suppressed_reason = (
            f"Solver incumbent rejected by final unrounded user-constraint audit: "
            f"{', '.join(milp_raw.get('violated_constraints', [])) or 'constraint_violation'}."
        )
    rec_orders.sort(key=lambda x: -x["spend"])
    deferred_list.sort(key=lambda x: -x["expected_shortage"])

    return {
        "submitted_inputs": {
            "budget": req.budget,
            "n_skus": len(pool_idx),
            "store_filter": req.store_filter,
            "min_fill_rate": min_fill,
            "min_fill_rate_pct": round(min_fill * 100.0, 2) if min_fill is not None else None,
            "total_capacity": req.total_capacity,
            "case_pack_size": req.case_pack_size,
            "min_order_qty": req.min_order_qty,
        },
        "opening_stock_sum": round(float(np.sum(ip)), 2),
        "n_skus": len(pool_idx),
        "budget": req.budget,
        "protection_period_days": p_days,
        "best_feasible_methods": comp["best_feasible_methods"],
        "has_tie_for_best_feasible": comp["has_tie_for_best_feasible"],
        "zero_procurement_explanation": comp["zero_procurement_explanation"],
        "infeasibility_diagnostics": comp["infeasibility_diagnostics"],
        "budget_tradeoff_curve": comp["budget_tradeoff_curve"],
        "methods": comp["methods"],
        "recommendations_suppressed_reason": recommendations_suppressed_reason,
        "top_recommended_orders": rec_orders[:30],
        "top_deferred_skus": deferred_list[:20],
    }
