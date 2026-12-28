"""Phase 6D.5: Extended Monte Carlo Robustness Audit (CVaR95, extreme shocks, sensitivity grid)."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from optidemand.data.config import load_data_config
from optidemand.evaluation.registry import current_git_commit
from optidemand.inventory.config import InventoryPolicyParams
from optidemand.inventory.monte_carlo import (
    CumulativeResidualPool,
    StressScenario,
    run_mc_policy_comparison,
)
from optidemand.utils.logging_config import configure_logging


def _cvar95(samples: list[float], alpha: float = 0.95) -> float:
    """Exact empirical expected shortfall (CVaR) over the worst (1 - alpha) probability mass."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    sorted_desc = np.sort(arr)[::-1]
    tail_mass = (1.0 - alpha) * float(arr.size)
    full_k = int(np.floor(tail_mass + 1e-12))
    frac = max(0.0, tail_mass - full_k)
    total = float(np.sum(sorted_desc[:full_k]))
    if frac > 1e-12 and full_k < arr.size:
        total += frac * float(sorted_desc[full_k])
    return round(total / tail_mass, 2)


def _make_frozen_provider(arr: np.ndarray):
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


def main() -> None:
    cfg = load_data_config()
    logger = configure_logging("run_phase6d_mc_audit")
    t0 = time.perf_counter()
    roll_dir = cfg.root / "data" / "interim" / "phase6_rolling"

    meta = pd.read_parquet(roll_dir / "meta_sub3.parquet")
    y_sim = np.load(roll_dir / "y_sim_168.npy").astype(np.float64)
    prices = np.load(roll_dir / "origin_prices_d1745.npy").astype(np.float64)
    hm = np.load(roll_dir / "hist_mean_d1745.npy").astype(np.float64)
    hs = np.load(roll_dir / "hist_std_d1745.npy").astype(np.float64)
    reg = np.load(roll_dir / "regimes_d1745.npy", allow_pickle=False).astype(str)
    s300 = np.load(roll_dir / "mc_sample_300_idx.npy")

    w_lgbm = np.load(roll_dir / "weekly_lgbm.npy").astype(np.float64)
    w_sn7 = np.load(roll_dir / "weekly_snaive7.npy").astype(np.float64)
    w_ma28 = np.load(roll_dir / "weekly_ma28.npy").astype(np.float64)
    w_stsb = np.load(roll_dir / "weekly_stsb7.npy").astype(np.float64)
    oof_lgbm = np.load(roll_dir / "oof_lgbm_168.npy").astype(np.float64)

    pool_300 = CumulativeResidualPool(
        y_sim[s300, :140], oof_lgbm[s300, :140],
        store_ids=meta["store_id"].to_numpy()[s300], regimes=reg[s300],
    )
    prov_300 = {
        "ma28": _make_frozen_provider(w_ma28[20, s300, :28]),
        "snaive7": _make_frozen_provider(w_sn7[20, s300, :28]),
        "lgbm": _make_frozen_provider(w_lgbm[20, s300, :28]),
        "stsb7": _make_frozen_provider(w_stsb[20, s300, :28]),
    }
    base_params = InventoryPolicyParams(
        mode="lost_sales", lead_time_days=7, review_period_days=7, review_offset=6,
        target_service_level=0.90, assumed_gross_margin=0.30, annual_holding_rate=0.25,
        fixed_ordering_cost=2.00, warm_up_days=0,
    )
    pols = ("seasonal_naive_7", "lgbm_uncertainty_aware", "ss_policy")

    def _run(params: InventoryPolicyParams, scen: StressScenario, n_paths: int = 200, common_shocks: bool = True) -> dict[str, Any]:
        res = run_mc_policy_comparison(
            policies=pols,
            yhat_daily=w_lgbm[20, s300, :28],
            retail_prices=prices[s300],
            base_params=params,
            hist_daily_mean=hm[s300],
            hist_daily_std=hs[s300],
            pool=pool_300,
            forecast_providers=prov_300,
            n_paths=n_paths,
            batch_size=100,
            seed=42,
            scenario=scen,
            common_store_shocks=common_shocks,
            reference_policy="ss_policy",
        )
        out = {}
        for k, v in res["policies"].items():
            out[k] = {
                "mean_cost": v["mean_relevant_cost"],
                "mc_se": v["mc_standard_error"],
                "p50_cost": v["p50_cost"],
                "p95_cost": v["p95_cost"],
                "cvar95_cost": _cvar95(v["cost_samples"]),
                "mean_fill_rate": v["mean_fill_rate"],
                "mean_csl": v["mean_cycle_service_level"],
                "expected_units_short": v["expected_units_short"],
            }
        return {"n_paths": int(n_paths), "policies": out, "paired_crn_diffs": res["paired_crn_diffs"], "synthetic_stress": scen.synthetic_stress}

    # 1. Cross-SKU dependence audit (correlated store shocks vs independent)
    dep_audit = {
        "common_store_shocks_true": _run(base_params, StressScenario("baseline_corr", "Correlated store shocks", False), 200, True),
        "common_store_shocks_false": _run(base_params, StressScenario("baseline_indep", "Independent SKU shocks", False), 200, False),
    }

    # 2. Extreme disruption scenarios
    extremes = {
        "demand_plus_100pct": _run(base_params, StressScenario("demand_plus_100", "Extreme +100% demand shock", True, demand_multiplier=2.0), 200),
        "lead_time_plus_7d": _run(base_params, StressScenario("lead_time_plus_7", "Extreme +7d supplier outage", True, lead_time_delta_days=7), 200),
        "combo_demand50_and_delay": _run(
            base_params,
            StressScenario("combo_shock", "Extreme +50% demand + variable delay (+0..+3d)", True, demand_multiplier=1.5, variable_delay_probs=((0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25))),
            200,
        ),
    }

    # 3. Multi-dimensional sensitivity grid (150 CRN paths each)
    sens: dict[str, list[dict[str, Any]]] = {
        "holding_rate": [],
        "shortage_multiplier": [],
        "fixed_order_fee": [],
        "lead_time_days": [],
        "gross_margin": [],
        "demand_multiplier": [],
    }
    for hr in (0.10, 0.25, 0.50):
        p = InventoryPolicyParams(**{**base_params.to_dict(), "annual_holding_rate": hr})
        sens["holding_rate"].append({"value": hr, **_run(p, StressScenario("base", "holding sweep", False), 150)})
    for sm in (0.5, 1.0, 2.0, 3.0):
        sens["shortage_multiplier"].append({"value": sm, **_run(base_params, StressScenario("sh", "shortage sweep", sm != 1.0, shortage_penalty_multiplier=sm), 150)})
    for fee in (0.0, 0.25, 1.0, 2.0):
        p = InventoryPolicyParams(**{**base_params.to_dict(), "fixed_ordering_cost": fee})
        sens["fixed_order_fee"].append({"value": fee, **_run(p, StressScenario("fee", "order fee sweep", False), 150)})
    for lt in (3, 7, 14):
        p = InventoryPolicyParams(**{**base_params.to_dict(), "lead_time_days": lt})
        sens["lead_time_days"].append({"value": lt, **_run(p, StressScenario("lt", "lead time sweep", False), 150)})
    for mg in (0.15, 0.30, 0.45):
        p = InventoryPolicyParams(**{**base_params.to_dict(), "assumed_gross_margin": mg})
        sens["gross_margin"].append({"value": mg, **_run(p, StressScenario("mg", "margin sweep", False), 150)})
    for dm in (0.7, 1.0, 1.3, 1.6):
        sens["demand_multiplier"].append({"value": dm, **_run(base_params, StressScenario("dm", "demand sweep", dm != 1.0, demand_multiplier=dm), 150)})

    # 4. Zero-demand sanity check inside MC (synthetic 0-demand SKU!)
    z_pool = CumulativeResidualPool(np.zeros((1, 40)), np.zeros((1, 40)), store_ids=["CA_1"], regimes=["NoSales"])
    z_res = run_mc_policy_comparison(
        policies=("lgbm_uncertainty_aware", "ss_policy"),
        yhat_daily=np.zeros((1, 28)),
        retail_prices=np.array([5.0]),
        base_params=base_params,
        hist_daily_mean=np.array([0.0]),
        hist_daily_std=np.array([0.0]),
        pool=z_pool,
        forecast_providers={k: (lambda t, h: np.zeros((1, h))) for k in ("ma28", "snaive7", "lgbm", "stsb7")},
        n_paths=50,
        batch_size=50,
        seed=7,
    )
    zero_summary = {
        k: {fk: v[fk] for fk in ("mean_relevant_cost", "mean_fill_rate", "expected_units_short")}
        for k, v in z_res["policies"].items()
    }
    for pol_name, zm in zero_summary.items():
        if zm["mean_relevant_cost"] != 0.0 or zm["expected_units_short"] != 0.0 or zm["mean_fill_rate"] is not None:
            raise AssertionError(f"Zero-demand MC invariant violated for {pol_name}: {zm}")

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": current_git_commit(),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "sample_size": 300,
        "cvar_method": "exact_empirical_tail_mass_fractional_boundary_weighting",
        "dependence_audit": dep_audit,
        "extreme_disruptions": extremes,
        "sensitivity_grid": sens,
        "zero_demand_mc_check": zero_summary,
        "zero_demand_invariants_passed": True,
        "limitations_note": "M5 cannot validate true wholesale margins, supplier delay distributions, stockout penalties, or uncensored demand. Recorded zero sales are NOT confirmed stockouts.",
    }
    out = cfg.benchmarks_dir / "phase6d_mc_robustness_audit.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved %s in %.2fs", out.name, report["duration_sec"])


if __name__ == "__main__":
    main()
