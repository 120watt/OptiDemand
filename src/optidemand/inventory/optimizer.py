"""Phase 6C: Budget- and capacity-constrained inventory optimization via SciPy MILP (HiGHS).

Exact discrete formulation (Multiple-Choice Knapsack over bounded candidate order levels):
  - For each SKU i and candidate order quantity q_{i,k} in {0} U feasible multiples of case_pack >= MOQ:
      x_{i,k} in {0, 1},  sum_k x_{i,k} == 1
  - Separates opening backlog (`max(-IP_i, 0)`) from incremental new-demand shortage:
      pos = IP_i + q_{i,k}
      backlog_remaining = max(-pos, 0)
      avail_for_new = max(pos, 0)
      new_shortage = max(D_{P,i} - avail_for_new, 0)
      end_on_hand = max(avail_for_new - D_{P,i}, 0)
    So expected fill rate `1 - E[new_shortage] / E[D]` stays strictly in [0, 1], and opening
    backlog incurs continuation holding/backlog exposure rather than duplicate event penalties.
  - Optimality status strictly distinguishes `optimal_on_grid` (verified zero gap <= 1e-9) from
    `tolerance_optimal_on_grid` (HiGHS terminated within `mip_rel_gap` tolerance, gap > 1e-9
    or unreported).
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import csc_matrix

from optidemand.inventory.config import InventoryPolicyParams, derive_sku_costs
from optidemand.inventory.policies import compute_protection_days


@dataclass(frozen=True)
class CandidateGrid:
    """Precomputed discrete candidate quantities, costs, spends, and expected shortages."""

    n_skus: int
    sku_indices: list[int]
    categories: list[str]
    protection_days: int
    expected_demands: np.ndarray  # (N,)
    on_hand_plus_order: np.ndarray  # (N,)
    unit_costs: np.ndarray  # (N,)
    quantities: list[np.ndarray]
    expected_costs: list[np.ndarray]
    spends: list[np.ndarray]
    expected_shortages: list[np.ndarray]  # incremental new-demand shortage only (keeps fill_rate in [0,1])
    backlog_remaining: list[np.ndarray]  # unrecovered opening backlog after q
    expected_end_on_hand: list[np.ndarray]


def build_candidate_grid(
    demand_samples: np.ndarray,
    inventory_positions: np.ndarray,
    on_hand_plus_order: np.ndarray,
    retail_prices: np.ndarray,
    params: InventoryPolicyParams,
    categories: list[str] | None = None,
    max_candidates_per_sku: int = 12,
    include_ordering_cost_in_budget: bool = False,
    sku_min_order_qty: np.ndarray | None = None,
    sku_case_pack: np.ndarray | None = None,
    sku_max_capacity: np.ndarray | None = None,
) -> CandidateGrid:
    """Build exact expected-cost candidate grid from `(N, M)` protection-period demand samples."""
    d_mat = np.maximum(np.asarray(demand_samples, dtype=np.float64), 0.0)
    if d_mat.ndim != 2 or d_mat.shape[1] == 0 or np.any(~np.isfinite(d_mat)):
        raise ValueError("demand_samples must be finite 2D (N, M) with M >= 1.")
    n_skus = d_mat.shape[0]
    ip = np.asarray(inventory_positions, dtype=np.float64)
    oho = np.asarray(on_hand_plus_order, dtype=np.float64)
    rp = np.asarray(retail_prices, dtype=np.float64)
    if ip.shape != (n_skus,) or oho.shape != (n_skus,) or rp.shape != (n_skus,):
        raise ValueError("inventory_positions, on_hand_plus_order, retail_prices must have shape (N,).")
    if max_candidates_per_sku < 2:
        raise ValueError("max_candidates_per_sku must be >= 2.")

    cats = list(categories) if categories is not None else ["ALL"] * n_skus
    if len(cats) != n_skus:
        raise ValueError("categories length must match n_skus.")

    p_days = compute_protection_days(params.lead_time_days, params.review_period_days)
    costs = derive_sku_costs(rp, params)
    hold_p = costs.holding_per_day * p_days
    short_pen = costs.lost_sale_penalty if params.mode == "lost_sales" else costs.backorder_event_penalty
    bo_carry_p = costs.backorder_daily_penalty * p_days
    exp_d = np.mean(d_mat, axis=1)

    quantities: list[np.ndarray] = []
    expected_costs: list[np.ndarray] = []
    spends: list[np.ndarray] = []
    expected_shortages: list[np.ndarray] = []
    backlog_remaining_list: list[np.ndarray] = []
    expected_end_on_hand: list[np.ndarray] = []

    for i in range(n_skus):
        moq = int(params.min_order_qty if sku_min_order_qty is None else sku_min_order_qty[i])
        pack = max(1, int(params.case_pack_size if sku_case_pack is None else sku_case_pack[i]))
        cap_i = params.max_storage_capacity if sku_max_capacity is None else float(sku_max_capacity[i])
        room = np.inf if cap_i is None else max(float(cap_i) - float(oho[i]), 0.0)

        d_i = d_mat[i]
        # Service-aware upper target: never collapse to 0 for intermittent SKUs where P97 == 0 < E[D]!
        q_sl = float(np.quantile(d_i, max(params.target_service_level, 0.97), method="higher"))
        q_max_d = float(np.max(d_i)) if exp_d[i] > 0.0 else 0.0
        target_stock = max(q_sl, np.ceil(exp_d[i]), q_max_d if q_sl == 0.0 and exp_d[i] > 0.0 else 0.0)
        q_target_hi = max(target_stock - float(ip[i]), 0.0)

        if np.isfinite(room):
            max_feas_q = np.floor(room / pack + 1e-12) * pack
        else:
            max_feas_q = np.ceil(q_target_hi / pack - 1e-12) * pack if q_target_hi > 0 else 0.0
        q_hi = min(np.ceil(q_target_hi / pack - 1e-12) * pack if q_target_hi > 0 else 0.0, max_feas_q)

        cands = [0.0]
        if q_target_hi > 0.0:
            q_lo = max(float(moq), float(pack))
            q_lo_aligned = np.ceil(q_lo / pack - 1e-12) * pack
            # Always include aligned MOQ whenever positive replenishment is needed & fits capacity!
            if np.isfinite(room):
                can_moq = q_lo_aligned <= max_feas_q + 1e-12
            else:
                can_moq = True
            if can_moq:
                if q_lo_aligned > q_hi + 1e-12:
                    cands.append(float(q_lo_aligned))
                else:
                    n_pos = max_candidates_per_sku - 1
                    raw_grid = np.linspace(q_lo_aligned, q_hi, num=n_pos)
                    aligned = np.unique(np.round(raw_grid / pack) * pack)
                    aligned = aligned[(aligned >= q_lo_aligned - 1e-12) & (aligned <= max_feas_q + 1e-12)]
                    for qv in aligned:
                        if qv > 0.0:
                            cands.append(float(qv))
        q_arr = np.asarray(sorted(set(cands)), dtype=np.float64)

        pos_arr = ip[i] + q_arr  # (K,)
        bo_rem = np.maximum(-pos_arr, 0.0)
        avail_new = np.maximum(pos_arr, 0.0)[:, None]
        short_mat = np.maximum(d_i[None, :] - avail_new, 0.0)
        end_oh_mat = np.maximum(avail_new - d_i[None, :], 0.0)
        exp_sh = np.mean(short_mat, axis=1)
        exp_oh = np.mean(end_oh_mat, axis=1)
        ord_c = np.where(q_arr > 0.0, costs.fixed_ordering_cost[i] + costs.variable_ordering_cost[i] * q_arr, 0.0)
        exp_c = ord_c + hold_p[i] * exp_oh + short_pen[i] * exp_sh + bo_carry_p[i] * bo_rem
        sp = costs.unit_cost[i] * q_arr + (ord_c if include_ordering_cost_in_budget else 0.0)

        quantities.append(q_arr)
        expected_costs.append(exp_c)
        spends.append(sp)
        expected_shortages.append(exp_sh)
        backlog_remaining_list.append(bo_rem)
        expected_end_on_hand.append(exp_oh)

    return CandidateGrid(
        n_skus=n_skus,
        sku_indices=list(range(n_skus)),
        categories=cats,
        protection_days=p_days,
        expected_demands=exp_d,
        on_hand_plus_order=oho.copy(),
        unit_costs=costs.unit_cost.copy(),
        quantities=quantities,
        expected_costs=expected_costs,
        spends=spends,
        expected_shortages=expected_shortages,
        backlog_remaining=backlog_remaining_list,
        expected_end_on_hand=expected_end_on_hand,
    )


def _evaluate_selection(
    grid: CandidateGrid,
    selected_k: list[int],
    method_name: str,
    budget: float | None,
    total_capacity: float | None,
    solve_time_sec: float,
    status: str,
    mip_gap: float | None = None,
    is_proven_optimal_on_grid: bool = False,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
    extra_violations: list[str] | None = None,
) -> dict[str, Any]:
    chosen_q = np.array([grid.quantities[i][selected_k[i]] for i in range(grid.n_skus)], dtype=np.float64)
    chosen_cost = float(sum(grid.expected_costs[i][selected_k[i]] for i in range(grid.n_skus)))
    chosen_spend = float(sum(grid.spends[i][selected_k[i]] for i in range(grid.n_skus)))
    chosen_short = float(sum(grid.expected_shortages[i][selected_k[i]] for i in range(grid.n_skus)))
    chosen_bo_rem = float(sum(grid.backlog_remaining[i][selected_k[i]] for i in range(grid.n_skus)))
    chosen_cap_used = float(np.sum(grid.on_hand_plus_order + chosen_q))
    tot_exp_d = float(np.sum(grid.expected_demands))
    exp_fill = max(0.0, min(1.0, 1.0 - chosen_short / tot_exp_d)) if tot_exp_d > 0.0 else None

    violations: list[str] = list(extra_violations or [])
    if budget is not None and chosen_spend > budget + 1e-6:
        violations.append(f"budget ({chosen_spend:.2f} > {budget:.2f})")
    if total_capacity is not None and chosen_cap_used > total_capacity + 1e-6:
        violations.append(f"capacity ({chosen_cap_used:.2f} > {total_capacity:.2f})")
    if category_budgets:
        for cat, lim in category_budgets.items():
            sp_c = sum(grid.spends[i][selected_k[i]] for i in range(grid.n_skus) if grid.categories[i] == cat)
            if sp_c > lim + 1e-6:
                violations.append(f"category:{cat} ({sp_c:.2f} > {lim:.2f})")
    if min_portfolio_fill_rate is not None and tot_exp_d > 0.0:
        max_short = (1.0 - min_portfolio_fill_rate) * tot_exp_d
        if chosen_short > max_short + 1e-6:
            violations.append(f"min_fill_rate ({exp_fill:.4f} < {min_portfolio_fill_rate:.4f})")

    is_feasible = len(violations) == 0
    deferred = int(np.sum(chosen_q == 0.0))
    return {
        "method": method_name,
        "status": status if (is_feasible or status in ("infeasible", "invalid_incumbent")) else f"{status}_constraint_violated",
        "is_feasible": is_feasible,
        "violated_constraints": violations,
        "is_proven_optimal_on_grid": bool(is_proven_optimal_on_grid and is_feasible),
        "optimality_scope": "discrete_candidate_grid",
        "mip_gap": mip_gap,
        "solve_time_sec": round(solve_time_sec, 4),
        "n_skus": grid.n_skus,
        "budget": round(float(budget), 2) if budget is not None else None,
        "budget_utilized": round(chosen_spend, 2),
        "budget_unallocated": round(float(budget - chosen_spend), 2) if budget is not None else None,
        "total_capacity": round(float(total_capacity), 2) if total_capacity is not None else None,
        "capacity_utilized": round(chosen_cap_used, 2),
        "expected_relevant_cost": round(chosen_cost, 2),
        "expected_shortage_units": round(chosen_short, 2),
        "expected_backlog_remaining": round(chosen_bo_rem, 2),
        "expected_fill_rate": round(exp_fill, 5) if exp_fill is not None else None,
        "total_order_qty": round(float(np.sum(chosen_q)), 2),
        "skus_ordered_count": int(grid.n_skus - deferred),
        "skus_deferred_count": deferred,
        "selected_k": selected_k,
        "selected_q": chosen_q,
    }


def _validate_milp_incumbent(x: np.ndarray, offsets: list[int], grid: CandidateGrid) -> tuple[bool, list[int] | None, list[str]]:
    """Validate finiteness, binary integrality, and exact SOS1 assignment before accepting solution."""
    n_vars = sum(len(q) for q in grid.quantities)
    if x.shape != (n_vars,) or np.any(~np.isfinite(x)):
        return False, None, ["non_finite_or_wrong_shape_incumbent"]
    if np.any(np.abs(x - np.round(x)) > 1e-5):
        return False, None, ["integrality_violation"]
    xr = np.round(x)
    selected_k: list[int] = []
    for i in range(grid.n_skus):
        k_len = len(grid.quantities[i])
        block = xr[offsets[i] : offsets[i] + k_len]
        if abs(float(np.sum(block)) - 1.0) > 1e-5:
            return False, None, [f"sos1_assignment_violation_sku_{i}"]
        selected_k.append(int(np.argmax(block)))
    return True, selected_k, []


def solve_milp_highs(
    grid: CandidateGrid,
    budget: float,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
    time_limit_sec: float = 30.0,
    mip_rel_gap: float = 0.001,
) -> dict[str, Any]:
    """Solve the discrete Multiple-Choice Knapsack MILP via SciPy HiGHS."""
    t0 = time.perf_counter()
    if budget < 0.0 or not np.isfinite(budget):
        return {
            "method": "milp_highs",
            "status": "infeasible",
            "reason": f"Invalid negative or non-finite budget: {budget}",
            "is_feasible": False,
            "violated_constraints": ["invalid_budget"],
            "is_proven_optimal_on_grid": False,
            "mip_gap": None,
            "solve_time_sec": round(time.perf_counter() - t0, 4),
        }

    # Diagnostic check for grid-limited fill-rate infeasibility
    tot_d = float(np.sum(grid.expected_demands))
    min_possible_short = float(sum(float(np.min(s)) for s in grid.expected_shortages))
    max_grid_fill = max(0.0, min(1.0, 1.0 - min_possible_short / tot_d)) if tot_d > 0.0 else 1.0
    if min_portfolio_fill_rate is not None and tot_d > 0.0 and min_portfolio_fill_rate > max_grid_fill + 1e-9:
        return {
            "method": "milp_highs",
            "status": "grid_limited_infeasible",
            "reason": f"Target fill rate {min_portfolio_fill_rate:.4f} exceeds max achievable on discrete candidate grid ({max_grid_fill:.4f}).",
            "is_feasible": False,
            "violated_constraints": ["grid_limited_fill_rate"],
            "is_proven_optimal_on_grid": False,
            "mip_gap": None,
            "solve_time_sec": round(time.perf_counter() - t0, 4),
            "n_skus": grid.n_skus,
            "budget": round(float(budget), 2),
        }

    offsets: list[int] = []
    cur = 0
    for i in range(grid.n_skus):
        offsets.append(cur)
        cur += len(grid.quantities[i])
    n_vars = cur

    c_obj = np.concatenate(grid.expected_costs)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    r_idx = 0

    # 1. SOS1 assignment
    for i in range(grid.n_skus):
        for k in range(len(grid.quantities[i])):
            rows.append(r_idx)
            cols.append(offsets[i] + k)
            vals.append(1.0)
        lb.append(1.0)
        ub.append(1.0)
        r_idx += 1

    # 2. Total budget
    for i in range(grid.n_skus):
        sp = grid.spends[i]
        for k in range(len(sp)):
            if sp[k] != 0.0:
                rows.append(r_idx)
                cols.append(offsets[i] + k)
                vals.append(float(sp[k]))
    lb.append(-np.inf)
    ub.append(float(budget))
    r_idx += 1

    # 3. Physical warehouse capacity
    if total_capacity is not None:
        rem_cap = float(total_capacity) - float(np.sum(grid.on_hand_plus_order))
        if rem_cap < -1e-9:
            return {
                "method": "milp_highs",
                "status": "infeasible",
                "reason": f"Existing on-hand + on-order ({np.sum(grid.on_hand_plus_order):.2f}) exceeds total_capacity ({total_capacity:.2f}).",
                "is_feasible": False,
                "violated_constraints": ["existing_stock_exceeds_capacity"],
                "is_proven_optimal_on_grid": False,
                "solve_time_sec": round(time.perf_counter() - t0, 4),
            }
        for i in range(grid.n_skus):
            qs = grid.quantities[i]
            for k in range(len(qs)):
                if qs[k] != 0.0:
                    rows.append(r_idx)
                    cols.append(offsets[i] + k)
                    vals.append(float(qs[k]))
        lb.append(-np.inf)
        ub.append(rem_cap)
        r_idx += 1

    # 4. Category budgets
    if category_budgets:
        for cat, lim in category_budgets.items():
            for i in range(grid.n_skus):
                if grid.categories[i] != cat:
                    continue
                sp = grid.spends[i]
                for k in range(len(sp)):
                    if sp[k] != 0.0:
                        rows.append(r_idx)
                        cols.append(offsets[i] + k)
                        vals.append(float(sp[k]))
            lb.append(-np.inf)
            ub.append(float(lim))
            r_idx += 1

    # 5. Minimum portfolio fill rate (incremental new-demand shortage)
    if min_portfolio_fill_rate is not None:
        if not (0.0 < min_portfolio_fill_rate <= 1.0):
            raise ValueError(f"min_portfolio_fill_rate must be in (0, 1], got {min_portfolio_fill_rate}")
        max_short = (1.0 - min_portfolio_fill_rate) * tot_d
        for i in range(grid.n_skus):
            sh = grid.expected_shortages[i]
            for k in range(len(sh)):
                if sh[k] != 0.0:
                    rows.append(r_idx)
                    cols.append(offsets[i] + k)
                    vals.append(float(sh[k]))
        lb.append(-np.inf)
        ub.append(max_short)
        r_idx += 1

    A = csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    constraints = LinearConstraint(A, np.asarray(lb), np.asarray(ub))
    integrality = np.ones(n_vars, dtype=np.int8)
    bounds = (np.zeros(n_vars), np.ones(n_vars))

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(time_limit_sec), "mip_rel_gap": float(mip_rel_gap)},
    )
    elapsed = time.perf_counter() - t0
    status_map = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded", 4: "error"}
    raw_st = status_map.get(int(res.status), f"status_{res.status}")

    if res.x is None:
        return {
            "method": "milp_highs",
            "status": "time_limit_no_solution" if res.status == 1 else ("infeasible" if res.status == 2 else raw_st),
            "reason": str(res.message),
            "is_feasible": False,
            "violated_constraints": [raw_st],
            "is_proven_optimal_on_grid": False,
            "solve_time_sec": round(elapsed, 4),
            "n_skus": grid.n_skus,
            "budget": round(float(budget), 2),
        }

    ok_inc, selected_k, inc_viols = _validate_milp_incumbent(np.asarray(res.x, dtype=np.float64), offsets, grid)
    if not ok_inc or selected_k is None:
        return {
            "method": "milp_highs",
            "status": "invalid_incumbent",
            "reason": f"Solver returned invalid incumbent: {inc_viols}",
            "is_feasible": False,
            "violated_constraints": inc_viols,
            "is_proven_optimal_on_grid": False,
            "solve_time_sec": round(elapsed, 4),
            "n_skus": grid.n_skus,
            "budget": round(float(budget), 2),
        }

    # Preserve unknown gap as None (NEVER fabricate 0.0!)
    gap: float | None = None
    raw_gap = getattr(res, "mip_gap", None)
    if raw_gap is not None and np.isfinite(raw_gap):
        gap = round(float(raw_gap), 8)

    is_proven_zero_gap = bool(res.status == 0 and gap is not None and gap <= 1e-9)
    if is_proven_zero_gap:
        final_status = "optimal_on_grid"
    elif res.status == 0:
        final_status = "tolerance_optimal_on_grid"
    elif res.status == 1:
        final_status = "time_limit_feasible"
    else:
        final_status = raw_st

    return _evaluate_selection(
        grid=grid,
        selected_k=selected_k,
        method_name="milp_highs",
        budget=budget,
        total_capacity=total_capacity,
        solve_time_sec=elapsed,
        status=final_status,
        mip_gap=gap,
        is_proven_optimal_on_grid=is_proven_zero_gap,
        category_budgets=category_budgets,
        min_portfolio_fill_rate=min_portfolio_fill_rate,
    )


def solve_unconstrained(
    grid: CandidateGrid,
    min_portfolio_fill_rate: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    sel = [int(np.argmin(grid.expected_costs[i])) for i in range(grid.n_skus)]
    return _evaluate_selection(
        grid, sel, "unconstrained", budget=None, total_capacity=None,
        solve_time_sec=time.perf_counter() - t0, status="optimal_unconstrained",
        is_proven_optimal_on_grid=True,
        min_portfolio_fill_rate=min_portfolio_fill_rate,
    )


def solve_proportional(
    grid: CandidateGrid,
    budget: float,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    unc_k = [int(np.argmin(grid.expected_costs[i])) for i in range(grid.n_skus)]
    unc_spend = sum(grid.spends[i][unc_k[i]] for i in range(grid.n_skus))
    if budget < 0.0:
        return {"method": "proportional", "status": "infeasible", "is_feasible": False, "violated_constraints": ["invalid_budget"], "solve_time_sec": round(time.perf_counter() - t0, 4)}
    scale = min(1.0, budget / unc_spend) if unc_spend > 0.0 else 1.0
    if total_capacity is not None:
        rem_cap_tot = max(float(total_capacity) - float(np.sum(grid.on_hand_plus_order)), 0.0)
        unc_q = sum(grid.quantities[i][unc_k[i]] for i in range(grid.n_skus))
        if unc_q > 0.0:
            scale = min(scale, rem_cap_tot / unc_q)

    sel = [0] * grid.n_skus
    rem_budget = float(budget)
    rem_cap = np.inf if total_capacity is None else float(total_capacity) - float(np.sum(grid.on_hand_plus_order))
    rem_cats = dict(category_budgets) if category_budgets else None
    for i in range(grid.n_skus):
        target_q = grid.quantities[i][unc_k[i]] * scale
        cat = grid.categories[i]
        cat_lim = np.inf if (rem_cats is None or cat not in rem_cats) else rem_cats[cat]
        feas = [
            k
            for k in range(len(grid.quantities[i]))
            if grid.quantities[i][k] <= target_q + 1e-9
            and grid.spends[i][k] <= rem_budget + 1e-9
            and grid.quantities[i][k] <= rem_cap + 1e-9
            and grid.spends[i][k] <= cat_lim + 1e-9
        ]
        k_best = max(feas, key=lambda k: grid.quantities[i][k]) if feas else 0
        sel[i] = k_best
        rem_budget -= grid.spends[i][k_best]
        rem_cap -= grid.quantities[i][k_best]
        if rem_cats is not None and cat in rem_cats:
            rem_cats[cat] -= grid.spends[i][k_best]

    return _evaluate_selection(
        grid, sel, "proportional", budget=budget, total_capacity=total_capacity,
        solve_time_sec=time.perf_counter() - t0, status="heuristic_feasible",
        category_budgets=category_budgets, min_portfolio_fill_rate=min_portfolio_fill_rate,
    )


def solve_highest_demand_first(
    grid: CandidateGrid,
    budget: float,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if budget < 0.0:
        return {"method": "highest_demand_first", "status": "infeasible", "is_feasible": False, "violated_constraints": ["invalid_budget"], "solve_time_sec": round(time.perf_counter() - t0, 4)}
    order = np.argsort(-grid.expected_demands)
    sel = [0] * grid.n_skus
    rem_budget = float(budget)
    rem_cap = np.inf if total_capacity is None else float(total_capacity) - float(np.sum(grid.on_hand_plus_order))
    rem_cats = dict(category_budgets) if category_budgets else None
    for i in order:
        ii = int(i)
        k_unc = int(np.argmin(grid.expected_costs[ii]))
        cat = grid.categories[ii]
        cat_lim = np.inf if (rem_cats is None or cat not in rem_cats) else rem_cats[cat]
        if (
            grid.spends[ii][k_unc] <= rem_budget + 1e-9
            and grid.quantities[ii][k_unc] <= rem_cap + 1e-9
            and grid.spends[ii][k_unc] <= cat_lim + 1e-9
        ):
            k_best = k_unc
        else:
            feas = [
                k
                for k in range(len(grid.quantities[ii]))
                if grid.spends[ii][k] <= rem_budget + 1e-9
                and grid.quantities[ii][k] <= rem_cap + 1e-9
                and grid.spends[ii][k] <= cat_lim + 1e-9
            ]
            k_best = min(feas, key=lambda k: grid.expected_costs[ii][k]) if feas else 0
        sel[ii] = k_best
        rem_budget -= grid.spends[ii][k_best]
        rem_cap -= grid.quantities[ii][k_best]
        if rem_cats is not None and cat in rem_cats:
            rem_cats[cat] -= grid.spends[ii][k_best]

    return _evaluate_selection(
        grid, sel, "highest_demand_first", budget=budget, total_capacity=total_capacity,
        solve_time_sec=time.perf_counter() - t0, status="heuristic_feasible",
        category_budgets=category_budgets, min_portfolio_fill_rate=min_portfolio_fill_rate,
    )


def solve_greedy_marginal_benefit(
    grid: CandidateGrid,
    budget: float,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if budget < 0.0:
        return {"method": "greedy_marginal_benefit", "status": "infeasible", "is_feasible": False, "violated_constraints": ["invalid_budget"], "solve_time_sec": round(time.perf_counter() - t0, 4)}
    sel = [0] * grid.n_skus
    rem_budget = float(budget)
    rem_cap = np.inf if total_capacity is None else float(total_capacity) - float(np.sum(grid.on_hand_plus_order))
    rem_cats = dict(category_budgets) if category_budgets else None

    def _best_upgrade(i: int, cur_k: int) -> tuple[float, int] | None:
        cur_c = grid.expected_costs[i][cur_k]
        cur_s = grid.spends[i][cur_k]
        cur_q = grid.quantities[i][cur_k]
        cat = grid.categories[i]
        cat_lim = np.inf if (rem_cats is None or cat not in rem_cats) else rem_cats[cat]
        best_ratio = 0.0
        best_k = -1
        for k in range(cur_k + 1, len(grid.quantities[i])):
            dc = cur_c - grid.expected_costs[i][k]
            if dc <= 1e-12:
                continue
            ds = grid.spends[i][k] - cur_s
            dq = grid.quantities[i][k] - cur_q
            if ds > rem_budget + 1e-9 or dq > rem_cap + 1e-9 or ds > cat_lim + 1e-9:
                continue
            ratio = np.inf if ds <= 1e-12 else (dc / ds)
            if ratio > best_ratio:
                best_ratio = ratio
                best_k = k
        return (best_ratio, best_k) if best_k >= 0 else None

    heap: list[tuple[float, int, int, int]] = []
    for i in range(grid.n_skus):
        up = _best_upgrade(i, 0)
        if up is not None:
            heapq.heappush(heap, (-up[0], i, 0, up[1]))

    while heap:
        _, i, expected_cur, target_k = heapq.heappop(heap)
        if sel[i] != expected_cur:
            continue
        ds = grid.spends[i][target_k] - grid.spends[i][expected_cur]
        dq = grid.quantities[i][target_k] - grid.quantities[i][expected_cur]
        cat = grid.categories[i]
        cat_lim = np.inf if (rem_cats is None or cat not in rem_cats) else rem_cats[cat]
        if ds <= rem_budget + 1e-9 and dq <= rem_cap + 1e-9 and ds <= cat_lim + 1e-9:
            sel[i] = target_k
            rem_budget -= ds
            rem_cap -= dq
            if rem_cats is not None and cat in rem_cats:
                rem_cats[cat] -= ds
            up = _best_upgrade(i, target_k)
            if up is not None:
                heapq.heappush(heap, (-up[0], i, target_k, up[1]))
        else:
            up = _best_upgrade(i, expected_cur)
            if up is not None:
                heapq.heappush(heap, (-up[0], i, expected_cur, up[1]))

    return _evaluate_selection(
        grid, sel, "greedy_marginal_benefit", budget=budget, total_capacity=total_capacity,
        solve_time_sec=time.perf_counter() - t0, status="heuristic_feasible",
        category_budgets=category_budgets, min_portfolio_fill_rate=min_portfolio_fill_rate,
    )


def solve_exhaustive_tiny(
    grid: CandidateGrid,
    budget: float,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
) -> dict[str, Any]:
    """Brute-force exhaustive enumeration strictly for verifying tiny test instances."""
    n_combos = 1
    for qs in grid.quantities:
        n_combos *= len(qs)
    if n_combos > 100_000:
        raise ValueError(f"Exhaustive enumeration capped at 100,000 combos, got {n_combos}.")
    t0 = time.perf_counter()
    best_cost = np.inf
    best_sel: list[int] | None = None
    rem_cap = np.inf if total_capacity is None else float(total_capacity) - float(np.sum(grid.on_hand_plus_order))
    tot_d = float(np.sum(grid.expected_demands))
    max_short = np.inf if (min_portfolio_fill_rate is None or tot_d <= 0.0) else (1.0 - min_portfolio_fill_rate) * tot_d
    for combo in itertools.product(*(range(len(qs)) for qs in grid.quantities)):
        sp = sum(grid.spends[i][combo[i]] for i in range(grid.n_skus))
        if sp > budget + 1e-9:
            continue
        qq = sum(grid.quantities[i][combo[i]] for i in range(grid.n_skus))
        if qq > rem_cap + 1e-9:
            continue
        if category_budgets:
            bad_cat = False
            for cat, lim in category_budgets.items():
                if sum(grid.spends[i][combo[i]] for i in range(grid.n_skus) if grid.categories[i] == cat) > lim + 1e-9:
                    bad_cat = True
                    break
            if bad_cat:
                continue
        if min_portfolio_fill_rate is not None and tot_d > 0.0:
            sh = sum(grid.expected_shortages[i][combo[i]] for i in range(grid.n_skus))
            if sh > max_short + 1e-9:
                continue
        c = sum(grid.expected_costs[i][combo[i]] for i in range(grid.n_skus))
        if c < best_cost:
            best_cost = c
            best_sel = list(combo)
    if best_sel is None:
        return {"method": "exhaustive", "status": "infeasible", "is_feasible": False}
    return _evaluate_selection(
        grid, best_sel, "exhaustive", budget=budget, total_capacity=total_capacity,
        solve_time_sec=time.perf_counter() - t0, status="optimal_exhaustive",
        is_proven_optimal_on_grid=True, category_budgets=category_budgets,
        min_portfolio_fill_rate=min_portfolio_fill_rate,
    )


def compare_allocation_methods(
    grid: CandidateGrid,
    budget: float,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
    time_limit_sec: float = 30.0,
    mip_rel_gap: float = 0.001,
) -> dict[str, Any]:
    """Compare all 5 methods under IDENTICAL constraints (infeasible heuristics flagged honestly!)."""
    unc = solve_unconstrained(grid, min_portfolio_fill_rate=min_portfolio_fill_rate)
    prop = solve_proportional(grid, budget, total_capacity, category_budgets, min_portfolio_fill_rate)
    hdf = solve_highest_demand_first(grid, budget, total_capacity, category_budgets, min_portfolio_fill_rate)
    grd = solve_greedy_marginal_benefit(grid, budget, total_capacity, category_budgets, min_portfolio_fill_rate)
    milp_res = solve_milp_highs(
        grid,
        budget=budget,
        total_capacity=total_capacity,
        category_budgets=category_budgets,
        min_portfolio_fill_rate=min_portfolio_fill_rate,
        time_limit_sec=time_limit_sec,
        mip_rel_gap=mip_rel_gap,
    )

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("selected_k", "selected_q")}

    return {
        "n_skus": grid.n_skus,
        "budget": round(float(budget), 2),
        "total_capacity": round(float(total_capacity), 2) if total_capacity is not None else None,
        "min_portfolio_fill_rate": min_portfolio_fill_rate,
        "methods": {
            "unconstrained": _strip(unc),
            "proportional": _strip(prop),
            "highest_demand_first": _strip(hdf),
            "greedy_marginal_benefit": _strip(grd),
            "milp_highs": _strip(milp_res),
        },
        "raw_results": {
            "unconstrained": unc,
            "proportional": prop,
            "highest_demand_first": hdf,
            "greedy_marginal_benefit": grd,
            "milp_highs": milp_res,
        },
    }
