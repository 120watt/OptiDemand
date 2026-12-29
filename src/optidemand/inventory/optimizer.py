"""Phase 6C/6D: Budget- and capacity-constrained inventory optimization via SciPy MILP (HiGHS).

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
  - Phase 6D additions:
    * Separates internal solver feasibility from feasibility under user's requested constraints
      using UNROUNDED float64 quantities (`user_constraints_satisfied`, `relaxed_constraints`).
    * Computes binding constraints, remaining slack, tie recognition (never forces MILP win!),
      and absolute/percentage cost deltas vs best feasible solution and vs MILP.
    * Rich infeasibility diagnostics: proven vs grid-limited vs timeout, max attainable fill
      rate (on grid and under budget/capacity), minimum required budget for requested fill,
      and MOQ/case-pack blockage counts.
    * Same-grid budget trade-off curve for honest frontier plotting.
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, Decimal
from typing import Any

import numpy as np
from scipy.optimize import LinearConstraint, OptimizeResult, milp
from scipy.sparse import csc_matrix

from optidemand.inventory.config import InventoryPolicyParams, derive_sku_costs
from optidemand.inventory.policies import compute_protection_days

METHOD_DISPLAY_NAMES: dict[str, str] = {
    "unconstrained": "Unconstrained Reference",
    "proportional": "Proportional Scaling",
    "highest_demand_first": "Highest Demand First",
    "greedy_marginal_benefit": "Greedy Marginal Benefit",
    "milp_highs": "MILP Optimal (HiGHS)",
    "exhaustive": "Exhaustive Enumeration",
}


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
    sku_max_capacity: np.ndarray | None = None
    zero_only_blocked_by_moq_cap: list[int] = field(default_factory=list)
    zero_only_adequate_stock: list[int] = field(default_factory=list)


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
    cap_vec = (
        np.asarray(sku_max_capacity, dtype=np.float64)
        if sku_max_capacity is not None
        else (np.full(n_skus, float(params.max_storage_capacity), dtype=np.float64) if params.max_storage_capacity is not None else None)
    )
    if cap_vec is not None and cap_vec.shape != (n_skus,):
        raise ValueError("sku_max_capacity must have shape (N,).")
    zero_only_blocked: list[int] = []
    zero_only_adequate: list[int] = []

    for i in range(n_skus):
        moq = int(params.min_order_qty if sku_min_order_qty is None else sku_min_order_qty[i])
        pack = max(1, int(params.case_pack_size if sku_case_pack is None else sku_case_pack[i]))
        cap_i = None if cap_vec is None else float(cap_vec[i])
        room = np.inf if cap_i is None else max(float(cap_i) - float(oho[i]), 0.0)

        d_i = d_mat[i]
        q_sl = float(np.quantile(d_i, max(params.target_service_level, 0.97), method="higher"))
        q_max_d = float(np.max(d_i)) if exp_d[i] > 0.0 else 0.0
        target_stock = max(q_sl, np.ceil(exp_d[i]), q_max_d if q_sl == 0.0 and exp_d[i] > 0.0 else 0.0)
        q_target_hi = max(target_stock - float(ip[i]), 0.0)
        # Retain the central grid, reserving one candidate for complete demand coverage.
        endpoint = np.ceil(max(q_max_d - float(ip[i]), 0.0) / pack) * pack
        if endpoint > 0:
            endpoint = max(endpoint, np.ceil(moq / pack) * pack)
            if np.isfinite(room):
                endpoint = min(endpoint, np.floor(room / pack + 1e-12) * pack)
            if endpoint < moq:
                endpoint = 0.0

        if np.isfinite(room):
            max_feas_q = np.floor(room / pack + 1e-12) * pack
        else:
            max_feas_q = np.ceil(q_target_hi / pack - 1e-12) * pack if q_target_hi > 0 else 0.0
        q_hi = min(np.ceil(q_target_hi / pack - 1e-12) * pack if q_target_hi > 0 else 0.0, max_feas_q)

        cands = [0.0]
        if q_target_hi > 0.0:
            q_lo = max(float(moq), float(pack))
            q_lo_aligned = np.ceil(q_lo / pack - 1e-12) * pack
            can_moq = (q_lo_aligned <= max_feas_q + 1e-12) if np.isfinite(room) else True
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
            else:
                zero_only_blocked.append(i)
        elif q_max_d <= ip[i]:
            zero_only_adequate.append(i)
        elif not endpoint:
            zero_only_blocked.append(i)
        if endpoint > max(cands):
            if len(cands) == max_candidates_per_sku:
                cands.pop(-2 if len(cands) > 3 else -1)
            cands.append(float(endpoint))
        q_arr = np.asarray(sorted(set(cands)), dtype=np.float64)

        pos_arr = ip[i] + q_arr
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
        sku_max_capacity=cap_vec.copy() if cap_vec is not None else None,
        zero_only_blocked_by_moq_cap=zero_only_blocked,
        zero_only_adequate_stock=zero_only_adequate,
    )


def _check_user_constraints(
    grid: CandidateGrid,
    selected_k: list[int],
    budget: float | None,
    total_capacity: float | None,
    category_budgets: dict[str, float] | None,
    min_portfolio_fill_rate: float | None,
) -> dict[str, Any]:
    """Audit exact UNROUNDED float64 quantities against the user's requested constraints."""
    chosen_q = np.array([grid.quantities[i][selected_k[i]] for i in range(grid.n_skus)], dtype=np.float64)
    chosen_cost = float(sum(grid.expected_costs[i][selected_k[i]] for i in range(grid.n_skus)))
    chosen_spend = float(sum(grid.spends[i][selected_k[i]] for i in range(grid.n_skus)))
    chosen_short = float(sum(grid.expected_shortages[i][selected_k[i]] for i in range(grid.n_skus)))
    chosen_bo_rem = float(sum(grid.backlog_remaining[i][selected_k[i]] for i in range(grid.n_skus)))
    chosen_cap_used = float(np.sum(grid.on_hand_plus_order + chosen_q))
    tot_exp_d = float(np.sum(grid.expected_demands))
    exp_fill_raw = max(0.0, min(1.0, 1.0 - chosen_short / tot_exp_d)) if tot_exp_d > 0.0 else None

    violations: list[str] = []
    binding: list[str] = []
    slack: dict[str, float | None] = {
        "budget_remaining": None,
        "capacity_remaining": None,
        "fill_rate_surplus": None,
    }
    additional_funding_required = 0.0
    capacity_excess_units = 0.0
    fill_rate_shortfall = 0.0

    if budget is not None:
        rem_b = float(budget) - chosen_spend
        slack["budget_remaining"] = round(rem_b, 4)
        if chosen_spend > float(budget) + 1e-6:
            violations.append(f"budget ({chosen_spend:.2f} > {budget:.2f})")
            additional_funding_required = chosen_spend - float(budget)
        elif abs(rem_b) <= max(1e-2, 0.005 * max(float(budget), 1.0)) or (budget > 0 and chosen_spend > 0 and min(float(np.min(grid.unit_costs)), 1.0) > rem_b):
            # Budget is binding when remaining cash cannot practically buy more units or is within 0.5%
            binding.append("budget")

    if total_capacity is not None:
        rem_c = float(total_capacity) - chosen_cap_used
        slack["capacity_remaining"] = round(rem_c, 4)
        if chosen_cap_used > float(total_capacity) + 1e-6:
            violations.append(f"capacity ({chosen_cap_used:.2f} > {total_capacity:.2f})")
            capacity_excess_units = chosen_cap_used - float(total_capacity)
        elif abs(rem_c) <= max(1e-2, 0.005 * max(float(total_capacity), 1.0)):
            binding.append("capacity")

    if category_budgets:
        cat_rem: dict[str, float] = {}
        for cat, lim in category_budgets.items():
            sp_c = float(sum(grid.spends[i][selected_k[i]] for i in range(grid.n_skus) if grid.categories[i] == cat))
            rc = float(lim) - sp_c
            cat_rem[cat] = round(rc, 4)
            if sp_c > float(lim) + 1e-6:
                violations.append(f"category:{cat} ({sp_c:.2f} > {lim:.2f})")
            elif abs(rc) <= max(1e-2, 0.005 * max(float(lim), 1.0)):
                binding.append(f"category:{cat}")
        slack["category_remaining"] = cat_rem  # type: ignore[assignment]

    if grid.sku_max_capacity is not None:
        sku_excess = np.maximum((grid.on_hand_plus_order + chosen_q) - grid.sku_max_capacity, 0.0)
        bad_idx = np.flatnonzero(sku_excess > 1e-6)
        if bad_idx.size > 0:
            violations.append(
                f"sku_capacity ({int(bad_idx.size)} SKU(s) exceed individual cap; max excess {float(np.max(sku_excess)):.2f})"
            )
            capacity_excess_units = max(capacity_excess_units, float(np.sum(sku_excess)))

    if min_portfolio_fill_rate is not None and tot_exp_d > 0.0 and exp_fill_raw is not None:
        max_short = (1.0 - float(min_portfolio_fill_rate)) * tot_exp_d
        surplus_fr = exp_fill_raw - float(min_portfolio_fill_rate)
        slack["fill_rate_surplus"] = round(surplus_fr, 6)
        if chosen_short > max_short + 1e-6:
            violations.append(f"min_fill_rate ({exp_fill_raw:.4f} < {min_portfolio_fill_rate:.4f})")
            fill_rate_shortfall = max(0.0, float(min_portfolio_fill_rate) - exp_fill_raw)
        elif surplus_fr <= 0.002:
            binding.append("min_fill_rate")

    return {
        "chosen_q": chosen_q,
        "chosen_cost": chosen_cost,
        "chosen_spend": chosen_spend,
        "chosen_short": chosen_short,
        "chosen_bo_rem": chosen_bo_rem,
        "chosen_cap_used": chosen_cap_used,
        "exp_fill_raw": exp_fill_raw,
        "violations": violations,
        "binding": binding,
        "slack": slack,
        "additional_funding_required": round(additional_funding_required, 2),
        "capacity_excess_units": round(capacity_excess_units, 2),
        "fill_rate_shortfall": round(fill_rate_shortfall, 5),
    }


def allocation_status(grid: CandidateGrid, i: int, quantity: float) -> tuple[str, float]:
    """Compare to the least-cost SKU candidate without portfolio constraints."""
    target = float(grid.quantities[i][int(np.argmin(grid.expected_costs[i]))])
    if quantity > 0:
        return ("partial" if quantity < target else "funded"), target
    if target > 0 or i in grid.zero_only_blocked_by_moq_cap:
        return "deferred", target
    return "no_order_needed", target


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
    is_reference_only: bool = False,
    relaxed_constraints: list[str] | None = None,
) -> dict[str, Any]:
    chk = _check_user_constraints(
        grid, selected_k, budget, total_capacity, category_budgets, min_portfolio_fill_rate
    )
    chosen_q = chk["chosen_q"]
    violations = list(extra_violations or []) + list(chk["violations"])
    is_feasible = len(violations) == 0
    statuses = [allocation_status(grid, i, qty)[0] for i, qty in enumerate(chosen_q)]

    if is_reference_only:
        final_status = status
    elif is_feasible or status in ("infeasible", "invalid_incumbent"):
        final_status = status
    else:
        final_status = f"{status}_constraint_violated"

    return {
        "method": method_name,
        "display_name": METHOD_DISPLAY_NAMES.get(method_name, method_name),
        "status": final_status,
        "is_reference_only": is_reference_only,
        "relaxed_constraints": list(relaxed_constraints or []),
        "is_feasible": is_feasible,
        "user_constraints_satisfied": is_feasible,
        "violated_constraints": violations,
        "binding_constraints": chk["binding"],
        "constraint_slack": chk["slack"],
        "additional_funding_required": chk["additional_funding_required"],
        "capacity_excess_units": chk["capacity_excess_units"],
        "fill_rate_shortfall": chk["fill_rate_shortfall"],
        "is_proven_optimal_on_grid": bool(is_proven_optimal_on_grid and (is_feasible or is_reference_only)),
        "optimality_scope": "discrete_candidate_grid",
        "mip_gap": mip_gap,
        "solve_time_sec": round(solve_time_sec, 4),
        "n_skus": grid.n_skus,
        "budget": round(float(budget), 2) if budget is not None else None,
        "budget_utilized": round(chk["chosen_spend"], 2),
        "budget_utilized_exact": chk["chosen_spend"],
        "budget_utilization_pct": (
            round(chk["chosen_spend"] / float(budget) * 100.0, 2)
            if (budget is not None and float(budget) > 0.0)
            else (0.0 if budget == 0.0 and chk["chosen_spend"] == 0.0 else None)
        ),
        "budget_unallocated": round(float(budget - chk["chosen_spend"]), 2) if budget is not None else None,
        "total_capacity": round(float(total_capacity), 2) if total_capacity is not None else None,
        "capacity_utilized": round(chk["chosen_cap_used"], 2),
        "expected_relevant_cost": round(chk["chosen_cost"], 2),
        "expected_relevant_cost_exact": chk["chosen_cost"],
        "expected_shortage_units": round(chk["chosen_short"], 2),
        "expected_backlog_remaining": round(chk["chosen_bo_rem"], 2),
        "expected_fill_rate": round(chk["exp_fill_raw"], 5) if chk["exp_fill_raw"] is not None else None,
        "total_order_qty": round(float(np.sum(chosen_q)), 2),
        "skus_ordered_count": int(np.count_nonzero(chosen_q)),
        **{f"skus_{status}_count": statuses.count(status)
           for status in ("funded", "partial", "deferred", "no_order_needed")},
        "cost_diff_vs_best_feasible": None,
        "cost_diff_pct_vs_best_feasible": None,
        "cost_diff_vs_milp": None,
        "cost_diff_pct_vs_milp": None,
        "is_tied_with_best_feasible": False,
        "is_near_best_feasible": False,
        "selected_k": selected_k,
        "selected_q": chosen_q,
    }


def _build_milp_matrices(
    grid: CandidateGrid,
    budget: float | None = None,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
) -> tuple[list[int], int, csc_matrix, np.ndarray, np.ndarray]:
    """Build sparse assignment + budget + capacity + category + fill-rate constraint matrix."""
    offsets: list[int] = []
    cur = 0
    for i in range(grid.n_skus):
        offsets.append(cur)
        cur += len(grid.quantities[i])
    n_vars = cur
    tot_d = float(np.sum(grid.expected_demands))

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
    if budget is not None:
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
    if min_portfolio_fill_rate is not None and tot_d > 0.0:
        max_short = (1.0 - float(min_portfolio_fill_rate)) * tot_d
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
    return offsets, n_vars, A, np.asarray(lb), np.asarray(ub)


def _validate_milp_incumbent(
    x: np.ndarray,
    offsets: list[int],
    grid: CandidateGrid,
) -> tuple[bool, list[int] | None, list[str]]:
    """Validate finiteness, binary {0,1} bounds, integrality, and exact SOS1 assignment."""
    n_vars = sum(len(q) for q in grid.quantities)
    if x.shape != (n_vars,) or np.any(~np.isfinite(x)):
        return False, None, ["non_finite_or_wrong_shape_incumbent"]
    if np.any((x < -1e-5) | (x > 1.0 + 1e-5)):
        return False, None, ["binary_bound_violation"]
    if np.any(np.abs(x - np.round(x)) > 1e-5):
        return False, None, ["integrality_violation"]
    xr = np.round(x)
    if np.any((xr != 0.0) & (xr != 1.0)):
        return False, None, ["binary_domain_violation"]
    selected_k: list[int] = []
    for i in range(grid.n_skus):
        k_len = len(grid.quantities[i])
        block = xr[offsets[i] : offsets[i] + k_len]
        if abs(float(np.sum(block)) - 1.0) > 1e-5:
            return False, None, [f"sos1_assignment_violation_sku_{i}"]
        selected_k.append(int(np.argmax(block)))
    return True, selected_k, []


def _format_gap(raw_gap: float | None) -> float | None:
    if raw_gap is None or not np.isfinite(raw_gap):
        return None
    return float(f"{float(raw_gap):.10g}")


def _run_milp(**kwargs) -> OptimizeResult:
    try:
        return milp(**kwargs)
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        return OptimizeResult(status=4, x=None, message=f"Solver error: {exc}")


def _certify_diag_status(res_status: int, raw_gap: float | None) -> tuple[str, bool]:
    is_exact = bool(res_status == 0 and raw_gap is not None and np.isfinite(raw_gap) and raw_gap <= 1e-9)
    if is_exact:
        return "solved_exact_on_grid", True
    if res_status == 0:
        return "solved_within_tolerance_on_grid", False
    if res_status == 1:
        return "time_limit_estimate", False
    if res_status == 2:
        return "infeasible_under_capacity_or_category", False
    return f"solver_status_{res_status}", False


def diagnose_infeasibility(
    grid: CandidateGrid,
    budget: float,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
    time_limit_sec: float = 10.0,
    *, proven_infeasible: bool = False,
) -> dict[str, Any]:
    """Compute actionable infeasibility diagnostics (proven vs grid-limited vs timeout)."""
    tot_d = float(np.sum(grid.expected_demands))
    min_possible_short = float(sum(float(np.min(s)) for s in grid.expected_shortages))
    max_grid_fill = max(0.0, min(1.0, 1.0 - min_possible_short / tot_d)) if tot_d > 0.0 else 1.0

    existing_stock = float(np.sum(grid.on_hand_plus_order))
    cap_conflict = bool(total_capacity is not None and existing_stock > float(total_capacity) + 1e-9)
    cap_excess = max(0.0, existing_stock - float(total_capacity)) if total_capacity is not None else 0.0

    sku_cap_conflict_count = 0
    sku_cap_excess = 0.0
    if grid.sku_max_capacity is not None:
        exc = np.maximum(grid.on_hand_plus_order - grid.sku_max_capacity, 0.0)
        sku_cap_conflict_count = int(np.sum(exc > 1e-6))
        sku_cap_excess = float(np.sum(exc))
    any_cap_conflict = cap_conflict or sku_cap_conflict_count > 0

    zero_only_blocked = len(grid.zero_only_blocked_by_moq_cap)
    zero_only_adequate = len(grid.zero_only_adequate_stock)
    min_pos_spend = [float(grid.spends[i][1]) for i in range(grid.n_skus) if len(grid.quantities[i]) > 1]
    skus_blocked_by_budget = int(sum(1 for s in min_pos_spend if s > float(budget) + 1e-9))

    # Auxiliary MILP 1: Maximize fill rate (= minimize expected shortage) under budget + capacity + categories
    max_fill_within_limits: float | None = None
    max_fill_status: str | None = None
    max_fill_solver_status: int | None = None
    max_fill_gap: float | None = None
    max_fill_gap_raw: float | None = None
    max_fill_certified = False
    max_fill_best_bound: float | None = None
    max_fill_dual_bound_raw: float | None = None
    if not any_cap_conflict and budget >= 0.0 and tot_d > 0.0:
        offsets, n_vars, A, lb, ub = _build_milp_matrices(
            grid, budget=budget, total_capacity=total_capacity, category_budgets=category_budgets, min_portfolio_fill_rate=None
        )
        c_sh = np.concatenate(grid.expected_shortages)
        r_mf = _run_milp(
            c=c_sh, integrality=np.ones(n_vars, dtype=np.int8), bounds=(np.zeros(n_vars), np.ones(n_vars)),
            constraints=LinearConstraint(A, lb, ub), options={"time_limit": time_limit_sec, "mip_rel_gap": 0.0},
        )
        max_fill_solver_status = int(r_mf.status)
        raw_mf_gap = getattr(r_mf, "mip_gap", None)
        mf_gap_val = float(raw_mf_gap) if (raw_mf_gap is not None and np.isfinite(raw_mf_gap)) else None
        max_fill_gap_raw = mf_gap_val
        max_fill_gap = _format_gap(mf_gap_val)
        st_lbl, exact_flag = _certify_diag_status(max_fill_solver_status, mf_gap_val)
        mf_dual = getattr(r_mf, "mip_dual_bound", None)
        if mf_dual is not None and np.isfinite(mf_dual):
            max_fill_dual_bound_raw = float(mf_dual)
            max_fill_best_bound = max(0.0, min(1.0, 1.0 - max_fill_dual_bound_raw / tot_d))
        if r_mf.status in (0, 1) and r_mf.x is not None:
            ok, sk, _ = _validate_milp_incumbent(np.asarray(r_mf.x, dtype=np.float64), offsets, grid)
            if ok and sk is not None:
                chk = _check_user_constraints(grid, sk, budget=budget, total_capacity=total_capacity, category_budgets=category_budgets, min_portfolio_fill_rate=None)
                if not chk["violations"]:
                    max_fill_within_limits = max(0.0, min(1.0, 1.0 - chk["chosen_short"] / tot_d))
                    max_fill_status = st_lbl
                    max_fill_certified = exact_flag
                else:
                    max_fill_status = "incumbent_constraint_violated"
                    max_fill_certified = False
            else:
                max_fill_status = "invalid_incumbent"
                max_fill_certified = False
        else:
            max_fill_status = st_lbl if max_fill_solver_status != 0 else "missing_incumbent"
            max_fill_certified = False

    # Auxiliary MILP 2: Minimum required budget for requested fill rate (subject to capacity + categories)
    min_budget_for_fill: float | None = None
    min_budget_exact: float | None = None
    min_budget_status: str | None = None
    min_budget_solver_status: int | None = None
    min_budget_gap: float | None = None
    min_budget_gap_raw: float | None = None
    min_budget_certified = False
    min_budget_best_bound: float | None = None
    min_budget_dual_bound_raw: float | None = None
    if min_portfolio_fill_rate is not None and not any_cap_conflict and tot_d > 0.0 and min_portfolio_fill_rate <= max_grid_fill + 1e-9:
        offsets, n_vars, A, lb, ub = _build_milp_matrices(
            grid, budget=None, total_capacity=total_capacity, category_budgets=category_budgets, min_portfolio_fill_rate=min_portfolio_fill_rate
        )
        c_sp = np.concatenate(grid.spends)
        r_mb = _run_milp(
            c=c_sp, integrality=np.ones(n_vars, dtype=np.int8), bounds=(np.zeros(n_vars), np.ones(n_vars)),
            constraints=LinearConstraint(A, lb, ub), options={"time_limit": time_limit_sec, "mip_rel_gap": 0.0},
        )
        min_budget_solver_status = int(r_mb.status)
        raw_mb_gap = getattr(r_mb, "mip_gap", None)
        mb_gap_val = float(raw_mb_gap) if (raw_mb_gap is not None and np.isfinite(raw_mb_gap)) else None
        min_budget_gap_raw = mb_gap_val
        min_budget_gap = _format_gap(mb_gap_val)
        st_lbl, exact_flag = _certify_diag_status(min_budget_solver_status, mb_gap_val)
        mb_dual = getattr(r_mb, "mip_dual_bound", None)
        if mb_dual is not None and np.isfinite(mb_dual):
            min_budget_dual_bound_raw = float(mb_dual)
            min_budget_best_bound = max(0.0, min_budget_dual_bound_raw)
        if r_mb.status in (0, 1) and r_mb.x is not None:
            ok, sk, _ = _validate_milp_incumbent(np.asarray(r_mb.x, dtype=np.float64), offsets, grid)
            if ok and sk is not None:
                chk = _check_user_constraints(grid, sk, budget=None, total_capacity=total_capacity, category_budgets=category_budgets, min_portfolio_fill_rate=min_portfolio_fill_rate)
                if not chk["violations"]:
                    min_budget_exact = float(chk["chosen_spend"])
                    min_budget_for_fill = float(Decimal(str(min_budget_exact)).quantize(Decimal("0.01"), rounding=ROUND_CEILING))
                    min_budget_status = st_lbl
                    min_budget_certified = exact_flag
                else:
                    min_budget_status = "incumbent_constraint_violated"
                    min_budget_certified = False
            else:
                min_budget_status = "invalid_incumbent"
                min_budget_certified = False
        else:
            min_budget_status = st_lbl if min_budget_solver_status != 0 else "missing_incumbent"
            min_budget_certified = False

    if budget < 0.0 or not np.isfinite(budget):
        inf_class = "invalid_input"
    elif min_portfolio_fill_rate is not None and min_portfolio_fill_rate > max_grid_fill + 1e-9:
        inf_class = "grid_limited_infeasible"
    elif cap_conflict:
        inf_class = "existing_stock_exceeds_capacity"
    elif sku_cap_conflict_count > 0:
        inf_class = "existing_sku_stock_exceeds_capacity"
    elif proven_infeasible or (min_budget_certified and min_budget_exact > budget + 1e-9):
        inf_class = "proven_infeasible_on_grid"
    else:
        inf_class = "unconfirmed"

    moq_notes: list[str] = []
    if zero_only_blocked > 0:
        moq_notes.append(f"{zero_only_blocked} SKU(s) needing replenishment have no positive candidate fitting MOQ/case-pack/capacity.")
    if zero_only_adequate > 0:
        moq_notes.append(f"{zero_only_adequate} SKU(s) already hold adequate opening inventory (only q=0 generated; not MOQ-blocked).")
    if skus_blocked_by_budget > 0:
        moq_notes.append(f"{skus_blocked_by_budget} SKU(s) have minimum MOQ/case-pack order cost exceeding the ${budget:,.2f} budget.")
    if sku_cap_conflict_count > 0:
        moq_notes.append(f"{sku_cap_conflict_count} SKU(s) have opening on-hand+on-order exceeding individual SKU capacity (total excess {sku_cap_excess:.2f} units).")

    return {
        "infeasibility_class": inf_class,
        "existing_stock_on_hand_plus_order": round(existing_stock, 2),
        "existing_stock_exceeds_capacity": cap_conflict,
        "existing_sku_stock_exceeds_capacity": sku_cap_conflict_count > 0,
        "sku_capacity_violation_count": sku_cap_conflict_count,
        "capacity_excess_units": round(max(cap_excess, sku_cap_excess), 2),
        "max_attainable_fill_rate_on_grid": round(max_grid_fill, 5),
        "max_attainable_fill_rate_within_limits": max_fill_within_limits,
        "max_attainable_fill_status": max_fill_status,
        "max_attainable_fill_solver_status": max_fill_solver_status,
        "max_attainable_fill_mip_gap": max_fill_gap,
        "max_attainable_fill_mip_gap_raw": max_fill_gap_raw,
        "max_attainable_fill_certified_exact": max_fill_certified,
        "max_attainable_fill_best_bound": max_fill_best_bound,
        "max_attainable_fill_dual_bound_raw": max_fill_dual_bound_raw,
        "requested_min_fill_rate": min_portfolio_fill_rate,
        "min_required_budget_for_requested_fill": min_budget_for_fill,
        "min_required_budget_for_requested_fill_exact": min_budget_exact,
        "min_required_budget_status": min_budget_status,
        "min_required_budget_solver_status": min_budget_solver_status,
        "min_required_budget_mip_gap": min_budget_gap,
        "min_required_budget_mip_gap_raw": min_budget_gap_raw,
        "min_required_budget_certified_exact": min_budget_certified,
        "min_required_budget_best_bound": min_budget_best_bound,
        "min_required_budget_dual_bound_raw": min_budget_dual_bound_raw,
        "skus_zero_only_on_grid_with_demand": zero_only_blocked,
        "skus_zero_only_adequate_stock": zero_only_adequate,
        "skus_min_order_exceeds_budget": skus_blocked_by_budget,
        "moq_case_pack_notes": moq_notes,
        "candidate_grid_note": "All diagnostics are computed strictly over the discrete candidate grid.",
    }


def solve_milp_highs(
    grid: CandidateGrid,
    budget: float,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
    time_limit_sec: float = 30.0,
    mip_rel_gap: float = 0.001,
    compute_diagnostics: bool = True,
) -> dict[str, Any]:
    """Solve the discrete Multiple-Choice Knapsack MILP via SciPy HiGHS."""
    t0 = time.perf_counter()
    if budget < 0.0 or not np.isfinite(budget):
        return {
            "method": "milp_highs",
            "display_name": METHOD_DISPLAY_NAMES["milp_highs"],
            "status": "infeasible",
            "reason": f"Invalid negative or non-finite budget: {budget}",
            "is_feasible": False,
            "user_constraints_satisfied": False,
            "is_reference_only": False,
            "violated_constraints": ["invalid_budget"],
            "binding_constraints": [],
            "constraint_slack": {},
            "is_proven_optimal_on_grid": False,
            "optimality_scope": "discrete_candidate_grid",
            "mip_gap": None,
            "solve_time_sec": round(time.perf_counter() - t0, 4),
            "infeasibility_diagnostics": diagnose_infeasibility(grid, budget, total_capacity, category_budgets, min_portfolio_fill_rate) if compute_diagnostics else None,
        }

    tot_d = float(np.sum(grid.expected_demands))
    min_possible_short = float(sum(float(np.min(s)) for s in grid.expected_shortages))
    max_grid_fill = max(0.0, min(1.0, 1.0 - min_possible_short / tot_d)) if tot_d > 0.0 else 1.0
    if min_portfolio_fill_rate is not None and not (0.0 <= min_portfolio_fill_rate <= 1.0):
        raise ValueError(f"min_portfolio_fill_rate must be in [0, 1], got {min_portfolio_fill_rate}")
    if min_portfolio_fill_rate is not None and tot_d > 0.0 and min_portfolio_fill_rate > max_grid_fill + 1e-9:
        diag = diagnose_infeasibility(grid, budget, total_capacity, category_budgets, min_portfolio_fill_rate) if compute_diagnostics else None
        return {
            "method": "milp_highs",
            "display_name": METHOD_DISPLAY_NAMES["milp_highs"],
            "status": "grid_limited_infeasible",
            "reason": f"Target fill rate {min_portfolio_fill_rate * 100:.2f}% exceeds max achievable on discrete candidate grid ({max_grid_fill * 100:.2f}%).",
            "is_feasible": False,
            "user_constraints_satisfied": False,
            "is_reference_only": False,
            "violated_constraints": ["grid_limited_fill_rate"],
            "binding_constraints": [],
            "constraint_slack": {},
            "is_proven_optimal_on_grid": False,
            "optimality_scope": "discrete_candidate_grid",
            "mip_gap": None,
            "solve_time_sec": round(time.perf_counter() - t0, 4),
            "n_skus": grid.n_skus,
            "budget": round(float(budget), 2),
            "infeasibility_diagnostics": diag,
        }

    if total_capacity is not None and float(np.sum(grid.on_hand_plus_order)) > float(total_capacity) + 1e-9:
        diag = diagnose_infeasibility(grid, budget, total_capacity, category_budgets, min_portfolio_fill_rate) if compute_diagnostics else None
        return {
            "method": "milp_highs",
            "display_name": METHOD_DISPLAY_NAMES["milp_highs"],
            "status": "infeasible",
            "reason": f"Existing on-hand + on-order ({np.sum(grid.on_hand_plus_order):.2f}) exceeds total_capacity ({total_capacity:.2f}).",
            "is_feasible": False,
            "user_constraints_satisfied": False,
            "is_reference_only": False,
            "violated_constraints": ["existing_stock_exceeds_capacity"],
            "binding_constraints": [],
            "constraint_slack": {},
            "is_proven_optimal_on_grid": False,
            "optimality_scope": "discrete_candidate_grid",
            "mip_gap": None,
            "solve_time_sec": round(time.perf_counter() - t0, 4),
            "n_skus": grid.n_skus,
            "budget": round(float(budget), 2),
            "infeasibility_diagnostics": diag,
        }

    if grid.sku_max_capacity is not None and np.any(grid.on_hand_plus_order > grid.sku_max_capacity + 1e-9):
        diag = diagnose_infeasibility(grid, budget, total_capacity, category_budgets, min_portfolio_fill_rate) if compute_diagnostics else None
        n_bad = int(np.sum(grid.on_hand_plus_order > grid.sku_max_capacity + 1e-9))
        return {
            "method": "milp_highs",
            "display_name": METHOD_DISPLAY_NAMES["milp_highs"],
            "status": "infeasible",
            "reason": f"Existing on-hand + on-order exceeds individual SKU capacity for {n_bad} SKU(s).",
            "is_feasible": False,
            "user_constraints_satisfied": False,
            "is_reference_only": False,
            "violated_constraints": ["existing_sku_stock_exceeds_capacity"],
            "binding_constraints": [],
            "constraint_slack": {},
            "is_proven_optimal_on_grid": False,
            "optimality_scope": "discrete_candidate_grid",
            "mip_gap": None,
            "solve_time_sec": round(time.perf_counter() - t0, 4),
            "n_skus": grid.n_skus,
            "budget": round(float(budget), 2),
            "infeasibility_diagnostics": diag,
        }

    offsets, n_vars, A, lb, ub = _build_milp_matrices(
        grid,
        budget=budget,
        total_capacity=total_capacity,
        category_budgets=category_budgets,
        min_portfolio_fill_rate=min_portfolio_fill_rate,
    )
    c_obj = np.concatenate(grid.expected_costs)
    res = _run_milp(
        c=c_obj,
        integrality=np.ones(n_vars, dtype=np.int8),
        bounds=(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(A, lb, ub),
        options={"time_limit": float(time_limit_sec), "mip_rel_gap": float(mip_rel_gap)},
    )
    elapsed = time.perf_counter() - t0
    status_map = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded", 4: "error"}
    raw_st = status_map.get(int(res.status), f"status_{res.status}")

    if res.status not in (0, 1) or res.x is None:
        diag = None
        if compute_diagnostics and res.status == 2:
            diag = diagnose_infeasibility(
                grid, budget, total_capacity, category_budgets, min_portfolio_fill_rate, proven_infeasible=True,
            )
        elif res.status not in (1, 2):
            raw_st = "solver_error"
            diag = {"infeasibility_class":"solver_error_unknown", "solver_status_code":int(res.status)}
        elif res.status == 1:
            diag = {"infeasibility_class": "solver_timeout_unknown", "candidate_grid_note": "HiGHS timed out before finding a feasible incumbent."}
        return {
            "method": "milp_highs",
            "display_name": METHOD_DISPLAY_NAMES["milp_highs"],
            "status": "time_limit_no_solution" if res.status == 1 else ("infeasible" if res.status == 2 else raw_st),
            "reason": str(getattr(res, "message", raw_st)),
            "is_feasible": False,
            "user_constraints_satisfied": False,
            "is_reference_only": False,
            "violated_constraints": [raw_st],
            "binding_constraints": [],
            "constraint_slack": {},
            "is_proven_optimal_on_grid": False,
            "optimality_scope": "discrete_candidate_grid",
            "mip_gap": None,
            "solve_time_sec": round(elapsed, 4),
            "n_skus": grid.n_skus,
            "budget": round(float(budget), 2),
            "infeasibility_diagnostics": diag,
        }

    ok_inc, selected_k, inc_viols = _validate_milp_incumbent(np.asarray(res.x, dtype=np.float64), offsets, grid)
    if not ok_inc or selected_k is None:
        return {
            "method": "milp_highs",
            "display_name": METHOD_DISPLAY_NAMES["milp_highs"],
            "status": "invalid_incumbent",
            "reason": f"Solver returned invalid incumbent: {inc_viols}",
            "is_feasible": False,
            "user_constraints_satisfied": False,
            "is_reference_only": False,
            "violated_constraints": inc_viols,
            "binding_constraints": [],
            "constraint_slack": {},
            "is_proven_optimal_on_grid": False,
            "optimality_scope": "discrete_candidate_grid",
            "mip_gap": None,
            "solve_time_sec": round(elapsed, 4),
            "n_skus": grid.n_skus,
            "budget": round(float(budget), 2),
        }

    raw_gap = getattr(res, "mip_gap", None)
    raw_gap_val: float | None = float(raw_gap) if (raw_gap is not None and np.isfinite(raw_gap)) else None
    gap = _format_gap(raw_gap_val)

    is_proven_zero_gap = bool(res.status == 0 and raw_gap_val is not None and raw_gap_val <= 1e-9)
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
    budget: float | None = None,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
) -> dict[str, Any]:
    """Compute unconstrained per-SKU optimum and honestly test it against the user's constraints."""
    t0 = time.perf_counter()
    sel = [int(np.argmin(grid.expected_costs[i])) for i in range(grid.n_skus)]
    relaxed: list[str] = []
    if budget is not None:
        relaxed.append("budget")
    if total_capacity is not None:
        relaxed.append("total_capacity")
    if category_budgets:
        relaxed.append("category_budgets")
    if min_portfolio_fill_rate is not None:
        relaxed.append("min_portfolio_fill_rate")
    return _evaluate_selection(
        grid,
        sel,
        "unconstrained",
        budget=budget,
        total_capacity=total_capacity,
        solve_time_sec=time.perf_counter() - t0,
        status="reference_unconstrained",
        is_proven_optimal_on_grid=True,
        category_budgets=category_budgets,
        min_portfolio_fill_rate=min_portfolio_fill_rate,
        is_reference_only=True,
        relaxed_constraints=relaxed,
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
        return {"method": "proportional", "display_name": METHOD_DISPLAY_NAMES["proportional"], "status": "infeasible", "is_feasible": False, "user_constraints_satisfied": False, "is_reference_only": False, "violated_constraints": ["invalid_budget"], "binding_constraints": [], "constraint_slack": {}, "solve_time_sec": round(time.perf_counter() - t0, 4)}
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
        return {"method": "highest_demand_first", "display_name": METHOD_DISPLAY_NAMES["highest_demand_first"], "status": "infeasible", "is_feasible": False, "user_constraints_satisfied": False, "is_reference_only": False, "violated_constraints": ["invalid_budget"], "binding_constraints": [], "constraint_slack": {}, "solve_time_sec": round(time.perf_counter() - t0, 4)}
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
        return {"method": "greedy_marginal_benefit", "display_name": METHOD_DISPLAY_NAMES["greedy_marginal_benefit"], "status": "infeasible", "is_feasible": False, "user_constraints_satisfied": False, "is_reference_only": False, "violated_constraints": ["invalid_budget"], "binding_constraints": [], "constraint_slack": {}, "solve_time_sec": round(time.perf_counter() - t0, 4)}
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
        return {"method": "exhaustive", "display_name": METHOD_DISPLAY_NAMES["exhaustive"], "status": "infeasible", "is_feasible": False}
    return _evaluate_selection(
        grid, best_sel, "exhaustive", budget=budget, total_capacity=total_capacity,
        solve_time_sec=time.perf_counter() - t0, status="optimal_exhaustive",
        is_proven_optimal_on_grid=True, category_budgets=category_budgets,
        min_portfolio_fill_rate=min_portfolio_fill_rate,
    )


def compute_budget_tradeoff_curve(
    grid: CandidateGrid,
    unc_spend: float,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
    fractions: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0),
    time_limit_sec: float = 5.0,
) -> list[dict[str, Any]]:
    """Evaluate same-grid MILP across exact budget fractions to visualize the cost/service frontier."""
    curve: list[dict[str, Any]] = []
    deadline = time.perf_counter() + time_limit_sec
    for frac in fractions:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        b_exact = 0.0 if frac == 0.0 else max(0.0, float(unc_spend) * float(frac))
        r = solve_milp_highs(
            grid,
            budget=b_exact,
            total_capacity=total_capacity,
            category_budgets=category_budgets,
            min_portfolio_fill_rate=min_portfolio_fill_rate,
            time_limit_sec=remaining,
            mip_rel_gap=0.0,
            compute_diagnostics=False,
        )
        curve.append({
            "budget_fraction": float(frac),
            "budget": round(b_exact, 2),
            "is_feasible": bool(r.get("is_feasible")),
            "status": r.get("status"),
            "is_proven_optimal_on_grid": bool(r.get("is_proven_optimal_on_grid", False)),
            "mip_gap": r.get("mip_gap"),
            "expected_relevant_cost": r.get("expected_relevant_cost"),
            "budget_utilized": r.get("budget_utilized"),
            "expected_fill_rate": r.get("expected_fill_rate"),
        })
    return curve


def compare_allocation_methods(
    grid: CandidateGrid,
    budget: float,
    total_capacity: float | None = None,
    category_budgets: dict[str, float] | None = None,
    min_portfolio_fill_rate: float | None = None,
    time_limit_sec: float = 30.0,
    mip_rel_gap: float = 0.001,
    include_tradeoff_curve: bool = False,
) -> dict[str, Any]:
    """Compare all 5 methods under IDENTICAL constraints with full Phase 6D explainability."""
    unc = solve_unconstrained(
        grid,
        budget=budget,
        total_capacity=total_capacity,
        category_budgets=category_budgets,
        min_portfolio_fill_rate=min_portfolio_fill_rate,
    )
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
        compute_diagnostics=True,
    )

    all_raw = {
        "unconstrained": unc,
        "proportional": prop,
        "highest_demand_first": hdf,
        "greedy_marginal_benefit": grd,
        "milp_highs": milp_res,
    }

    # Relative comparison STRICTLY among constrained feasible solutions (never unconstrained ref!)
    constrained_feas = [
        (k, v["expected_relevant_cost_exact"])
        for k, v in all_raw.items()
        if k != "unconstrained" and v.get("is_feasible") and v.get("expected_relevant_cost_exact") is not None
    ]
    best_feas_cost = min((c for _, c in constrained_feas), default=None)
    best_feas_methods = (
        [
            k
            for k, c in constrained_feas
            if c == best_feas_cost
        ]
        if best_feas_cost is not None
        else []
    )
    milp_cost = (
        milp_res.get("expected_relevant_cost_exact")
        if milp_res.get("is_feasible")
        else None
    )

    for k, v in all_raw.items():
        if k == "unconstrained" or not v.get("is_feasible") or v.get("expected_relevant_cost_exact") is None:
            continue
        ce = float(v["expected_relevant_cost_exact"])
        if best_feas_cost is not None:
            db = ce - best_feas_cost
            v["is_near_best_feasible"] = 0 < db <= 0.01 + 1e-9
            v["cost_diff_vs_best_feasible"] = db
            v["cost_diff_pct_vs_best_feasible"] = round(db / best_feas_cost * 100.0, 2) if best_feas_cost > 0 else None
            v["is_tied_with_best_feasible"] = k in best_feas_methods and len(best_feas_methods) > 1
        if milp_cost is not None:
            dm = ce - float(milp_cost)
            v["cost_diff_vs_milp"] = dm
            v["cost_diff_pct_vs_milp"] = round(dm / float(milp_cost) * 100.0, 2) if milp_cost > 0 else None

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in d.items()
            if k not in ("selected_k", "selected_q", "expected_relevant_cost_exact", "budget_utilized_exact")
        }

    zero_budget_note = None
    if (budget == 0.0 and min_portfolio_fill_rate is None and milp_res.get("is_feasible")
            and milp_res.get("user_constraints_satisfied") and not np.any(milp_res["selected_q"])):
        zero_budget_note = (
            "Zero procurement ($0 budget) is mathematically feasible when no minimum fill-rate floor is imposed: "
            "all SKUs select q = 0, existing on-hand and in-transit inventory fulfill partial demand, and unmet units "
            "are priced as expected shortage penalties inside relevant cost."
        )

    frontier_limit = min(5.0, time_limit_sec)
    frontier_start = time.perf_counter()
    tradeoff_curve = (
        compute_budget_tradeoff_curve(
            grid,
            unc_spend=float(unc["budget_utilized_exact"]),
            time_limit_sec=frontier_limit,
            total_capacity=total_capacity,
            category_budgets=category_budgets,
            min_portfolio_fill_rate=min_portfolio_fill_rate,
        )
        if include_tradeoff_curve
        else None
    )

    return {
        "n_skus": grid.n_skus,
        "budget": round(float(budget), 2),
        "total_capacity": round(float(total_capacity), 2) if total_capacity is not None else None,
        "min_portfolio_fill_rate": min_portfolio_fill_rate,
        "best_feasible_methods": best_feas_methods,
        "has_tie_for_best_feasible": len(best_feas_methods) > 1,
        "zero_procurement_explanation": zero_budget_note,
        "infeasibility_diagnostics": milp_res.get("infeasibility_diagnostics"),
        "budget_tradeoff_curve": tradeoff_curve,
        "frontier_time_limit_sec": frontier_limit if include_tradeoff_curve else None,
        "frontier_elapsed_sec": time.perf_counter() - frontier_start if include_tradeoff_curve else None,
        "frontier_truncated": tradeoff_curve is not None and len(tradeoff_curve) < 7,
        "near_tie_tolerance": 0.01,
        "methods": {k: _strip(v) for k, v in all_raw.items()},
        "raw_results": all_raw,
    }
