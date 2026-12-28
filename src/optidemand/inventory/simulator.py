"""Discrete-day chronological inventory simulator (single-SKU ledger & vectorized panel).

Both `simulate_single_sku` and `simulate_panel_vectorized` implement the EXACT SAME
10-step daily event ordering and conservation equations, verified by unit tests.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from optidemand.inventory.config import (
    InventoryPolicyParams,
    SkuCostArrays,
    apply_order_constraints,
    derive_sku_costs,
)

EVENT_ORDERING_SPEC: tuple[str, ...] = (
    "1. Receive due scheduled shipments (arrival_day == t) into on_hand.",
    "2. [Backorder mode] Fulfill prior backorders FIFO from available on_hand (opening pre-eval backlog tracked separately from eval-origin backlog).",
    "3. Compute available physical inventory.",
    "4. Observe day-t customer demand (>= 0).",
    "5. Immediately fulfill min(available, demand) from on_hand.",
    "6. Record unavailable units (lost_sales in lost_sales mode; new_backorder in backorder mode).",
    "7. Make replenishment decision on review days using end-of-day position = on_hand + on_order - backorder (strictly information known at t).",
    "8. Apply MOQ, case-pack rounding, and storage capacity constraints.",
    "9. Schedule arrival at t + lead_time_t (integer lead_time_t >= 0). If lead_time_t == 0, same-day receipt enters on_hand post-demand (arrival_day == t >= order_day). In backorder mode with settle_same_day_backorder=True, same-day receipt clears outstanding backlog before closing costs while leaving fulfilled_immediate unchanged.",
    "10. Record closing state (on_hand, on_order, backorder) and accrue daily holding, ordering, shortage/backorder, and committed procurement costs.",
)


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0.0:
        return None
    return float(num / den)


def _validate_lead_time_schedule(
    lead_time_schedule: np.ndarray | None,
    n_skus: int,
    t_len: int,
) -> np.ndarray | None:
    """Validate optional lead-time schedule strictly: shape (T,) or (N, T), finite integer >= 0."""
    if lead_time_schedule is None:
        return None
    raw = np.asarray(lead_time_schedule)
    if np.issubdtype(raw.dtype, np.bool_):
        raise ValueError("lead_time_schedule cannot be boolean.")
    if raw.ndim == 1:
        if raw.shape != (t_len,):
            raise ValueError(f"1D lead_time_schedule shape {raw.shape} != ({t_len},)")
    elif raw.ndim == 2:
        if raw.shape != (n_skus, t_len):
            raise ValueError(f"2D lead_time_schedule shape {raw.shape} != ({n_skus}, {t_len})")
    else:
        raise ValueError(f"lead_time_schedule must be 1D (T,) or 2D (N, T), got shape {raw.shape}")
    if np.issubdtype(raw.dtype, np.floating):
        if np.any(~np.isfinite(raw)) or np.any(raw != np.floor(raw)):
            raise ValueError("lead_time_schedule must contain exact finite integers (no fractional lead times).")
    elif not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"lead_time_schedule must have integer dtype, got {raw.dtype}")
    arr = raw.astype(np.int32)
    if np.any(arr < 0):
        raise ValueError("lead_time_schedule values must be >= 0.")
    return arr


def _resolve_lead_time_t(
    validated_schedule: np.ndarray | None,
    default_lead_time: int,
    t: int,
    n_skus: int,
) -> np.ndarray:
    if validated_schedule is None:
        return np.full(n_skus, int(default_lead_time), dtype=np.int32)
    if validated_schedule.ndim == 1:
        return np.full(n_skus, int(validated_schedule[t]), dtype=np.int32)
    return validated_schedule[:, t]


def _validate_initial_orders(
    initial_orders: list[tuple[int, float]] | None,
) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    if not initial_orders:
        return out
    for arr_d, qty in initial_orders:
        if not isinstance(arr_d, (int, np.integer)) or isinstance(arr_d, bool) or arr_d < 0:
            raise ValueError(f"Initial order arrival_day must be an integer >= 0, got {arr_d!r}")
        qf = float(qty)
        if not np.isfinite(qf) or qf < 0.0:
            raise ValueError(f"Initial order qty must be finite and >= 0, got {qty!r}")
        if qf > 0.0:
            out.append((int(arr_d), qf))
    return out


def simulate_panel_vectorized(
    demand: np.ndarray,
    retail_prices: np.ndarray | float,
    params: InventoryPolicyParams,
    order_fn: Callable[[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    initial_on_hand: np.ndarray | None = None,
    initial_pipeline: np.ndarray | None = None,
    initial_backorder: np.ndarray | None = None,
    lead_time_schedule: np.ndarray | None = None,
    record_daily_totals: bool = False,
    record_sku_traces: bool = False,
    assert_conservation: bool = True,
) -> dict[str, Any]:
    """Run exact chronological simulation over a panel `(N, T)` of SKUs."""
    d_arr = np.asarray(demand, dtype=np.float64)
    if d_arr.ndim != 2:
        raise ValueError(f"demand must be 2D (N, T), got shape {d_arr.shape}")
    if np.any(~np.isfinite(d_arr)) or np.any(d_arr < 0.0):
        raise ValueError("demand must be finite and non-negative.")

    n_skus, t_len = d_arr.shape
    if t_len == 0:
        raise ValueError("demand horizon T must be >= 1.")
    if params.warm_up_days >= t_len:
        raise ValueError(f"warm_up_days ({params.warm_up_days}) must be < horizon T ({t_len}).")

    if np.ndim(retail_prices) == 0:
        rp_vec = np.full(n_skus, float(retail_prices), dtype=np.float64)
    else:
        rp_vec = np.asarray(retail_prices, dtype=np.float64)
        if rp_vec.shape != (n_skus,):
            raise ValueError(f"retail_prices shape {rp_vec.shape} != ({n_skus},)")
    costs: SkuCostArrays = derive_sku_costs(rp_vec, params)

    on_hand = (
        np.zeros(n_skus, dtype=np.float64)
        if initial_on_hand is None
        else np.asarray(initial_on_hand, dtype=np.float64).copy()
    )
    if on_hand.shape != (n_skus,) or np.any(~np.isfinite(on_hand)) or np.any(on_hand < 0.0):
        raise ValueError("initial_on_hand must have shape (N,) and be finite non-negative.")

    backorder = (
        np.zeros(n_skus, dtype=np.float64)
        if initial_backorder is None
        else np.asarray(initial_backorder, dtype=np.float64).copy()
    )
    if backorder.shape != (n_skus,) or np.any(~np.isfinite(backorder)) or np.any(backorder < 0.0):
        raise ValueError("initial_backorder must have shape (N,) and be finite non-negative.")
    if params.mode == "lost_sales" and np.any(backorder > 0.0):
        raise ValueError("initial_backorder must be zero in lost_sales mode.")

    lt_sched = _validate_lead_time_schedule(lead_time_schedule, n_skus, t_len)
    max_lt = int(params.lead_time_days)
    if lt_sched is not None:
        max_lt = max(max_lt, int(np.max(lt_sched)))

    init_pipe_cols = 0 if initial_pipeline is None else int(initial_pipeline.shape[1])
    buf_len = max(t_len + max_lt + 1, init_pipe_cols + 1)
    sched_receipts = np.zeros((n_skus, buf_len), dtype=np.float64)
    if initial_pipeline is not None:
        ip = np.asarray(initial_pipeline, dtype=np.float64)
        if ip.ndim != 2 or ip.shape[0] != n_skus or np.any(~np.isfinite(ip)) or np.any(ip < 0.0):
            raise ValueError("initial_pipeline must be finite non-negative with shape (N, K).")
        sched_receipts[:, :init_pipe_cols] += ip
    on_order = np.sum(sched_receipts, axis=1)

    eval_start = int(params.warm_up_days)
    rev_period = int(params.review_period_days)
    rev_off = int(params.review_offset) % rev_period

    # Accumulators strictly over [eval_start, t_len)
    tot_demand = 0.0
    tot_fulfilled_imm = 0.0
    tot_fulfilled_bo = 0.0
    tot_fulfilled_open_bo = 0.0
    tot_fulfilled_eval_bo = 0.0
    tot_lost = 0.0
    tot_new_bo = 0.0
    tot_receipts = 0.0
    tot_order_qty = 0.0
    tot_order_count = 0
    tot_holding_cost = 0.0
    tot_ordering_cost = 0.0
    tot_shortage_cost = 0.0
    tot_backorder_event_cost = 0.0
    tot_backorder_daily_cost = 0.0
    tot_procurement_ordered = 0.0
    tot_procurement_received = 0.0
    tot_revenue = 0.0
    tot_cogs_fulfilled = 0.0
    tot_goodwill_lost_cost = 0.0
    tot_on_hand_sum = 0.0
    tot_position_sum = 0.0
    tot_stockout_sku_days = 0
    tot_pos_demand_sku_days = 0
    tot_stockout_on_pos_demand_days = 0

    sku_demand = np.zeros(n_skus, dtype=np.float64)
    sku_fulfilled_imm = np.zeros(n_skus, dtype=np.float64)
    sku_lost = np.zeros(n_skus, dtype=np.float64)
    sku_new_bo = np.zeros(n_skus, dtype=np.float64)
    sku_holding_cost = np.zeros(n_skus, dtype=np.float64)
    sku_ordering_cost = np.zeros(n_skus, dtype=np.float64)
    sku_shortage_cost = np.zeros(n_skus, dtype=np.float64)
    sku_on_hand_sum = np.zeros(n_skus, dtype=np.float64)
    sku_order_count = np.zeros(n_skus, dtype=np.int32)
    sku_stockout_days = np.zeros(n_skus, dtype=np.int32)

    # FIFO tracking of pre-evaluation opening backlog (fixes eventual_fill_rate > 1.0!)
    opening_bo_remaining = np.zeros(n_skus, dtype=np.float64)

    # Cycle service level tracking: complete cycles have length == rev_period; partial reported separately
    cycle_has_stockout = np.zeros(n_skus, dtype=bool)
    cycle_has_demand = np.zeros(n_skus, dtype=bool)
    cycle_days = 0
    tot_complete_cycles = 0
    tot_complete_cycles_no_stockout = 0
    tot_complete_pos_cycles = 0
    tot_complete_pos_cycles_no_stockout = 0
    tot_partial_cycles = 0
    tot_partial_cycles_no_stockout = 0

    eval_open_on_hand = np.zeros(n_skus, dtype=np.float64)
    eval_open_on_order = np.zeros(n_skus, dtype=np.float64)
    eval_open_backorder = np.zeros(n_skus, dtype=np.float64)

    daily_totals: list[dict[str, float]] | None = [] if record_daily_totals else None
    traces: dict[str, np.ndarray] | None = None
    if record_sku_traces:
        traces = {
            k: np.zeros((n_skus, t_len), dtype=np.float64)
            for k in (
                "opening_on_hand",
                "opening_on_order",
                "opening_backorder",
                "receipts_scheduled",
                "receipts_same_day",
                "fulfilled_backorder",
                "demand",
                "fulfilled_immediate",
                "lost_sales",
                "new_backorder",
                "order_qty",
                "closing_on_hand",
                "closing_on_order",
                "closing_backorder",
                "inventory_position_post",
                "holding_cost",
                "ordering_cost",
                "shortage_cost",
                "backorder_cost",
                "procurement_cost_ordered",
            )
        }

    for t in range(t_len):
        in_eval = t >= eval_start
        if t == eval_start:
            eval_open_on_hand = on_hand.copy()
            eval_open_on_order = on_order.copy()
            eval_open_backorder = backorder.copy()
            opening_bo_remaining = backorder.copy()
            cycle_has_stockout.fill(False)
            cycle_has_demand.fill(False)
            cycle_days = 0

        open_oh = on_hand.copy() if (traces is not None or assert_conservation) else on_hand
        open_oo = on_order.copy() if (traces is not None or assert_conservation) else on_order
        open_bo = backorder.copy() if (traces is not None or assert_conservation) else backorder

        # Step 1: Receive due scheduled shipments arriving on day t
        rec_sched = sched_receipts[:, t].copy()
        sched_receipts[:, t] = 0.0
        on_hand = on_hand + rec_sched
        on_order = np.maximum(on_order - rec_sched, 0.0)

        # Step 2: Process prior backorders FIFO (backorder mode only)
        if params.mode == "backorder":
            ful_bo_sched = np.minimum(on_hand, backorder)
            on_hand = on_hand - ful_bo_sched
            backorder = backorder - ful_bo_sched
        else:
            ful_bo_sched = np.zeros(n_skus, dtype=np.float64)

        # Step 3 & 4: Observe day-t demand
        d_t = d_arr[:, t]

        # Step 5 & 6: Immediately fulfill demand and record unavailable units
        ful_imm = np.minimum(on_hand, d_t)
        short_t = d_t - ful_imm
        on_hand = on_hand - ful_imm

        if params.mode == "lost_sales":
            lost_t = short_t
            new_bo_t = np.zeros(n_skus, dtype=np.float64)
        else:
            lost_t = np.zeros(n_skus, dtype=np.float64)
            new_bo_t = short_t
            backorder = backorder + new_bo_t

        # Step 7 & 8: Replenishment decision on review days using strictly known state at t
        rec_same_day = np.zeros(n_skus, dtype=np.float64)
        ord_qty = np.zeros(n_skus, dtype=np.float64)
        ful_bo_same_day = np.zeros(n_skus, dtype=np.float64)
        is_review = (t % rev_period) == rev_off
        if is_review:
            inv_pos_pre_order = on_hand + on_order - backorder
            raw_q = np.asarray(order_fn(t, on_hand, on_order, backorder, inv_pos_pre_order), dtype=np.float64)
            if raw_q.shape != (n_skus,):
                raise ValueError(f"order_fn returned shape {raw_q.shape}, expected ({n_skus},)")
            ord_qty = apply_order_constraints(raw_q, on_hand, on_order, backorder, params)

            # Step 9: Schedule arrivals strictly at t + lead_time_t (integer >= 0)
            ord_pos = ord_qty > 0.0
            if np.any(ord_pos):
                lt_t = _resolve_lead_time_t(lt_sched, params.lead_time_days, t, n_skus)
                pos_idx = np.flatnonzero(ord_pos)
                for idx in pos_idx:
                    lt_i = int(lt_t[idx])
                    q_i = float(ord_qty[idx])
                    if lt_i == 0:
                        rec_same_day[idx] += q_i
                    else:
                        arr_day = t + lt_i
                        if arr_day >= sched_receipts.shape[1]:
                            extra = arr_day - sched_receipts.shape[1] + 1
                            sched_receipts = np.pad(sched_receipts, ((0, 0), (0, extra)))
                        sched_receipts[idx, arr_day] += q_i
                on_hand = on_hand + rec_same_day
                on_order = on_order + (ord_qty - rec_same_day)

                # Optional settlement of backlog from L=0 same-day receipt (does NOT alter ful_imm!)
                if params.mode == "backorder" and params.settle_same_day_backorder and np.any(rec_same_day > 0.0):
                    ful_bo_same_day = np.minimum(rec_same_day, backorder)
                    on_hand = on_hand - ful_bo_same_day
                    backorder = backorder - ful_bo_same_day

        ful_bo_total = ful_bo_sched + ful_bo_same_day
        rec_total = rec_sched + rec_same_day
        inv_pos_post = on_hand + on_order - backorder

        # Split delayed fulfillment FIFO into pre-eval opening backlog vs eval-origin backlog
        if in_eval and params.mode == "backorder":
            ful_open_bo = np.minimum(ful_bo_total, opening_bo_remaining)
            opening_bo_remaining = opening_bo_remaining - ful_open_bo
            ful_eval_bo = ful_bo_total - ful_open_bo
        else:
            ful_open_bo = np.zeros(n_skus, dtype=np.float64)
            ful_eval_bo = np.zeros(n_skus, dtype=np.float64)

        # Step 10: Daily costs
        hold_c = on_hand * costs.holding_per_day
        ordered_flag = (ord_qty > 0.0).astype(np.float64)
        ord_c = ordered_flag * costs.fixed_ordering_cost + ord_qty * costs.variable_ordering_cost
        proc_ord_c = ord_qty * costs.unit_cost
        proc_rec_c = rec_total * costs.unit_cost
        if params.mode == "lost_sales":
            short_c = lost_t * costs.lost_sale_penalty
            gw_c = lost_t * costs.goodwill_penalty
            bo_evt_c = np.zeros(n_skus, dtype=np.float64)
            bo_day_c = np.zeros(n_skus, dtype=np.float64)
            delivered_t = ful_imm
        else:
            short_c = np.zeros(n_skus, dtype=np.float64)
            gw_c = np.zeros(n_skus, dtype=np.float64)
            bo_evt_c = new_bo_t * costs.backorder_event_penalty
            bo_day_c = backorder * costs.backorder_daily_penalty
            delivered_t = ful_imm + ful_bo_total

        if assert_conservation:
            if np.any(on_hand < -1e-9):
                raise AssertionError(f"Negative on_hand physical inventory at t={t}: min={on_hand.min()}")
            if np.any(on_order < -1e-9):
                raise AssertionError(f"Negative on_order pipeline at t={t}: min={on_order.min()}")
            if params.mode == "lost_sales":
                err_oh = np.max(np.abs(on_hand - (open_oh + rec_total - ful_imm)))
                err_d = np.max(np.abs(d_t - (ful_imm + lost_t)))
                if err_oh > 1e-7 or err_d > 1e-7:
                    raise AssertionError(f"Lost-sales conservation failed at t={t}: err_oh={err_oh}, err_d={err_d}")
            else:
                err_oh = np.max(np.abs(on_hand - (open_oh + rec_total - ful_bo_total - ful_imm)))
                err_bo = np.max(np.abs(backorder - (open_bo + d_t - ful_bo_total - ful_imm)))
                if err_oh > 1e-7 or err_bo > 1e-7:
                    raise AssertionError(f"Backorder conservation failed at t={t}: err_oh={err_oh}, err_bo={err_bo}")
            err_pipe = np.max(np.abs(on_order - (open_oo + ord_qty - rec_total)))
            if err_pipe > 1e-7:
                raise AssertionError(f"Pipeline conservation failed at t={t}: err_pipe={err_pipe}")

        if traces is not None:
            traces["opening_on_hand"][:, t] = open_oh
            traces["opening_on_order"][:, t] = open_oo
            traces["opening_backorder"][:, t] = open_bo
            traces["receipts_scheduled"][:, t] = rec_sched
            traces["receipts_same_day"][:, t] = rec_same_day
            traces["fulfilled_backorder"][:, t] = ful_bo_total
            traces["demand"][:, t] = d_t
            traces["fulfilled_immediate"][:, t] = ful_imm
            traces["lost_sales"][:, t] = lost_t
            traces["new_backorder"][:, t] = new_bo_t
            traces["order_qty"][:, t] = ord_qty
            traces["closing_on_hand"][:, t] = on_hand
            traces["closing_on_order"][:, t] = on_order
            traces["closing_backorder"][:, t] = backorder
            traces["inventory_position_post"][:, t] = inv_pos_post
            traces["holding_cost"][:, t] = hold_c
            traces["ordering_cost"][:, t] = ord_c
            traces["shortage_cost"][:, t] = short_c
            traces["backorder_cost"][:, t] = bo_evt_c + bo_day_c
            traces["procurement_cost_ordered"][:, t] = proc_ord_c

        if in_eval:
            tot_demand += float(np.sum(d_t))
            tot_fulfilled_imm += float(np.sum(ful_imm))
            tot_fulfilled_bo += float(np.sum(ful_bo_total))
            tot_fulfilled_open_bo += float(np.sum(ful_open_bo))
            tot_fulfilled_eval_bo += float(np.sum(ful_eval_bo))
            tot_lost += float(np.sum(lost_t))
            tot_new_bo += float(np.sum(new_bo_t))
            tot_receipts += float(np.sum(rec_total))
            tot_order_qty += float(np.sum(ord_qty))
            tot_order_count += int(np.sum(ordered_flag))
            tot_holding_cost += float(np.sum(hold_c))
            tot_ordering_cost += float(np.sum(ord_c))
            tot_shortage_cost += float(np.sum(short_c))
            tot_backorder_event_cost += float(np.sum(bo_evt_c))
            tot_backorder_daily_cost += float(np.sum(bo_day_c))
            tot_procurement_ordered += float(np.sum(proc_ord_c))
            tot_procurement_received += float(np.sum(proc_rec_c))
            tot_revenue += float(np.sum(delivered_t * costs.retail_price))
            tot_cogs_fulfilled += float(np.sum(delivered_t * costs.unit_cost))
            tot_goodwill_lost_cost += float(np.sum(gw_c))
            tot_on_hand_sum += float(np.sum(on_hand))
            tot_position_sum += float(np.sum(inv_pos_post))
            so_mask = short_t > 1e-9
            pos_d_mask = d_t > 1e-9
            tot_stockout_sku_days += int(np.sum(so_mask))
            tot_pos_demand_sku_days += int(np.sum(pos_d_mask))
            tot_stockout_on_pos_demand_days += int(np.sum(so_mask & pos_d_mask))

            sku_demand += d_t
            sku_fulfilled_imm += ful_imm
            sku_lost += lost_t
            sku_new_bo += new_bo_t
            sku_holding_cost += hold_c
            sku_ordering_cost += ord_c
            sku_shortage_cost += short_c + bo_evt_c + bo_day_c
            sku_on_hand_sum += on_hand
            sku_order_count += ordered_flag.astype(np.int32)
            sku_stockout_days += so_mask.astype(np.int32)

            cycle_has_stockout |= so_mask
            cycle_has_demand |= pos_d_mask
            cycle_days += 1

            if is_review or t == t_len - 1:
                if cycle_days == rev_period:
                    tot_complete_cycles += n_skus
                    tot_complete_cycles_no_stockout += int(np.sum(~cycle_has_stockout))
                    tot_complete_pos_cycles += int(np.sum(cycle_has_demand))
                    tot_complete_pos_cycles_no_stockout += int(np.sum(cycle_has_demand & (~cycle_has_stockout)))
                else:
                    tot_partial_cycles += n_skus
                    tot_partial_cycles_no_stockout += int(np.sum(~cycle_has_stockout))
                cycle_has_stockout.fill(False)
                cycle_has_demand.fill(False)
                cycle_days = 0

            if daily_totals is not None:
                daily_totals.append(
                    {
                        "day_index": int(t),
                        "demand": float(np.sum(d_t)),
                        "fulfilled_immediate": float(np.sum(ful_imm)),
                        "fulfilled_backorder": float(np.sum(ful_bo_total)),
                        "lost_sales": float(np.sum(lost_t)),
                        "new_backorder": float(np.sum(new_bo_t)),
                        "receipts": float(np.sum(rec_total)),
                        "order_qty": float(np.sum(ord_qty)),
                        "closing_on_hand": float(np.sum(on_hand)),
                        "closing_on_order": float(np.sum(on_order)),
                        "closing_backorder": float(np.sum(backorder)),
                        "holding_cost": float(np.sum(hold_c)),
                        "ordering_cost": float(np.sum(ord_c)),
                        "shortage_cost": float(np.sum(short_c + bo_evt_c + bo_day_c)),
                    }
                )

    eval_days = t_len - eval_start
    total_sku_days = n_skus * eval_days
    avg_on_hand = tot_on_hand_sum / eval_days
    avg_pos = tot_position_sum / eval_days
    avg_daily_demand = tot_demand / eval_days

    term_oh_val = float(np.sum(on_hand * costs.unit_cost))
    term_oo_val = float(np.sum(on_order * costs.unit_cost))
    open_oh_val = float(np.sum(eval_open_on_hand * costs.unit_cost))
    open_oo_val = float(np.sum(eval_open_on_order * costs.unit_cost))

    # Optional unresolved terminal backlog continuation liability (backorder mode only)
    term_bo_liability = (
        float(np.sum(backorder * costs.backorder_event_penalty))
        if (params.mode == "backorder" and params.apply_terminal_backlog_liability)
        else 0.0
    )

    total_bo_cost = tot_backorder_event_cost + tot_backorder_daily_cost
    # PRIMARY policy ranking metric: holding + ordering + shortage/backorder (+ terminal backlog liability)
    total_relevant_cost = (
        tot_holding_cost + tot_ordering_cost + tot_shortage_cost + total_bo_cost + term_bo_liability
    )

    # Consistent profit-oriented accounting (never mixes COGS + forgone margin without revenue!)
    simulated_gross_profit = tot_revenue - tot_cogs_fulfilled
    simulated_net_operating_profit = (
        simulated_gross_profit
        - tot_holding_cost
        - tot_ordering_cost
        - tot_goodwill_lost_cost
        - total_bo_cost
        - term_bo_liability
    )

    if params.terminal_valuation == "salvage_at_cost":
        net_inventory_cost_consumed = (
            open_oh_val + open_oo_val + tot_procurement_ordered - term_oh_val - term_oo_val
        )
    else:
        net_inventory_cost_consumed = tot_procurement_ordered

    if assert_conservation:
        pipe_delta = (
            float(np.sum(on_order))
            - float(np.sum(eval_open_on_order))
            - (tot_order_qty - tot_receipts)
        )
        if abs(pipe_delta) > 1e-5:
            raise AssertionError(f"Eval-window pipeline conservation error: {pipe_delta}")
        if params.mode == "lost_sales":
            oh_delta = (
                float(np.sum(on_hand))
                - float(np.sum(eval_open_on_hand))
                - (tot_receipts - tot_fulfilled_imm)
            )
            if abs(oh_delta) > 1e-5:
                raise AssertionError(f"Eval-window lost-sales conservation error: {oh_delta}")
        else:
            oh_delta = (
                float(np.sum(on_hand))
                - float(np.sum(eval_open_on_hand))
                - (tot_receipts - tot_fulfilled_bo - tot_fulfilled_imm)
            )
            bo_delta = (
                float(np.sum(backorder))
                - float(np.sum(eval_open_backorder))
                - (tot_demand - tot_fulfilled_bo - tot_fulfilled_imm)
            )
            if abs(oh_delta) > 1e-5 or abs(bo_delta) > 1e-5:
                raise AssertionError(
                    f"Eval-window backorder conservation error: oh={oh_delta}, bo={bo_delta}"
                )

    annualized_fulfilled = (tot_fulfilled_imm + tot_fulfilled_bo) * (365.0 / eval_days)
    # Use complete cycles when present; fallback to None if no complete cycle fits eval window
    csl_all = _safe_div(tot_complete_cycles_no_stockout, tot_complete_cycles)
    csl_pos = _safe_div(tot_complete_pos_cycles_no_stockout, tot_complete_pos_cycles)
    csl_incl_partial = _safe_div(
        tot_complete_cycles_no_stockout + tot_partial_cycles_no_stockout,
        tot_complete_cycles + tot_partial_cycles,
    )

    metrics: dict[str, Any] = {
        "mode": params.mode,
        "terminal_valuation": params.terminal_valuation,
        "n_skus": n_skus,
        "total_days": t_len,
        "warm_up_days": eval_start,
        "eval_days": eval_days,
        "total_demand": round(tot_demand, 2),
        "fulfilled_immediate": round(tot_fulfilled_imm, 2),
        "fulfilled_backorder": round(tot_fulfilled_bo, 2),
        "fulfilled_opening_backlog": round(tot_fulfilled_open_bo, 2),
        "fulfilled_eval_backlog": round(tot_fulfilled_eval_bo, 2),
        "lost_sales": round(tot_lost, 2),
        "new_backorders": round(tot_new_bo, 2),
        "ending_backorder": round(float(np.sum(backorder)), 2),
        "units_short": round(tot_lost if params.mode == "lost_sales" else tot_new_bo, 2),
        "fill_rate": _safe_div(tot_fulfilled_imm, tot_demand),
        "eventual_fill_rate": _safe_div(tot_fulfilled_imm + tot_fulfilled_eval_bo, tot_demand),
        "cycle_service_level": csl_all,
        "cycle_service_level_pos_demand": csl_pos,
        "cycle_service_level_incl_partial": csl_incl_partial,
        "eval_cycles_count": int(tot_complete_cycles),
        "eval_pos_cycles_count": int(tot_complete_pos_cycles),
        "eval_partial_cycles_count": int(tot_partial_cycles),
        "stockout_day_rate": _safe_div(tot_stockout_sku_days, total_sku_days),
        "stockout_rate_on_pos_demand_days": _safe_div(
            tot_stockout_on_pos_demand_days, tot_pos_demand_sku_days
        ),
        "avg_on_hand_inventory": round(avg_on_hand, 2),
        "avg_inventory_position": round(avg_pos, 2),
        "days_of_inventory": _safe_div(avg_on_hand, avg_daily_demand),
        "inventory_turnover_annualized": _safe_div(annualized_fulfilled, avg_on_hand),
        "order_count": int(tot_order_count),
        "order_frequency_per_sku_day": _safe_div(tot_order_count, total_sku_days),
        "total_order_qty": round(tot_order_qty, 2),
        "avg_order_size": _safe_div(tot_order_qty, tot_order_count),
        "holding_cost": round(tot_holding_cost, 2),
        "ordering_cost": round(tot_ordering_cost, 2),
        "stockout_cost": round(tot_shortage_cost, 2),
        "backorder_cost": round(total_bo_cost, 2),
        "backorder_event_cost": round(tot_backorder_event_cost, 2),
        "backorder_daily_cost": round(tot_backorder_daily_cost, 2),
        "terminal_backlog_liability": round(term_bo_liability, 2),
        # PRIMARY policy ranking metric (lower is better; NO double-counting with COGS!)
        "total_relevant_cost": round(total_relevant_cost, 2),
        # Separate profit-and-loss and cash accounting diagnostics (DO NOT mix COGS + lost margin!)
        "simulated_revenue": round(tot_revenue, 2),
        "cogs_fulfilled_diagnostic": round(tot_cogs_fulfilled, 2),
        "simulated_gross_profit": round(simulated_gross_profit, 2),
        "simulated_net_operating_profit": round(simulated_net_operating_profit, 2),
        "procurement_expenditure_ordered_diagnostic": round(tot_procurement_ordered, 2),
        "procurement_expenditure_received_diagnostic": round(tot_procurement_received, 2),
        "opening_inventory_value": round(open_oh_val, 2),
        "opening_pipeline_value": round(open_oo_val, 2),
        "terminal_inventory_value": round(term_oh_val, 2),
        "terminal_pipeline_value": round(term_oo_val, 2),
        "net_inventory_cost_consumed_diagnostic": round(net_inventory_cost_consumed, 2),
        "ending_on_hand_units": round(float(np.sum(on_hand)), 2),
        "ending_on_order_units": round(float(np.sum(on_order)), 2),
        "products_with_stockout": int(np.sum(sku_stockout_days > 0)),
    }

    return {
        "metrics": metrics,
        "per_sku": {
            "demand": sku_demand,
            "fulfilled_immediate": sku_fulfilled_imm,
            "lost_sales": sku_lost,
            "new_backorder": sku_new_bo,
            "holding_cost": sku_holding_cost,
            "ordering_cost": sku_ordering_cost,
            "shortage_cost": sku_shortage_cost,
            "avg_on_hand": sku_on_hand_sum / eval_days,
            "order_count": sku_order_count,
            "stockout_days": sku_stockout_days,
            "ending_on_hand": on_hand.copy(),
            "ending_on_order": on_order.copy(),
            "ending_backorder": backorder.copy(),
        },
        "daily_totals": daily_totals,
        "traces": traces,
        "event_ordering": list(EVENT_ORDERING_SPEC),
    }


def simulate_single_sku(
    demand: np.ndarray,
    retail_price: float,
    params: InventoryPolicyParams,
    order_fn: Callable[[int, float, float, float, float], float],
    initial_on_hand: float = 0.0,
    initial_orders: list[tuple[int, float]] | None = None,
    initial_backorder: float = 0.0,
    lead_time_schedule: np.ndarray | None = None,
) -> dict[str, Any]:
    """Single-SKU chronological simulation returning a complete human-auditable daily ledger."""
    d_1d = np.asarray(demand, dtype=np.float64)
    if d_1d.ndim != 1:
        raise ValueError(f"demand must be 1D (T,), got shape {d_1d.shape}")

    init_pipe: np.ndarray | None = None
    if initial_orders:
        validated = _validate_initial_orders(initial_orders)
        if validated:
            max_arr = max(d for d, _ in validated)
            init_pipe = np.zeros((1, max_arr + 1), dtype=np.float64)
            for arr_d, qty in validated:
                init_pipe[0, arr_d] += qty

    def _wrapped_order_fn(
        t: int,
        oh: np.ndarray,
        oo: np.ndarray,
        bo: np.ndarray,
        pos: np.ndarray,
    ) -> np.ndarray:
        q = float(order_fn(t, float(oh[0]), float(oo[0]), float(bo[0]), float(pos[0])))
        return np.array([q], dtype=np.float64)

    res = simulate_panel_vectorized(
        demand=d_1d[None, :],
        retail_prices=float(retail_price),
        params=params,
        order_fn=_wrapped_order_fn,
        initial_on_hand=np.array([float(initial_on_hand)], dtype=np.float64),
        initial_pipeline=init_pipe,
        initial_backorder=np.array([float(initial_backorder)], dtype=np.float64),
        lead_time_schedule=lead_time_schedule,
        record_daily_totals=False,
        record_sku_traces=True,
        assert_conservation=True,
    )
    traces = res["traces"]
    ledger: list[dict[str, float | int]] = []
    for t in range(len(d_1d)):
        row: dict[str, float | int] = {"day_index": int(t)}
        for k, mat in traces.items():
            row[k] = round(float(mat[0, t]), 6)
        ledger.append(row)

    return {
        "metrics": res["metrics"],
        "ledger": ledger,
        "event_ordering": res["event_ordering"],
    }
