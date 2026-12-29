"""Independent RC2 B ledger, paired CRN, allocation and export regressions."""

from __future__ import annotations

import csv
import io
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from optidemand.api.app import create_app
from optidemand.api.repositories.experiments import ExperimentRepository
from optidemand.api.repositories.jobs import JobRepository
from optidemand.api.schemas.inventory import (
    POLICY_IDS,
    CustomInventoryParams,
    CustomSimulateRequest,
)
from optidemand.api.services import inventory as inv
from optidemand.api.services.worker import execute_job
from optidemand.api.settings import APISettings
from optidemand.inventory import optimizer as opt
from optidemand.inventory.config import InventoryPolicyParams
from optidemand.inventory.monte_carlo import (
    CumulativeResidualPool,
    compute_sku_protection_plan,
    paired_policy_metrics,
    paired_stat,
    run_mc_policy_comparison,
)
from optidemand.inventory.simulator import simulate_single_sku

BASE = "/api/v1/datasets"
MODEL = "last_value_naive"
IDENTITY = (
    "dataset_id",
    "dataset_version",
    "model_name",
    "model_artifact_id",
    "experiment_id",
    "artifact_sha256",
    "manifest_sha256",
    "forecast_origin_date",
    "trained_horizon_days",
    "validation_days",
)
METRICS = (
    "relevant_cost",
    "fill_rate",
    "cycle_service_level",
    "units_short",
    "stockout_probability",
)


@pytest.fixture
def client(tmp_path):
    settings = APISettings(
        environment="test",
        database_url=f"sqlite:///{tmp_path.as_posix()}/rc2.db",
        storage_dir=tmp_path / "storage",
        enable_dispatcher=False,
        auto_migrate=True,
    )
    with TestClient(create_app(settings)) as cl:
        yield cl


def frame(days=84):
    return pd.DataFrame(
        dict(
            date=pd.date_range("2025-01-01", periods=days),
            store_id="A",
            item_id="001",
            units_sold=np.arange(days) % 13,
            category="C",
        )
    )


def upload(cl, df=None):
    df = frame() if df is None else df
    r = cl.post(
        BASE + "/upload",
        files={"file": ("d.csv", df.to_csv(index=False).encode(), "text/csv")},
        data={"name": "Inv"},
    )
    assert r.status_code == 201, r.text
    return BASE + "/" + r.json()["id"]


def train(cl, url, h=14):
    r = cl.post(url + "/train", json={"models": [MODEL], "horizon_days": h, "validation_days": 14})
    assert r.status_code == 200, r.text
    return cl.get(url + "/models").json()[0]


def post(cl, url, route, **kw):
    r = cl.post(url + "/inventory/" + route, json=kw)
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("mode", ["lost_sales", "backorder"])
@pytest.mark.parametrize("lead", [0, 1, 7, 21])
def test_hand_ledger(mode, lead):
    # Demand is 3 on day 0, 1 on day 1, 2 on day 2, 3 on day 7.
    # Initial stock 1, pipeline 2 due day 1. Two fixed POs arrive L days after review.
    demand = [3, 1, 2, 0, 0, 0, 0, 3] + [0] * 22
    orders = {0: 4, 7: 2}
    params = InventoryPolicyParams(
        mode=mode,
        lead_time_days=lead,
        review_period_days=7,
        holding_cost_per_unit_day_override=0.25,
        fixed_ordering_cost=2,
        lost_sale_penalty_override=3,
        backorder_event_penalty_override=1,
        backorder_holding_per_unit_day_override=0.5,
    )
    result = simulate_single_sku(
        np.array(demand),
        10,
        params,
        lambda t, *_: orders.get(t, 0),
        initial_on_hand=1,
        initial_orders=[(1, 2)],
    )
    stock, pipe, back = 1, 2, 0
    for t, row in enumerate(result["ledger"]):
        assert (row["opening_on_hand"], row["opening_on_order"], row["opening_backorder"]) == (
            stock,
            pipe,
            back,
        )
        received = 2 * (t == 1) + (orders.get(t - lead, 0) if lead else 0)
        pipe -= received
        stock += received
        cleared = min(stock, back)
        stock -= cleared
        back -= cleared
        sold = min(stock, demand[t])
        stock -= sold
        short = demand[t] - sold
        lost = short if mode == "lost_sales" else 0
        back += short - lost
        order = orders.get(t, 0)
        immediate = order if lead == 0 else 0
        pipe += order - immediate
        settled = min(immediate, back)
        back -= settled
        stock += immediate - settled
        expected = dict(
            receipts_scheduled=received,
            receipts_same_day=immediate,
            order_qty=order,
            fulfilled_immediate=sold,
            fulfilled_backorder=cleared + settled,
            lost_sales=lost,
            new_backorder=short - lost,
            closing_on_hand=stock,
            closing_on_order=pipe,
            closing_backorder=back,
            inventory_position_post=stock + pipe - back,
            holding_cost=stock / 4,
            ordering_cost=2 * bool(order),
            shortage_cost=3 * lost,
            backorder_cost=short - lost + back / 2,
        )
        assert {k: row[k] for k in expected} == expected, (t, row)
    assert result["metrics"]["total_demand"] == 9
    assert result["metrics"]["units_short"] >= 2


@pytest.mark.parametrize("lead,p", [(0, 7), (1, 7), (7, 13), (21, 27)])
def test_review_origin_ramp_spike_and_boundary(tmp_path, monkeypatch, lead, p):
    df = frame(70).rename(columns={"units_sold": "quantity"}).assign(price=10.0)
    df["quantity"] = np.arange(1, 71, dtype=float)
    df.loc[42, "quantity"] = 1000
    pq = tmp_path / "panel.parquet"
    df.to_parquet(pq)
    arr = np.arange(101.0, 129.0)
    arr[0] = 999
    np.save(tmp_path / f"val_pred_{MODEL}.npy", arr[None, :])
    (tmp_path / f"val_pred_{MODEL}_meta.json").write_text(
        json.dumps(
            dict(
                n_skus=1,
                eval_days=28,
                origin_date="2025-02-11",
                eval_start_date="2025-02-12",
                eval_end_date="2025-03-11",
            )
        )
    )

    def inspect(**kw):
        providers = kw["forecast_providers"]
        for t in (0, 7, 21, 27):
            cut = 43 + t
            hist = df.quantity.to_numpy()[:cut]
            np.testing.assert_array_equal(providers["snaive7"](t, p)[0], np.resize(hist[-7:], p))
            np.testing.assert_allclose(providers["ma28"](t, p), hist[-28:].mean())
            expected = [arr[min(t + 1 + h, 27)] for h in range(p)]
            np.testing.assert_array_equal(providers["lgbm"](t, p)[0], expected)
        return {"metrics": {}}

    monkeypatch.setattr(inv, "run_policy_backtest", inspect)
    req = CustomSimulateRequest(
        model_name=MODEL,
        eval_days=28,
        strict_model=True,
        params=CustomInventoryParams(lead_time_days=lead),
    )
    out = inv.simulate_custom_inventory(pq, tmp_path, req, True)
    assert out["prediction_boundary_max_padded_days"] == p


def test_evaluation_gaps_are_not_observed_zero(client):
    df = frame()
    missing = upload(client, df.drop(79))
    r = client.post(missing + "/inventory/simulate", json={})
    assert r.status_code == 422 and r.json()["error"]["code"] == "incomplete_evaluation_panel"
    df.loc[79, "units_sold"] = 0
    assert post(client, upload(client, df), "simulate")["missing_calendar_cells_in_eval"] == 0


def test_per_path_donor_short_history_and_selected_only():
    pool = CumulativeResidualPool(np.array([[0.0], [2.0]]), np.ones((2, 1)))
    for seed in [7, 42]:
        draws = pool.sample_protection_demand(np.ones(2), 1, 1000, seed, sku_indices=np.array([0]))
        assert draws.shape == (1, 1000) and set(draws[0]) == {0.0, 2.0}
    short = CumulativeResidualPool(np.array([[0.0, 2.0]]), np.ones((1, 2)))
    assert short.sample_protection_demand(np.array([14.0]), 14, 300).std() > 0
    big = CumulativeResidualPool(np.ones((2000, 40)), np.ones((2000, 40)))
    assert big.sample_protection_demand(
        np.ones(2000), 7, 1000, sku_indices=np.array([42])
    ).shape == (1, 1000)


def test_protection_exact_and_canonical_tie(client):
    df = frame(42).assign(units_sold=0.1)
    df.loc[41, "category"] = "final"
    second = frame(1).assign(item_id="002", units_sold=4.2)
    url = upload(client, pd.concat([df, second]))
    h7 = train(client, url, 7)
    h6 = train(client, url, 6)
    for route in ("recommend", "optimize"):
        args = dict(params={"lead_time_days": 0}, strict_horizon=True, strict_model=True)
        r = client.post(url + "/inventory/" + route, json={**args, "model_artifact_id": h6["id"]})
        assert r.status_code == 422 and r.json()["error"]["code"] == "horizon_not_trained"
        out = post(client, url, route, **args, model_artifact_id=h7["id"])
        assert out["forecast_metadata"]["requested_horizon_days"] == 7
        assert out["model_artifact_id"] == h7["id"]
        row = out if route == "recommend" else out["recommendations"][0]
        assert (row["item_id"], row["category"]) == ("001", "final")
        assert out["residual_sampling"]["method"] == "historical_mean_proxy"


def test_identity_across_all_routes_and_exports(client):
    url = upload(client)
    model = train(client, url)
    train(client, url, 7)
    for route in ["recommend", "simulate", "monte-carlo", "monte-carlo/compare", "optimize"]:
        extra = {"n_paths": 20} if "monte" in route else {}
        if route.endswith("compare"):
            extra["stress"] = {}
        body = dict(model_name=MODEL, model_artifact_id=model["id"], **extra)
        r = post(client, url, route, **body)
        exported = client.get("/api/v1/exports/" + r["result_id"]).json()
        for k in IDENTITY:
            assert exported[k] == r[k] == model[k]
        for key, val, status in [
            ("model_name", "seasonal_naive_7", 422),
            ("model_artifact_id", "mdl_missing", 404),
        ]:
            assert (
                client.post(url + "/inventory/" + route, json={**body, key: val}).status_code
                == status
            )
    fallback = post(client, url, "simulate", model_name=MODEL, eval_days=21)
    assert fallback["fallback_used"] and all(fallback[k] is None for k in IDENTITY[3:7])
    assert (
        client.post(
            url + "/inventory/simulate", json={"model_artifact_id": model["id"], "eval_days": 21}
        ).status_code
        == 422
    )


def test_full_precision_constraints_and_signed_target(client, monkeypatch):
    samples = np.array([0.0] * 99 + [100.0])

    def draws(*args, **kwargs):
        assert len(kwargs["sku_indices"]) == 1
        return samples[None, :]

    monkeypatch.setattr(CumulativeResidualPool, "sample_protection_demand", draws)
    url = upload(client)
    steps = post(client, url, "recommend", params={"target_fill_rate": None})["plan"][
        "calculation_steps"
    ]
    assert steps["signed_target_adjustment"] == -1 and steps["target_order_up_to"] == 0
    assert steps["selected_target_source"] == "cycle_service_level"
    samples[:] = 4.123456789
    out = post(
        client,
        url,
        "recommend",
        current_inventory=0.1234567,
        params={
            "target_fill_rate": None,
            "min_order_qty": 5,
            "case_pack_size": 4,
            "max_storage_capacity": 7,
        },
    )
    stages = out["plan"]["calculation_steps"]
    assert stages["preliminary_order_qty"] == 4.123456789 - 0.1234567
    assert [stages[k] for k in ("after_moq_qty", "after_case_pack_qty", "after_capacity_qty")] == [
        5,
        8,
        0,
    ]
    assert (
        compute_sku_protection_plan(np.array([0.0] * 99 + [100]), 0, target_fill_rate=0.95)[
            "selected_target_source"
        ]
        == "fill_rate"
    )


@pytest.mark.parametrize(
    "stress", [{}, dict(demand_multiplier=1.25, lead_time_delta_days=2, variable_delay=True)]
)
def test_crn_order_and_batch_invariance(client, stress):
    url = upload(client)
    train(client, url)

    def compare(batch, ids):
        return post(
            client,
            url,
            "monte-carlo/compare",
            stress=stress,
            n_paths=20,
            seed=31,
            horizon_days=14,
            policy_ids=ids,
            batch_size=batch,
        )

    r = compare(1, POLICY_IDS)
    assert (
        r["policies"]
        == compare(7, POLICY_IDS[::-1])["policies"]
        == compare(20, POLICY_IDS)["policies"]
    )
    assert (
        r["paired"]
        and r["delta_direction"] == "stress_minus_baseline"
        and r["crn_scheme"] == "path_indexed_v1"
    )
    assert not r["baseline_scenario"]["synthetic_stress"]
    assert r["stress_scenario"]["synthetic_stress"] == bool(stress)
    assert r["horizon_days"] == 14
    assert r["effective_config"]["required_forecast_days"] == (26 if stress else 21)
    assert r["policies"]["lgbm_forecast_driven"]["forecast_model_used"] == MODEL
    for key, policy in r["policies"].items():
        assert policy["policy_id"] == key
        if stress:
            assert policy["relevant_cost"]["mean_delta"] != 0
            continue
        assert policy["probability_cost_tie"] == 1 and policy["probability_stress_cost_higher"] == 0
        assert policy["p95_cost_delta"] == 0
        for metric in METRICS:
            stat = policy[metric]
            assert stat["n_pairs"] == 20
            for field in ("mean_delta", "sd_delta", "mc_se_delta", "ci95_low_mc", "ci95_high_mc"):
                assert stat[field] == 0.0


def test_joint_validity_masks_and_marginal_p95():
    x = np.array([np.nan, 0.5, 0.6, np.nan])
    y = np.array([0.1, 0.4, np.nan, np.nan])
    one = paired_stat(x, y)
    assert one["n_pairs"] == 1 and one["mean_delta"] == pytest.approx(-0.1)
    assert all(one[k] is None for k in ["sd_delta", "mc_se_delta", "ci95_low_mc", "ci95_high_mc"])
    a, b = np.array([0.0, 10.0, 2.0, 3.0]), np.array([11.0, 2.0, 2.0, 12.0])
    metrics = paired_policy_metrics(
        dict(fill_rate=x, relevant_cost=a), dict(fill_rate=y, relevant_cost=b)
    )
    assert metrics["probability_cost_tie"] == 0.25
    assert metrics["probability_stress_cost_higher"] == 0.5
    assert metrics["p95_cost_delta"] == np.percentile(b, 95) - np.percentile(a, 95)
    d = b - a
    se = d.std(ddof=1) / 2
    cost = metrics["relevant_cost"]
    assert cost["mc_se_delta"] == se and cost["ci95_low_mc"] == d.mean() - 1.96 * se


def test_zero_demand_null_and_stresses(client):
    url = upload(client, frame().assign(units_sold=0))
    for shock in (
        dict(holding_cost_multiplier=1.2),
        dict(shortage_penalty_multiplier=2),
        dict(lead_time_delta_days=1),
        dict(variable_delay=True),
        dict(demand_multiplier=1.1),
    ):
        r = post(
            client, url, "monte-carlo/compare", n_paths=1, stress=shock, policy_ids=["ss_policy"]
        )
        assert r["stress_scenario"]["synthetic_stress"]
        policy = r["policies"]["ss_policy"]
        assert policy["zero_demand_paths_baseline"] == policy["zero_demand_paths_stress"] == 1
        assert policy["fill_rate"].pop("n_pairs") == 0 and set(policy["fill_rate"].values()) == {
            None
        }
        assert policy["units_short"]["n_pairs"] == policy["relevant_cost"]["n_pairs"] == 1
    for lead, shock in [(0, {"lead_time_delta_days": -1}), (21, {"variable_delay": True})]:
        for endpoint, payload in [
            ("monte-carlo", shock),
            ("monte-carlo/compare", dict(stress=shock)),
        ]:
            assert (
                client.post(
                    url + "/inventory/" + endpoint,
                    json=dict(params=dict(lead_time_days=lead), **payload),
                ).status_code
                == 422
            )


def test_demand_prefix_and_advancing_mc_providers(client, monkeypatch):
    pool = CumulativeResidualPool(
        np.arange(60.0).reshape(2, 30), np.zeros((2, 30)), store_ids=np.array(["A", "B"])
    )

    def sample(h):
        return pool.sample_daily_demand_paths(np.ones((2, h)), 20)

    np.testing.assert_array_equal(sample(14), sample(16)[:, :, :14])
    df = frame().assign(units_sold=np.arange(84))
    url = upload(client, df)

    def inspect(**kw):
        assert kw["yhat_daily"].shape == (1, 14)
        for t in [0, 7]:
            for provider in kw["forecast_providers"].values():
                np.testing.assert_array_equal(
                    provider(t, 13)[0], np.resize(np.arange(77, 84), 21)[t + 1 : t + 14]
                )
        return {}

    monkeypatch.setattr(inv, "run_mc_policy_comparison", inspect)
    client.post(
        url + "/train",
        json={"models": ["seasonal_naive_7"], "horizon_days": 21, "validation_days": 14},
    ).raise_for_status()
    post(client, url, "monte-carlo", model_name="seasonal_naive_7", strict_horizon=True)


def test_subcent_shortage_retained():
    policy = "lgbm_forecast_driven"
    r = run_mc_policy_comparison(
        policies=(policy,),
        yhat_daily=np.array([[0.004]]),
        retail_prices=np.ones(1),
        base_params=InventoryPolicyParams(
            lead_time_days=0, review_period_days=1, fixed_ordering_cost=0, annual_holding_rate=0
        ),
        hist_daily_mean=np.zeros(1),
        hist_daily_std=np.zeros(1),
        pool=CumulativeResidualPool(np.ones((1, 35)), np.ones((1, 35))),
        forecast_providers={"lgbm": lambda t, h: np.zeros((1, h))},
        n_paths=4,
        initial_on_hand=np.zeros(1),
    )
    summary = r["policies"][policy]
    assert summary["expected_units_short"] == 0.004 and summary["portfolio_stockout_prob"] == 1
    assert summary["mean_relevant_cost"] == pytest.approx(0.0012)
    assert summary["mean_fill_rate"] == 0


@pytest.mark.parametrize("n", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(10))
def test_exhaustive_independent_oracle(n, seed):
    # Enumerate only the candidate quantities. Recompute every constraint, cost and
    # shortage directly from the demand draws, without engine evaluation helpers.
    rng = np.random.default_rng(100 * n + seed)
    prices = rng.integers(3, 21, n).astype(float)
    opening = rng.integers(0, 4, n).astype(float)
    samples = rng.integers(1, 14, (n, 17)).astype(float)
    packs = rng.integers(1, 4, n)
    moqs = rng.integers(1, 5, n)
    caps = opening + rng.integers(7, 22, n)
    cats = ["AB"[i % 2] for i in range(n)]
    budget = [0, 20, 35, 80, 200][seed % 5] * n
    cap = opening.sum() + (5 + seed) * n
    fill = [1, 0.4, 0.6, 0.7, 0.0][seed % 5]
    params = InventoryPolicyParams(
        fixed_ordering_cost=1.7, annual_holding_rate=0.24, lost_margin_multiplier=1.1
    )
    grid = opt.build_candidate_grid(
        samples,
        opening,
        opening,
        prices,
        params,
        categories=cats,
        sku_min_order_qty=moqs,
        sku_case_pack=packs,
        sku_max_capacity=caps,
        max_candidates_per_sku=4,
    )
    options = []
    for i in range(n):
        choices = []
        for q in grid.quantities[i]:
            assert q == 0 or (q >= moqs[i] and q % packs[i] == 0)
            assert q + opening[i] <= caps[i]
            net = opening[i] + q - samples[i]
            shortage = np.maximum(0, -net).mean()
            holding = prices[i] * 0.7 * 0.24 * 13 / 365 * np.maximum(0, net).mean()
            cost = holding + 1.7 * (q > 0) + prices[i] * 0.3 * 1.1 * shortage
            choices.append((q, q * prices[i] * 0.7, shortage, cost))
        options.append(choices)
    valid = {}
    for combo in itertools.product(*options):
        qty, spends, short, costs = zip(*combo, strict=True)
        if sum(spends) > budget + 1e-9 or sum(spends[::2]) > budget * 0.6 + 1e-9:
            continue
        if sum(qty) + sum(opening) > cap or sum(short) > (1 - fill) * samples.sum() / 17 + 1e-9:
            continue
        valid[qty] = sum(costs)
    result = opt.solve_milp_highs(
        grid,
        budget,
        total_capacity=cap,
        category_budgets={"A": budget * 0.6},
        min_portfolio_fill_rate=fill,
        compute_diagnostics=False,
        mip_rel_gap=0,
    )
    assert bool(valid) == result["is_feasible"]
    if valid:
        assert result["is_proven_optimal_on_grid"]
        best = min(valid.values())
        assert valid[tuple(result["selected_q"])] == pytest.approx(best, abs=1e-8)
        assert result["expected_relevant_cost_exact"] == pytest.approx(best, abs=1e-8)
    else:
        assert result["status"] in ("infeasible", "grid_limited_infeasible")


def grid_for(samples, opening=0, **params):
    stock = np.array([float(opening)])
    return opt.build_candidate_grid(
        np.array([samples]), stock, stock, np.array([10.0]), InventoryPolicyParams(**params)
    )


def test_extreme_grid_and_classification(client):
    grid = grid_for([1] * 99 + [100])
    assert max(grid.quantities[0]) == 100
    result = opt.solve_milp_highs(grid, 1000, min_portfolio_fill_rate=1)
    assert result["is_feasible"] and result["selected_q"][0] == 100
    url = upload(client, frame().assign(units_sold=1))
    for days, budget, label in [
        (0, 200, "funded"),
        (0, 42, "partial"),
        (0, 0, "deferred"),
        (14, 0, "no_order_needed"),
    ]:
        out = post(client, url, "optimize", initial_days_of_supply=days, budget=budget)
        rec = out["recommendations"][0]
        assert rec["allocation_status"] == label and rec["allocation_reason"]
        assert out["optimization"]["methods"]["milp_highs"][f"skus_{label}_count"] == 1


def test_funding_rounding_and_opening_conflict():
    grid = grid_for([1] * 100, unit_cost_override=7.004)
    diag = opt.solve_milp_highs(grid, 0, min_portfolio_fill_rate=1)["infeasibility_diagnostics"]
    assert diag["min_required_budget_for_requested_fill"] == 7.01
    assert diag["min_required_budget_for_requested_fill_exact"] == pytest.approx(7.004)
    assert diag["min_required_budget_certified_exact"] and diag[
        "min_required_budget_best_bound"
    ] == pytest.approx(7.004)
    conflict = opt.compare_allocation_methods(grid_for([1], 9), budget=0, total_capacity=4)
    assert conflict["zero_procurement_explanation"] is None
    assert (
        conflict["infeasibility_diagnostics"]["infeasibility_class"]
        == "existing_stock_exceeds_capacity"
    )
    assert opt.compare_allocation_methods(grid, budget=0)["zero_procurement_explanation"]


def test_ties_percentages_and_frontier_deadline(monkeypatch):
    grid = grid_for([0])
    result = opt.compare_allocation_methods(grid, 10)
    assert result["has_tie_for_best_feasible"]
    milp = result["methods"]["milp_highs"]
    assert milp["cost_diff_pct_vs_best_feasible"] is None and milp["cost_diff_pct_vs_milp"] is None

    def solve(cost):
        return lambda *a, **k: dict(is_feasible=True, expected_relevant_cost_exact=cost)

    for name, diff in [
        ("milp_highs", 0),
        ("proportional", 0),
        ("highest_demand_first", 0.005),
        ("greedy_marginal_benefit", 100),
    ]:
        monkeypatch.setattr(opt, "solve_" + name, solve(1e6 + diff))
    res = opt.compare_allocation_methods(grid, 10)
    assert set(res["best_feasible_methods"]) == {"milp_highs", "proportional"}
    assert res["methods"]["highest_demand_first"]["is_near_best_feasible"]
    assert not res["methods"]["greedy_marginal_benefit"]["is_near_best_feasible"]
    limits = []

    def slow(*args, **kwargs):
        limits.append(kwargs["time_limit_sec"])
        return {}

    monkeypatch.setattr(opt, "time", SimpleNamespace(perf_counter=lambda: len(limits) * 2))
    monkeypatch.setattr(opt, "solve_milp_highs", slow)
    curve = opt.compute_budget_tradeoff_curve(grid, 100, time_limit_sec=5)
    assert len(curve) == 3 and limits == [5, 3, 1]


def assert_export(client, result_id, url, allowed, model=None):
    endpoint = "/api/v1/exports/" + result_id
    data = client.get(endpoint).json()
    assert data["dataset_id"] == url.split("/")[-1] and data["dataset_version"] == 1
    if model:
        for key in IDENTITY:
            assert data[key] == model[key], key
    response = client.get(endpoint + "?fmt=csv")
    if allowed:
        row = next(csv.DictReader(io.StringIO(response.text)))
        assert row["export_mode"] == "ACTIONABLE" and "order_qty" in row
        assert row["dataset_id"] == data["dataset_id"]
    else:
        assert (
            response.status_code == 409
            and response.json()["error"]["code"] == "optimization_infeasible"
        )
        assert data["export_mode"] == "DIAGNOSTIC_NOT_ACTIONABLE"
    diagnostic = client.get(endpoint + "?fmt=csv&mode=diagnostic")
    assert (
        diagnostic.status_code == 200 and "DIAGNOSTIC" in diagnostic.headers["content-disposition"]
    )
    row = next(csv.DictReader(io.StringIO(diagnostic.text)))
    assert row["export_mode"] == "DIAGNOSTIC_NOT_ACTIONABLE" and "order_qty" not in row
    assert row["dataset_id"] == data["dataset_id"] and row["dataset_version"] == "1"
    if model:
        assert row["model_artifact_id"] == model["id"]


@pytest.mark.parametrize("allowed", [True, False])
def test_real_workflow_and_standalone_exports(client, allowed):
    url = upload(client)
    payload = dict(
        models=[MODEL],
        initial_days_of_supply_opt=0,
        min_fill_rate_pct=100,
        budget=5000 if allowed else 0,
    )
    r = client.post(
        "/api/v1/jobs",
        json=dict(
            job_type="full_workflow",
            dataset_id=url.split("/")[-1],
            dataset_version=1,
            payload=payload,
        ),
    )
    r.raise_for_status()
    state = client.app.state
    cfg = state.settings
    with state.session_factory() as db:
        job, token = JobRepository(db).claim_next_queued_job(lease_sec=60)
    assert (
        execute_job(
            job_id=job.id,
            worker_token=token,
            database_url=cfg.database_url,
            storage_dir=cfg.storage_dir,
            lease_sec=60,
            environment="test",
        )
        == 0
    )
    with state.session_factory() as db:
        result = ExperimentRepository(db).get_result_by_job("local", job.id)
        assert result.summary_json["optimize"]["actionable_export_allowed"] == allowed
    model = client.get(url + "/models").json()[0]
    direct = post(
        client,
        url,
        "optimize",
        initial_days_of_supply=0,
        min_fill_rate_pct=100,
        budget=payload["budget"],
    )
    train(client, url, 7)
    assert_export(client, result.id, url, allowed, model)
    assert_export(client, direct["result_id"], url, allowed, model)


@pytest.mark.parametrize(
    "status,expected",
    [(1, "timeout_no_incumbent"), (4, "solver_error"), (0, "verification_failed")],
)
def test_solver_failures_and_nested_export_gate(client, monkeypatch, status, expected):
    url = upload(client)

    def fail(c, **kwargs):
        return SimpleNamespace(
            status=status, x=np.zeros_like(c) if status != 1 else None, message="forced"
        )

    monkeypatch.setattr(opt, "milp", fail)
    out = post(client, url, "optimize")
    assert out["feasibility_status"] == expected
    assert not out["actionable_export_allowed"] and not out["recommendations"]
    assert_export(client, out["result_id"], url, False)
    with client.app.state.session_factory() as db:
        rec = ExperimentRepository(db).create_result(
            owner_id="local",
            dataset_id=url.split("/")[-1],
            dataset_version=1,
            result_type="full_workflow",
            summary={"optimize": out},
        )
    assert_export(client, rec.id, url, False)


def test_uncertified_budget_and_solver_exception(monkeypatch):
    grid = grid_for([1], unit_cost_override=7.004)

    def timeout(c, **kwargs):
        return SimpleNamespace(status=1, x=np.array([0.0, 1.0]), mip_gap=0.3, mip_dual_bound=3.0)

    monkeypatch.setattr(opt, "milp", timeout)
    diag = opt.diagnose_infeasibility(grid, budget=0, min_portfolio_fill_rate=1)
    assert (
        not diag["min_required_budget_certified_exact"]
        and diag["min_required_budget_best_bound"] == 3
    )
    assert diag["min_required_budget_for_requested_fill"] == 7.01
    assert diag["infeasibility_class"] == "unconfirmed"

    def broken(**kwargs):
        raise RuntimeError("HiGHS failed")

    monkeypatch.setattr(opt, "milp", broken)
    assert opt.solve_milp_highs(grid, 100)["status"] == "solver_error"


def test_sparse_donors_and_single_sku_pool_size(monkeypatch):
    many = 10000
    active = np.ones((many, 56), dtype=bool)
    panel = SimpleNamespace(
        sales_wide=np.ones((many, 56)),
        active_wide=active,
        meta_df=pd.DataFrame({"store_id": np.arange(many) // 2}),
    )
    sizes = []

    def inspect(pool, yhat, p, n_paths, seed, sku_indices):
        sizes.append(pool.n_skus)
        return np.zeros((len(sku_indices), n_paths))

    monkeypatch.setattr(CumulativeResidualPool, "sample_protection_demand", inspect)
    for days in [56, 1]:
        active[42, : 56 - days] = False
        _, metadata = inv._protection_samples(panel, np.ones((many, 7)), np.array([42]), 7, 1000)
        assert metadata["minimum_observed_days"] == days
    assert sizes == [1, 2]


def test_coverage_through_final_review(client):
    url = upload(client)
    train(client, url, 20)
    args = dict(n_paths=1, stress={}, strict_model=True, model_name=MODEL)
    r = client.post(url + "/inventory/monte-carlo/compare", json={**args, "strict_horizon": True})
    assert r.status_code == 422 and r.json()["error"]["code"] == "horizon_not_trained"
    meta = post(client, url, "monte-carlo/compare", **args)["effective_config"]["forecast_metadata"]
    assert meta["extrapolated_days"] == 1 and not meta["interval_calibration_applicable"]
    assert meta["extension_method"] == "periodic_7d_tail_repeat"
