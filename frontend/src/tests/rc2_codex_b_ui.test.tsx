import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { RiskAnalysis } from "../features/risk/RiskAnalysis";
import { InventoryPlanner } from "../features/inventory/InventoryPlanner";
import { BudgetOptimizer } from "../features/optimizer/BudgetOptimizer";
import { mount, dataset, version, sku } from "./workspace";

vi.mock("../components/charts/EChartBox", () => ({
  EChartBox: ({ title }: { title: string }) => <div>{title}</div>,
}));

const baseRoutes = () => ({
  "/datasets": { items: [dataset], total: 1 },
  "/datasets/retail/versions": [version],
  "/datasets/retail/models": [],
  "/datasets/retail/skus": {
    dataset_id: "retail",
    dataset_version: 2,
    total: 1,
    offset: 0,
    limit: 50,
    available_stores: ["S1"],
    available_categories: ["A"],
    ordering_rule: "volume_desc",
    items: [sku],
  },
  "/datasets/retail/series": {
    dates: ["2026-01-01", "2026-01-02"],
    actual: [5, 7],
    sku_meta: sku,
    catalog_sample: [sku],
    available_models: [],
    val_predictions: {},
    future_predictions: {},
  },
});

describe("RC2 Codex B UI: RiskAnalysis paired CRN comparison", () => {
  it("renders paired delta, MC SE, zero-demand N/A, switches policies, and invalidates exports on edit", async () => {
    mount(<RiskAnalysis />, "/risk?dataset=retail&version=2", {
      ...baseRoutes(),
      "/datasets/retail/inventory/monte-carlo/compare": {
        dataset_id: "retail",
        dataset_version: 2,
        model_name: "seasonal_naive_7",
        result_id: "res_cmp_1",
        store_id: "S1",
        item_id: "I1",
        seed: 42,
        n_paths: 200,
        horizon_days: 14,
        crn_scheme: "path_indexed_v1",
        delta_direction: "stress_minus_baseline",
        paired: true,
        effective_config: {},
        baseline_scenario: {},
        stress_scenario: {},
        policies: {
          ss_policy: {
            policy_id: "ss_policy",
            forecast_model_used: "seasonal_naive_7",
            relevant_cost: {
              n_pairs: 200,
              baseline_mean: 40.0,
              stress_mean: 52.5,
              mean_delta: 12.5,
              sd_delta: 14.1,
              mc_se_delta: 1.0,
              ci95_low_mc: 10.54,
              ci95_high_mc: 14.46,
            },
            fill_rate: {
              n_pairs: 0,
              baseline_mean: null,
              stress_mean: null,
              mean_delta: null,
              sd_delta: null,
              mc_se_delta: null,
              ci95_low_mc: null,
              ci95_high_mc: null,
            },
            cycle_service_level: {
              n_pairs: 200,
              baseline_mean: 0.9,
              stress_mean: 0.85,
              mean_delta: -0.05,
              sd_delta: 0.1,
              mc_se_delta: 0.007,
              ci95_low_mc: -0.06,
              ci95_high_mc: -0.04,
            },
            units_short: {
              n_pairs: 200,
              baseline_mean: 0.5,
              stress_mean: 1.5,
              mean_delta: 1.0,
              sd_delta: 2.0,
              mc_se_delta: 0.14,
              ci95_low_mc: 0.72,
              ci95_high_mc: 1.28,
            },
            stockout_probability: {
              n_pairs: 200,
              baseline_mean: 0.1,
              stress_mean: 0.15,
              mean_delta: 0.05,
              sd_delta: 0.1,
              mc_se_delta: 0.007,
              ci95_low_mc: 0.04,
              ci95_high_mc: 0.06,
            },
            baseline_p95_cost: 60.0,
            stress_p95_cost: 78.0,
            p95_cost_delta: 18.0,
            probability_stress_cost_higher: 0.72,
            probability_cost_tie: 0.12,
            zero_demand_paths_baseline: 200,
            zero_demand_paths_stress: 200,
          },
          lgbm_forecast_driven: {
            policy_id: "lgbm_forecast_driven",
            forecast_model_used: "lgbm_tweedie",
            relevant_cost: {
              n_pairs: 200,
              baseline_mean: 45.0,
              stress_mean: 45.0,
              mean_delta: 0.0,
              sd_delta: 0.0,
              mc_se_delta: 0.0,
              ci95_low_mc: 0.0,
              ci95_high_mc: 0.0,
            },
            fill_rate: {
              n_pairs: 200,
              baseline_mean: 0.95,
              stress_mean: 0.95,
              mean_delta: 0.0,
              sd_delta: 0.0,
              mc_se_delta: 0.0,
              ci95_low_mc: 0.0,
              ci95_high_mc: 0.0,
            },
            cycle_service_level: {
              n_pairs: 200,
              baseline_mean: 0.9,
              stress_mean: 0.9,
              mean_delta: 0.0,
              sd_delta: 0.0,
              mc_se_delta: 0.0,
              ci95_low_mc: 0.0,
              ci95_high_mc: 0.0,
            },
            units_short: {
              n_pairs: 200,
              baseline_mean: 0.2,
              stress_mean: 0.2,
              mean_delta: 0.0,
              sd_delta: 0.0,
              mc_se_delta: 0.0,
              ci95_low_mc: 0.0,
              ci95_high_mc: 0.0,
            },
            stockout_probability: {
              n_pairs: 200,
              baseline_mean: 0.05,
              stress_mean: 0.05,
              mean_delta: 0.0,
              sd_delta: 0.0,
              mc_se_delta: 0.0,
              ci95_low_mc: 0.0,
              ci95_high_mc: 0.0,
            },
            baseline_p95_cost: 55.0,
            stress_p95_cost: 55.0,
            p95_cost_delta: 0.0,
            probability_stress_cost_higher: 0.0,
            probability_cost_tie: 1.0,
            zero_demand_paths_baseline: 0,
            zero_demand_paths_stress: 0,
          },
        },
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "Demand +25%" }));
    fireEvent.click(
      screen.getByRole("button", { name: "Compare Baseline vs Stress (CRN)" }),
    );
    await waitFor(() => {
      expect(screen.getByText(/Paired Baseline vs Stress/i)).toBeVisible();
    });
    expect(screen.getByText("CRN path_indexed_v1")).toBeVisible();
    expect(screen.getAllByText("+$12.50").length).toBeGreaterThanOrEqual(2);
    expect(screen.getAllByText(/N\/A \(0 demand\)/i).length).toBeGreaterThan(0);

    // Switch active policy in paired cards
    fireEvent.change(screen.getByLabelText("Comparison policy"), {
      target: { value: "lgbm_forecast_driven" },
    });
    expect(screen.getAllByText("$0.00").length).toBeGreaterThan(0);

    // Mutate input -> marks outdated & disables ALL CSV/JSON exports
    fireEvent.click(screen.getByRole("button", { name: "Severe Cost Shock" }));
    expect(screen.getByText("Outdated")).toBeVisible();
    for (const btn of screen.getAllByRole("button", { name: /CSV/i })) {
      expect(btn).toBeDisabled();
    }
    expect(screen.getByRole("button", { name: "JSON" })).toBeDisabled();
  });
});

describe("RC2 Codex B UI: InventoryPlanner CalculationSteps & BudgetOptimizer allocation_status", () => {
  it("shows signed_target_adjustment and selected_target_source in Why this order?", async () => {
    mount(<InventoryPlanner />, "/inventory?dataset=retail&version=2", {
      ...baseRoutes(),
      "/datasets/retail/inventory/recommend": {
        dataset_scope: "custom_upload",
        store_id: "S1",
        item_id: "I1",
        category: "A",
        selection_rule: "leading_volume",
        model_used: "seasonal_naive_7",
        fallback_used: false,
        forecast_metadata: {},
        protection_days: 13,
        retail_price_used: 10,
        result_id: "rec_1",
        assumptions_disclosure: "Assumptions apply.",
        effective_config: {},
        plan: {
          recommended_order_qty: 24,
          expected_protection_demand: 30,
          safety_stock: 8,
          calculation_steps: {
            signed_target_adjustment: 3.25,
            selected_target_source: "fill_rate",
            order_up_to_cycle_sl: 38,
            order_up_to_fill_rate: 41.25,
            expected_protection_demand: 30,
            safety_stock: 8,
            target_order_up_to: 41.25,
            inventory_position: 17.25,
            preliminary_order_qty: 24,
            after_moq_qty: 24,
            after_case_pack_qty: 24,
            after_capacity_qty: 24,
            recommended_order_qty: 24,
            binding_constraints: ["service_target"],
            estimated_unit_cost: 7,
            estimated_procurement_spend: 168,
            observed_total_volume: 100,
          },
        },
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "Calculate Order" }));
    await waitFor(() => {
      expect(screen.getByText("Why this order?")).toBeVisible();
    });
    expect(screen.getByText(/\+3\.25/)).toBeVisible();
    expect(screen.getByText(/Fill-rate target/i)).toBeVisible();
    expect(screen.getByText(/cycle SL S=38/i)).toBeVisible();
  });

  it("prefers backend allocation_status over quantity heuristics", async () => {
    mount(<BudgetOptimizer />, "/optimizer?dataset=retail&version=2", {
      ...baseRoutes(),
      "/datasets/retail/inventory/optimize": {
        dataset_scope: "custom_upload",
        n_skus: 2,
        model_used: "seasonal_naive_7",
        fallback_used: false,
        forecast_metadata: {},
        protection_days: 13,
        solution_available: true,
        feasibility_status: "feasible_optimal_on_grid",
        is_zero_order_plan: false,
        actionable_export_allowed: true,
        diagnostics: {
          solver_status: "optimal",
          independent_verification_passed: true,
          verification_errors: [],
          violated_constraints: [],
          reason: null,
          zero_procurement_explanation: null,
        },
        optimization: {
          methods: {
            unconstrained: {
              expected_relevant_cost: 30.43,
              budget_utilized: 1531.51,
              expected_fill_rate: 0.99949,
              additional_funding_required: 1281.51,
              relaxed_constraints: ["budget"],
            },
            milp_highs: {
              expected_relevant_cost: 90,
              expected_fill_rate: 0.9,
              mip_gap: 0,
              solve_time_sec: 0.01,
            },
          },
        },
        recommendations: [
          {
            store_id: "S1",
            item_id: "BE_PARTIAL",
            category: "A",
            opening_inventory: 0,
            expected_demand_p: 10,
            unit_cost: 2,
            order_qty: 6,
            deferred_qty: 0,
            estimated_spend: 12,
            allocation_status: "partial",
            allocation_reason: "Backend flagged partial vs standalone",
          },
          {
            store_id: "S1",
            item_id: "BE_NO_ORDER",
            category: "A",
            opening_inventory: 20,
            expected_demand_p: 5,
            unit_cost: 2,
            order_qty: 0,
            deferred_qty: 0,
            estimated_spend: 0,
            allocation_status: "no_order_needed",
            allocation_reason: "Stock sufficient",
          },
        ],
        effective_config: {},
        assumptions_disclosure: "Assumptions apply.",
        result_id: "opt_be_status",
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "Run Optimization" }));
    await waitFor(() => {
      expect(screen.getByText("Partial")).toBeVisible();
    });
    expect(screen.getByText("No order")).toBeVisible();
    expect(screen.getByText(/0 funded · 1 partial · 0 deferred · 1 no order/i)).toBeVisible();
    expect(screen.getByText("$1,531.51")).toBeVisible();
    expect(screen.getByText("$1,281.51")).toBeVisible();
  });

  it("relabels fallback simulation policies with the actual fallback model instead of LightGBM", async () => {
    mount(<InventoryPlanner />, "/inventory?dataset=retail&version=2", {
      ...baseRoutes(),
      "/datasets/retail/inventory/simulate": {
        dataset_scope: "custom_upload",
        n_skus: 1,
        eval_days: 28,
        prediction_origin: "2026-01-01",
        eval_start_date: "2026-01-02",
        eval_end_date: "2026-01-29",
        missing_calendar_cells_in_eval: 0,
        model_requested: "lgbm_tweedie",
        model_used: "moving_average_28_causal",
        fallback_used: true,
        fallback_reason: "No 28d validation predictions.",
        prediction_boundary_padded: false,
        prediction_boundary_max_padded_days: 0,
        prediction_boundary_note: null,
        supported_evaluation_windows: [],
        policies: {
          seasonal_naive_7: { total_relevant_cost: 100, holding_cost: 20, ordering_cost: 30, stockout_cost: 50, fill_rate: 0.9, cycle_service_level: 0.8, order_count: 2, avg_on_hand_inventory: 5, fulfilled_immediate: 10 },
          lgbm_forecast_driven: { total_relevant_cost: 90, holding_cost: 20, ordering_cost: 30, stockout_cost: 40, fill_rate: 0.92, cycle_service_level: 0.85, order_count: 2, avg_on_hand_inventory: 6, fulfilled_immediate: 10 },
          lgbm_uncertainty_aware: { total_relevant_cost: 88, holding_cost: 22, ordering_cost: 28, stockout_cost: 38, fill_rate: 0.93, cycle_service_level: 0.86, order_count: 2, avg_on_hand_inventory: 6, fulfilled_immediate: 10 },
          ss_policy: { total_relevant_cost: 70, holding_cost: 25, ordering_cost: 20, stockout_cost: 25, fill_rate: 0.96, cycle_service_level: 0.92, order_count: 1, avg_on_hand_inventory: 8, fulfilled_immediate: 10 },
        },
        effective_config: {},
        causality_note: "Causal.",
        assumptions_disclosure: "Assumptions apply.",
        result_id: "sim_fb_1",
      },
    });

    fireEvent.click(screen.getByRole("tab", { name: "Policy Simulation" }));
    fireEvent.click(screen.getByRole("button", { name: "Run Simulation" }));
    await waitFor(() => {
      expect(screen.getByText(/Moving Average \(28d, causal\) Forecast-Driven/i)).toBeVisible();
    });
    expect(screen.getByText(/Moving Average \(28d, causal\) Uncertainty-Aware/i)).toBeVisible();
    expect(screen.queryByText(/LightGBM Forecast-Driven/i)).toBeNull();
  });
});
