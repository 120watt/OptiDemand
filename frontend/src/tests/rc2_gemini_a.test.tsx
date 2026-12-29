import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { useUrlSkuContext } from "../hooks/useUrlSkuContext";
import { SavedScenarios } from "../components/ui/SavedScenarios";
import { BudgetOptimizer } from "../features/optimizer/BudgetOptimizer";
import { mount, dataset, version, sku } from "./workspace";

vi.mock("../components/charts/EChartBox", () => ({
  EChartBox: ({ title }: { title: string }) => <div>{title}</div>,
}));

function UrlProbe({ datasetId, ver }: { datasetId: string; ver: string }) {
  const ctx = useUrlSkuContext(datasetId, ver);
  const loc = useLocation();
  return (
    <div>
      <span data-testid="sku">
        {ctx.skuChoice ? `${ctx.skuChoice.store_id}|${ctx.skuChoice.item_id}` : "auto"}
      </span>
      <span data-testid="model">{ctx.urlModel || "none"}</span>
      <span data-testid="partial">{String(ctx.partialUrlSku)}</span>
      <span data-testid="search">{loc.search}</span>
      <a href={ctx.buildWorkspaceHref("/risk", { store_id: "S1", item_id: "I1", model: "lgbm_tweedie" })}>
        to-risk
      </a>
    </div>
  );
}

import { alignForecastIntervals } from "../components/charts/alignIntervals";
import type { ForecastsResponse } from "../types/phase5b";
import type { SkuSeries } from "../types/series";

describe("RC2 Gemini A: model_artifact_id pinning rejects mixed-retrain intervals", () => {
  it("withholds intervals when /forecasts artifact differs from /series artifact", () => {
    const s: SkuSeries = {
      dataset_id: "ds_a",
      dataset_version: 1,
      missing_dates_represented_as_null: true,
      sku_meta: { store_id: "S1", item_id: "I1", category: "A", region: "E", obs_count: 3, total_quantity: 9 },
      dates: ["2026-01-01", "2026-01-02", "2026-01-03"],
      actual: [3, 3, 3],
      available_models: ["lgbm_tweedie"],
      val_predictions: {},
      future_predictions: {
        lgbm_tweedie: {
          origin_date: "2026-01-03",
          model_artifact_id: "mdl_new_run",
          dates: ["2026-01-04", "2026-01-05"],
          values: [4, 4],
          trained_horizon_days: 2,
          extrapolated_days: 0,
        },
      },
      catalog_sample: [{ store_id: "S1", item_id: "I1", category: "A" }],
    };
    const fc: ForecastsResponse = {
      dataset_scope: "custom_upload",
      dataset_id: "ds_a",
      dataset_version: 1,
      model_artifact_id: "mdl_old_run",
      forecast_origin_date: "2026-01-03",
      dates: ["2026-01-04", "2026-01-05"],
      model_requested: "lgbm_tweedie",
      model_used: "lgbm_tweedie",
      fallback_used: false,
      fallback_reason: null,
      trained_horizon_days: 2,
      directly_predicted_days: 2,
      extrapolated_days: 0,
      extension_method: "none",
      interval_calibration_applicable: true,
      horizon_days: 2,
      intervals_source: "pooled_validation_residual_quantiles",
      series: [{ store_id: "S1", item_id: "I1", category: "A", point_forecast: [4, 4], p10: [2, 2], p90: [6, 6] }],
    };
    const out = alignForecastIntervals(fc, {
      datasetId: "ds_a",
      datasetVersion: 1,
      modelName: "lgbm_tweedie",
      storeId: "S1",
      itemId: "I1",
      series: s,
      chartHorizon: 2,
    });
    expect(out.aligned).toBeNull();
    expect(out.status.state).toBe("error");
    expect(out.status.message).toMatch(/Artifact mismatch/i);
  });
});

describe("RC2 Gemini A: URL deep-link, hydration, dataset switch & model context", () => {
  it("preserves deep-linked SKU & model across mount, async hydration, and version switch, clears on dataset switch", () => {
    const { rerender } = render(
      <MemoryRouter initialEntries={["/inventory?dataset=ds_a&version=1&store=STORE_NORTH&item=ACME_SKU_001&model=lgbm_tweedie"]}>
        <UrlProbe datasetId="" ver="" />
      </MemoryRouter>,
    );
    expect(screen.getByTestId("sku")).toHaveTextContent("STORE_NORTH|ACME_SKU_001");
    expect(screen.getByTestId("model")).toHaveTextContent("lgbm_tweedie");

    // Async dataset hydration ("" -> "ds_a") must NOT wipe deep-link
    rerender(
      <MemoryRouter initialEntries={["/inventory?dataset=ds_a&version=1&store=STORE_NORTH&item=ACME_SKU_001&model=lgbm_tweedie"]}>
        <UrlProbe datasetId="ds_a" ver="1" />
      </MemoryRouter>,
    );
    expect(screen.getByTestId("sku")).toHaveTextContent("STORE_NORTH|ACME_SKU_001");

    // Version switch (v1 -> v2) keeps explicit SKU for honest validation
    rerender(
      <MemoryRouter initialEntries={["/inventory?dataset=ds_a&version=1&store=STORE_NORTH&item=ACME_SKU_001&model=lgbm_tweedie"]}>
        <UrlProbe datasetId="ds_a" ver="2" />
      </MemoryRouter>,
    );
    expect(screen.getByTestId("sku")).toHaveTextContent("STORE_NORTH|ACME_SKU_001");

    // Cross-workspace href carries dataset, version, store, item, model
    expect(screen.getByText("to-risk")).toHaveAttribute(
      "href",
      "/risk?dataset=ds_a&version=2&store=S1&item=I1&model=lgbm_tweedie",
    );

    // Genuine dataset switch (ds_a -> ds_b) clears stale SKU & model
    rerender(
      <MemoryRouter initialEntries={["/inventory?dataset=ds_a&version=1&store=STORE_NORTH&item=ACME_SKU_001&model=lgbm_tweedie"]}>
        <UrlProbe datasetId="ds_b" ver="1" />
      </MemoryRouter>,
    );
    expect(screen.getByTestId("sku")).toHaveTextContent("auto");
    expect(screen.getByTestId("model")).toHaveTextContent("none");
  });

  it("flags incomplete URL SKU when only store is provided", () => {
    render(
      <MemoryRouter initialEntries={["/forecasting?dataset=ds_a&store=STORE_NORTH"]}>
        <UrlProbe datasetId="ds_a" ver="" />
      </MemoryRouter>,
    );
    expect(screen.getByTestId("partial")).toHaveTextContent("true");
    expect(screen.getByTestId("sku")).toHaveTextContent("auto");
  });
});

describe("RC2 Gemini A: SavedScenarios schema v2, corruption, quota errors & mismatch badges", () => {
  it("upgrades v1 scenarios, drops corrupt entries with notice, and flags version/model/SKU/field mismatches", () => {
    localStorage.clear();
    localStorage.setItem(
      "optidemand.scenarios.inventory.v1",
      JSON.stringify([
        {
          id: "legacy_1",
          name: "Old V1",
          type: "inventory",
          datasetId: "retail",
          datasetVersion: 1,
          assumptions: { modelName: "deleted_model", leadTime: 5 },
          createdAt: "2026-01-01T00:00:00Z",
          updatedAt: "2026-01-01T00:00:00Z",
        },
        { bad: true },
      ]),
    );

    mount(
      <SavedScenarios
        type="inventory"
        datasetId="retail"
        datasetVersion={2}
        activeStoreId="S1"
        activeItemId="I1"
        availableModels={["lgbm_tweedie"]}
        currentAssumptions={{ modelName: "", leadTime: 7, maxCap: "" }}
        onLoad={() => {}}
        onResetDefaults={() => {}}
      />,
      "/",
    );

    fireEvent.click(screen.getByText(/Saved scenarios/i));
    expect(screen.getByText(/Ignored 1 malformed saved scenario record/i)).toBeVisible();
    expect(screen.getByText("Saved on v1 (active v2)")).toBeVisible();
    expect(screen.getByText('Model "deleted_model" unavailable')).toBeVisible();
    expect(screen.getByText(/1 newer field will keep current values/i)).toBeVisible();
  });

  it("surfaces localStorage quota errors visibly instead of failing silently", () => {
    localStorage.clear();
    const spy = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("QuotaExceededError");
    });
    try {
      mount(
        <SavedScenarios
          type="risk"
          datasetId="retail"
          datasetVersion={1}
          currentAssumptions={{ seed: 42 }}
          onLoad={() => {}}
          onResetDefaults={() => {}}
        />,
        "/",
      );
      fireEvent.click(screen.getByText(/Saved scenarios/i));
      fireEvent.change(screen.getByLabelText("Scenario name"), {
        target: { value: "Too Big" },
      });
      fireEvent.click(screen.getByRole("button", { name: "Save scenario" }));
      expect(screen.getByRole("alert")).toHaveTextContent(/Failed to save scenario/i);
      expect(screen.queryByText("Too Big")).toBeNull();
    } finally {
      spy.mockRestore();
    }
  });
});

describe("RC2 Gemini B: BudgetOptimizer distinguishes funded, partial, deferred & no-order SKUs", () => {
  it("reports exact counts instead of labeling partially funded SKUs as deferred", async () => {
    mount(<BudgetOptimizer />, "/?dataset=retail&version=2", {
      "/datasets": { items: [dataset], total: 1 },
      "/datasets/retail/versions": [version],
      "/datasets/retail/models": [],
      "/datasets/retail/series": { dates: [], actual: [], sku_meta: sku, catalog_sample: [sku], available_models: [], val_predictions: {}, future_predictions: {} },
      "/datasets/retail/inventory/optimize": {
        dataset_scope: "custom_upload",
        n_skus: 4,
        model_used: "seasonal_naive_7",
        fallback_used: false,
        forecast_metadata: {},
        protection_days: 13,
        solution_available: true,
        feasibility_status: "optimal_on_grid",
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
            milp_highs: { expected_relevant_cost: 120, expected_fill_rate: 0.85, mip_gap: 0, solve_time_sec: 0.02 },
          },
        },
        recommendations: [
          { store_id: "S1", item_id: "FULL", category: "A", opening_inventory: 0, expected_demand_p: 10, unit_cost: 2, order_qty: 10, deferred_qty: 0, estimated_spend: 20, allocation_reason: "Optimal fill" },
          { store_id: "S1", item_id: "PART", category: "A", opening_inventory: 0, expected_demand_p: 20, unit_cost: 2, order_qty: 10, deferred_qty: 10, estimated_spend: 20, allocation_reason: "Budget capped" },
          { store_id: "S1", item_id: "DEF", category: "A", opening_inventory: 0, expected_demand_p: 15, unit_cost: 2, order_qty: 0, deferred_qty: 15, estimated_spend: 0, allocation_reason: "Budget exhausted" },
          { store_id: "S1", item_id: "ZERO", category: "A", opening_inventory: 50, expected_demand_p: 5, unit_cost: 2, order_qty: 0, deferred_qty: 0, estimated_spend: 0, allocation_reason: "Stock adequate" },
        ],
        effective_config: {},
        assumptions_disclosure: "Simulated.",
        result_id: "opt_split",
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "Run Optimization" }));
    expect(
      await screen.findByText("1 funded · 1 partial · 1 deferred · 1 no order"),
    ).toBeVisible();
    expect(screen.getByText("Funded")).toBeVisible();
    expect(screen.getByText("Partial")).toBeVisible();
    expect(screen.getByText("Deferred")).toBeVisible();
    expect(screen.getByText("No order")).toBeVisible();
  });
});
