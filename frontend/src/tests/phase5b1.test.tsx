import { act, fireEvent, renderHook, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeAll, describe, expect, it, vi } from "vitest";
import { AppProvider } from "../app/AppContext";
import { useCalculationSnapshot } from "../hooks/useCalculationSnapshot";
import { ForecastComparisonChart } from "../components/charts/ForecastComparisonChart";
import { InventoryPlanner } from "../features/inventory/InventoryPlanner";
import { RiskAnalysis } from "../features/risk/RiskAnalysis";
import { BudgetOptimizer } from "../features/optimizer/BudgetOptimizer";
import { formatEvalWindow } from "../features/benchmarks/Benchmarks";
import { dataset, version, sku } from "./workspace";

// Mock only ECharts modules so the real EChartBox DOM lifecycle & disposal runs!
vi.mock("echarts/core", () => ({
  use: vi.fn(),
  init: (el: HTMLElement) => {
    const canvas = document.createElement("canvas");
    el.innerHTML = "";
    el.appendChild(canvas);
    return {
      setOption: vi.fn(),
      resize: vi.fn(),
      getDataURL: () => "data:image/png;base64,AA==",
      dispose: () => {
        el.innerHTML = "";
      },
    };
  },
}));
vi.mock("echarts/charts", () => ({
  LineChart: {},
  BarChart: {},
  ScatterChart: {},
}));
vi.mock("echarts/components", () => ({
  GridComponent: {},
  TooltipComponent: {},
  LegendComponent: {},
  DataZoomComponent: {},
  MarkLineComponent: {},
  MarkAreaComponent: {},
  TitleComponent: {},
}));
vi.mock("echarts/renderers", () => ({ CanvasRenderer: {} }));

beforeAll(() => {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: (query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }),
  });
  if (typeof globalThis.ResizeObserver === "undefined") {
    globalThis.ResizeObserver = class {
      observe() {}
      unobserve() {}
      disconnect() {}
    } as unknown as typeof ResizeObserver;
  }
});

function renderWithApp(
  ui: React.ReactElement,
  path: string,
  handler: (url: URL, init?: RequestInit) => Response | undefined,
) {
  const baseSeries = {
    dates: ["2026-01-01", "2026-01-02"],
    actual: [5, 0],
    sku_meta: sku,
    catalog_sample: [sku],
    available_models: [],
    val_predictions: {},
    future_predictions: {},
  };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init?: RequestInit) => {
      const url = new URL(input, "http://localhost");
      const custom = handler(url, init);
      if (custom) return custom;
      const route = url.pathname.replace("/api/v1", "");
      if (route === "/datasets")
        return Response.json({ items: [dataset], total: 1 });
      if (route === "/datasets/retail/versions")
        return Response.json([version, { ...version, id: "v1", version: 1 }]);
      if (route === "/datasets/retail/series") return Response.json(baseSeries);
      if (route === "/datasets/retail/models") return Response.json([]);
      if (route === "/jobs") return Response.json({ items: [], total: 0 });
      throw new Error("Unexpected fetch: " + route);
    }),
  );
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60000 } },
  });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <AppProvider>{ui}</AppProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("useCalculationSnapshot integrity hook", () => {
  it("tracks staleness, ignores stale out-of-order responses, and resets on scope change", async () => {
    let resolveFirst!: (v: string) => void;
    let resolveSecond!: (v: string) => void;
    let callIdx = 0;

    const { result, rerender } = renderHook(
      ({ scopeKey, p }: { scopeKey: string; p: { cap: number | null } }) =>
        useCalculationSnapshot({
          scopeKey,
          currentParams: p,
          runFn: () =>
            new Promise<string>((res) => {
              callIdx += 1;
              if (callIdx === 1) resolveFirst = res;
              else resolveSecond = res;
            }),
        }),
      { initialProps: { scopeKey: "ds@1", p: { cap: null as number | null } } },
    );

    // Start first request, change input, start second, resolve second then first.
    act(() => {
      void result.current.execute();
    });
    rerender({ scopeKey: "ds@1", p: { cap: 30 } });
    act(() => {
      void result.current.execute();
    });
    await act(async () => {
      resolveSecond("new-20");
    });
    expect(result.current.data).toBe("new-20");
    expect(result.current.isStale).toBe(false);

    // Late resolution of request #1 must NOT overwrite #2
    await act(async () => {
      resolveFirst("old-138");
    });
    expect(result.current.data).toBe("new-20");
    expect(result.current.snapshot).toEqual({ cap: 30 });

    // Input change immediately flags stale
    rerender({ scopeKey: "ds@1", p: { cap: 50 } });
    expect(result.current.isStale).toBe(true);

    // Dataset/version scope change immediately clears result
    rerender({ scopeKey: "ds@2", p: { cap: 50 } });
    expect(result.current.data).toBeUndefined();
    expect(result.current.isStale).toBe(false);
  });
});

describe("Checkpoint 5B.1 Defect A: InventoryPlanner staleness & recalculation", () => {
  it("invalidates 138-unit recommendation when storage cap changes to 30, then recalculates to 20", async () => {
    renderWithApp(<InventoryPlanner />, "/?dataset=retail&version=2", (url, init) => {
      if (url.pathname.endsWith("/inventory/recommend")) {
        const body = JSON.parse(String(init?.body ?? "{}"));
        const cap = body.params?.max_storage_capacity;
        const onHand = body.current_inventory ?? 10;
        const qty = cap === 30 ? Math.max(0, cap - onHand) : 138;
        return Response.json({
          dataset_scope: "custom_upload",
          store_id: "West",
          item_id: "Tea",
          category: "Drinks",
          model_used: "seasonal_naive_7",
          fallback_used: false,
          forecast_metadata: {},
          protection_days: 13,
          retail_price_used: 10,
          plan: {
            recommended_order_qty: qty,
            expected_protection_demand: 104.5,
            safety_stock: 43.5,
            shortage_prob_after_order: cap === 30 ? 0.8 : 0.05,
            capacity_clamped: cap === 30,
          },
          effective_config: body,
          assumptions_disclosure: "Assumptions apply.",
          result_id: cap === 30 ? "rec_cap30" : "rec_138",
        });
      }
      return undefined;
    });

    fireEvent.click(screen.getByRole("button", { name: "Calculate Order" }));
    expect(await screen.findByText("138 units")).toBeVisible();
    const csvBtn = screen.getByRole("button", { name: "CSV" });
    const jsonBtn = screen.getByRole("button", { name: "JSON" });
    expect(csvBtn).not.toBeDisabled();
    expect(jsonBtn).not.toBeDisabled();

    // Change storage cap to 30 while on-hand is 10
    fireEvent.change(screen.getByLabelText(/Max storage cap/i), {
      target: { value: "30" },
    });
    expect(
      screen.getByText("Inputs changed. Recalculate to update these results."),
    ).toBeVisible();
    expect(csvBtn).toBeDisabled();
    expect(jsonBtn).toBeDisabled();

    // Recalculate -> 20 units, fresh again
    fireEvent.click(screen.getByRole("button", { name: "Calculate Order" }));
    expect(await screen.findByText("20 units")).toBeVisible();
    expect(
      screen.queryByText("Inputs changed. Recalculate to update these results."),
    ).toBeNull();
    expect(csvBtn).not.toBeDisabled();
    expect(jsonBtn).not.toBeDisabled();
  });
});

describe("Checkpoint 5B.1 Defect B: RiskAnalysis preset staleness", () => {
  it("marks Demand +25% MC results outdated and disables all exports when switching to Severe Cost Shock", async () => {
    renderWithApp(<RiskAnalysis />, "/?dataset=retail&version=2", (url) => {
      if (url.pathname.endsWith("/inventory/monte-carlo")) {
        return Response.json({
          dataset_scope: "custom_upload",
          store_id: "West",
          item_id: "Tea",
          model_used: "seasonal_naive_7",
          fallback_used: false,
          forecast_metadata: {},
          monte_carlo: {
            policy_summaries: {
              lgbm_rss_eoq: {
                mean_relevant_cost: 120.5,
                p50_cost: 118.0,
                p95_cost: 195.2,
                mc_standard_error: 3.1,
                expected_units_short: 4.2,
                mean_fill_rate: 0.94,
              },
            },
          },
          effective_config: {},
          assumptions_disclosure: "Assumptions apply.",
          result_id: "mc_1",
        });
      }
      return undefined;
    });

    fireEvent.click(screen.getByRole("button", { name: "Demand +25%" }));
    fireEvent.click(screen.getByRole("button", { name: "Run Monte Carlo" }));
    expect(await screen.findByText(/Risk distribution/)).toBeVisible();
    const csvBtn = screen.getByRole("button", { name: "CSV" });
    const jsonBtn = screen.getByRole("button", { name: "JSON" });
    const tableCsvBtn = screen.getByRole("button", { name: "Export CSV" });
    expect(csvBtn).not.toBeDisabled();
    expect(jsonBtn).not.toBeDisabled();
    expect(tableCsvBtn).not.toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "Severe Cost Shock" }));
    expect(
      screen.getByText("Inputs changed. Recalculate to update these results."),
    ).toBeVisible();
    expect(csvBtn).toBeDisabled();
    expect(jsonBtn).toBeDisabled();
    expect(tableCsvBtn).toBeDisabled();
  });
});

describe("Checkpoint 5B.1 Defect C: BudgetOptimizer disables ALL exports on stale state", () => {
  it("disables Order CSV, JSON, and DataTable Export CSV after switching Moderate -> Restrictive", async () => {
    renderWithApp(<BudgetOptimizer />, "/?dataset=retail&version=2", (url) => {
      if (url.pathname.endsWith("/inventory/optimize")) {
        return Response.json({
          dataset_scope: "custom_upload",
          n_skus: 2,
          model_used: "seasonal_naive_7",
          fallback_used: false,
          forecast_metadata: {},
          protection_days: 13,
          solution_available: true,
          feasibility_status: "optimal",
          is_zero_order_plan: false,
          actionable_export_allowed: true,
          diagnostics: {
            solver_status: "optimal",
            independent_verification_passed: true,
            verification_errors: [],
            violated_constraints: [],
            reason: null,
            zero_procurement_explanation: null,
            infeasibility_class: null,
            max_attainable_fill_rate_within_limits: null,
            min_required_budget_for_requested_fill: null,
            capacity_excess_units: null,
            moq_case_pack_notes: [],
          },
          optimization: { methods: { milp_optimal: { expected_relevant_cost: 167.2, expected_fill_rate: 0.91 } } },
          recommendations: [
            {
              store_id: "West",
              item_id: "Tea",
              category: "Drinks",
              opening_inventory: 10,
              expected_demand_p: 20,
              order_qty: 12,
              estimated_spend: 84,
            },
          ],
          effective_config: {},
          assumptions_disclosure: "Assumptions apply.",
          result_id: "opt_mod",
        });
      }
      return undefined;
    });

    fireEvent.click(screen.getByRole("button", { name: "Moderate ($250)" }));
    fireEvent.click(screen.getByRole("button", { name: "Run Optimization" }));
    expect(await screen.findByText(/Feasible plan verified/)).toBeVisible();

    const orderCsv = screen.getByRole("button", { name: /Export Order CSV/i });
    const jsonBtn = screen.getByRole("button", { name: "JSON" });
    const tableCsv = screen.getByRole("button", { name: "Export CSV" });
    expect(orderCsv).not.toBeDisabled();
    expect(jsonBtn).not.toBeDisabled();
    expect(tableCsv).not.toBeDisabled();

    fireEvent.click(screen.getByRole("button", { name: "Restrictive ($25)" }));
    expect(
      screen.getByText("Inputs changed. Recalculate to update these results."),
    ).toBeVisible();
    expect(orderCsv).toBeDisabled();
    expect(jsonBtn).toBeDisabled();
    expect(tableCsv).toBeDisabled();
  });
});

describe("Checkpoint 5B.1 Part 2 & 3: ForecastComparisonChart table toggles & intervals", () => {
  it("survives 12 rapid View as table / View chart toggles, preserves — vs 0, and exposes direct P10/P90", async () => {
    const fcSeries = {
      dataset_id: "retail",
      dataset_version: 2,
      missing_dates_represented_as_null: true as const,
      dates: ["2026-01-01", "2026-01-02", "2026-01-03"],
      actual: [0, null, 6],
      sku_meta: {
        ...sku,
        region: "WEST",
        obs_count: 2,
        total_quantity: 6,
      },
      catalog_sample: [sku],
      available_models: ["lgbm_tweedie"],
      val_predictions: {
        lgbm_tweedie: {
          origin_date: "2025-12-31",
          eval_start_date: "2026-01-01",
          eval_end_date: "2026-01-03",
          values: [1, 2, 5],
        },
      },
      future_predictions: {
        lgbm_tweedie: {
          dates: ["2026-01-04", "2026-01-05", "2026-01-06"],
          values: [4, 5, 5],
          trained_horizon_days: 2,
          extrapolated_days: 1,
        },
      },
    };
    const intervals = {
      lgbm_tweedie: {
        "2026-01-04": { p10: 2, p90: 6, extrapolated: false },
        "2026-01-05": { p10: 3, p90: 7, extrapolated: false },
        "2026-01-06": { p10: null, p90: null, extrapolated: true },
      },
    };

    renderWithApp(
      <ForecastComparisonChart
        data={fcSeries}
        intervals={intervals}
        horizon={28}
        intervalStatusByModel={{
          lgbm_tweedie: {
            state: "ready",
            message: "P10–P90 bands available for direct days 1–2 (1 extrapolated tail day excluded).",
          },
        }}
      />,
      "/?dataset=retail&version=2",
      () => undefined,
    );

    // Accessible labels verified
    expect(screen.getByLabelText("Primary model")).toBeVisible();
    expect(screen.getByLabelText("Compare with")).toBeVisible();
    expect(screen.getByLabelText("History window")).toBeVisible();
    expect(screen.getByLabelText("Forecast horizon")).toBeVisible();
    const bandToggle = screen.getByLabelText("Show P10–P90 prediction interval");
    expect(bandToggle).not.toBeDisabled();

    // 12 rapid toggles verifying table DOM is NEVER wiped by ECharts dispose()
    for (let i = 0; i < 6; i++) {
      fireEvent.click(screen.getByRole("button", { name: "View as table" }));
      const tbl = await screen.findByRole("table");
      const rows = tbl.querySelectorAll("tbody tr");
      expect(rows.length).toBe(6); // 3 historical + 3 future
      const headers = [...tbl.querySelectorAll("thead th")].map((th) => th.textContent);
      expect(headers).toEqual([
        "Date",
        "Actual",
        "LightGBM",
        "LightGBM P10",
        "LightGBM P90",
      ]);
      // Row 0 has actual=0 (must NOT render as "—")
      expect(rows[0].children[1].textContent).toBe("0");
      // Row 1 has actual=null (must render as "—")
      expect(rows[1].children[1].textContent).toBe("—");
      // Direct day 2026-01-04 has P10=2, P90=6
      expect(rows[3].children[3].textContent).toBe("2");
      expect(rows[3].children[4].textContent).toBe("6");
      // Extrapolated tail day 2026-01-06 must stay "—" (never banded)
      expect(rows[5].children[3].textContent).toBe("—");
      expect(rows[5].children[4].textContent).toBe("—");

      fireEvent.click(screen.getByRole("button", { name: "View chart" }));
      await waitFor(() => {
        expect(screen.getByRole("img", { name: "West · Tea" })).toBeVisible();
      });
    }
  });
});

describe("Checkpoint 5B.1 Part 4: Benchmarks evaluation window formatting", () => {
  it("formats raw d-index ranges as d_1802 – d_1913 (112 days)", () => {
    expect(formatEvalWindow("1802,1913", 112)).toBe("d_1802 – d_1913 (112 days)");
    expect(formatEvalWindow("1802-1913", 112)).toBe("d_1802 – d_1913 (112 days)");
  });
});
