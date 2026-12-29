import { fireEvent, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { formatBytes, formatUploadLimits, plural } from "../lib/format";
import { Trend } from "../features/overview/Trend";
import { BudgetOptimizer } from "../features/optimizer/BudgetOptimizer";
import { mount } from "./workspace";

vi.mock("../components/charts/EChartBox", () => ({
  EChartBox: ({ title }: { title: string }) => <div>{title}</div>,
}));

describe("format helpers (Checkpoint 5A polish)", () => {
  it("formats raw bytes into readable B/KB/MB/GB strings", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(1024)).toBe("1 KB");
    expect(formatBytes(50 * 1024 * 1024)).toBe("50 MB");
    expect(formatBytes(2 * 1024 * 1024 * 1024)).toBe("2.00 GB");
    const mapped = formatUploadLimits({
      max_upload_bytes: 52428800,
      max_csv_rows: 500000,
    });
    expect(mapped["Max upload size"]).toBe("50 MB");
    expect(mapped["Max rows"]).toBe("500,000");
  });

  it("formats singular and plural nouns accurately", () => {
    expect(plural(1, "record")).toBe("1 record");
    expect(plural(0, "record")).toBe("0 records");
    expect(plural(2, "pair")).toBe("2 pairs");
    expect(plural(1, "pair")).toBe("1 pair");
    expect(plural(1, "missing calendar date")).toBe("1 missing calendar date");
    expect(plural(3, "missing calendar date")).toBe("3 missing calendar dates");
  });
});

describe("Trend MA period guards", () => {
  it("disables MA7 and MA28 with explanation tooltip when insufficient periods", () => {
    mount(
      <Trend
        points={[
          { date: "2025-01-01", total_quantity: 5 },
          { date: "2025-01-02", total_quantity: 6 },
          { date: "2025-01-03", total_quantity: 7 },
        ]}
      />,
      "/",
    );
    const ma7 = screen.getByLabelText("MA7");
    const ma28 = screen.getByLabelText("MA28");
    expect(ma7).toBeDisabled();
    expect(ma28).toBeDisabled();
    expect(ma7.closest("label")).toHaveAttribute(
      "title",
      expect.stringContaining("Requires at least 7 consecutive observed days"),
    );
  });
});

describe("BudgetOptimizer infeasibility guard", () => {
  it("blocks actionable orders and exports when solution_available is false", async () => {
    mount(<BudgetOptimizer />, "/?dataset=retail&version=1", {
      "/datasets/retail/inventory/optimize": {
        dataset_scope: "custom_upload",
        n_skus: 12,
        model_used: "seasonal_naive_7",
        fallback_used: false,
        forecast_metadata: {},
        protection_days: 13,
        solution_available: false,
        feasibility_status: "infeasible",
        is_zero_order_plan: false,
        actionable_export_allowed: false,
        diagnostics: {
          solver_status: "infeasible",
          independent_verification_passed: false,
          verification_errors: [],
          violated_constraints: ["budget", "min_fill_rate"],
          reason: "Requested 95% fill rate exceeds budget.",
          zero_procurement_explanation: null,
          infeasibility_class: "proven_infeasible_on_grid",
          max_attainable_fill_rate_within_limits: 0.61,
          min_required_budget_for_requested_fill: 420.5,
          capacity_excess_units: null,
          moq_case_pack_notes: [],
        },
        optimization: { methods: {} },
        recommendations: [],
        effective_config: {},
        assumptions_disclosure: "Assumptions apply.",
        result_id: "res_inf_1",
      },
    });
    fireEvent.click(screen.getByRole("button", { name: "Run Optimization" }));
    expect(await screen.findByText(/No actionable order plan/i)).toBeVisible();
    expect(screen.getByRole("button", { name: /Download Diagnostic CSV/i })).toBeVisible();
    expect(screen.queryByRole("button", { name: /Export Order CSV/i })).toBeNull();
    expect(screen.queryByText("Recommended order allocations")).toBeNull();
  });
});
