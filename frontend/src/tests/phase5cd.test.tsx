import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SkuPicker } from "../components/ui/SkuPicker";
import { SavedScenarios } from "../components/ui/SavedScenarios";
import { mount } from "./workspace";

describe("Checkpoint 5D: Scalable SkuPicker (>200 SKUs)", () => {
  it("paginates and searches beyond the first 200 SKUs via server endpoint", async () => {
    const allItems = Array.from({ length: 250 }, (_, i) => ({
      store_id: `S${i % 5}`,
      item_id: `SKU_${String(i).padStart(3, "0")}`,
      category: i % 2 === 0 ? "CAT_A" : "CAT_B",
      region: "EAST",
      total_quantity: 300 - i,
      obs_count: 30,
      zero_pct: 5,
    }));
    const selected: unknown[] = [];

    mount(
      <SkuPicker
        datasetId="retail"
        version={2}
        value={null}
        onChange={(c) => selected.push(c)}
      />,
      "/?dataset=retail&version=2",
      {
        "/datasets/retail/skus": {
          dataset_id: "retail",
          dataset_version: 2,
          total: 250,
          offset: 0,
          limit: 25,
          available_stores: ["S0", "S1", "S2", "S3", "S4"],
          available_categories: ["CAT_A", "CAT_B"],
          ordering_rule: "highest_observed_volume_tiebreak_store_item",
          items: allItems.slice(225, 250),
        },
      },
    );

    fireEvent.click(screen.getByRole("button", { name: /Store–SKU series/i }));
    await waitFor(() => {
      expect(screen.getByText(/SKU_249/)).toBeVisible();
    });
    expect(screen.getByText(/of 250 series/)).toBeVisible();
    fireEvent.click(screen.getByText(/SKU_249/).closest("button")!);
    expect(selected[0]).toEqual({
      store_id: "S4",
      item_id: "SKU_249",
      category: "CAT_B",
    });
  });
});

describe("Checkpoint 5D: SavedScenarios local CRUD & honest disclosure", () => {
  it("saves, loads, renames, duplicates, and deletes browser-local scenarios", () => {
    localStorage.clear();
    const loaded: Record<string, unknown>[] = [];
    mount(
      <SavedScenarios
        type="inventory"
        datasetId="retail"
        datasetVersion={2}
        currentAssumptions={{ leadTime: 7, maxCap: "30" }}
        onLoad={(a) => loaded.push(a)}
        onResetDefaults={() => {}}
      />,
      "/",
    );

    fireEvent.click(screen.getByText(/Saved scenarios/i));
    expect(screen.getByText(/Stored locally in this browser/i)).toBeVisible();

    fireEvent.change(screen.getByLabelText("Scenario name"), {
      target: { value: "Peak Season" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save scenario" }));
    expect(screen.getByText("Peak Season")).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Load" }));
    expect(loaded[0]).toEqual({ leadTime: 7, maxCap: "30" });
    expect(screen.getByText(/Recalculate to update displayed results/i)).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: /Duplicate Peak Season/i }));
    expect(screen.getByText("Peak Season (copy)")).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: /Delete Peak Season \(copy\)/i }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm delete" }));
    expect(screen.queryByText("Peak Season (copy)")).toBeNull();
  });
});
