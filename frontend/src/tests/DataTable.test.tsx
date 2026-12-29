import { render, screen, within, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { it, expect, vi } from "vitest";
import { DataTable } from "../components/tables/DataTable";
function setup() {
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
  render(
    <DataTable
      id="stock"
      data={[
        { sku: "Bravo", cost: 2 },
        { sku: "Alpha", cost: 3 },
      ]}
      columns={[
        { accessorKey: "sku", header: "SKU" },
        { accessorKey: "cost", header: "Cost" },
      ]}
    />,
  );
  return userEvent.setup();
}
it("sorts and searches rows", async () => {
  const user = setup();
  await user.click(screen.getByRole("button", { name: "SKU" }));
  await waitFor(() =>
    expect(
      within(screen.getAllByRole("row")[1]).getByText("Alpha"),
    ).toBeVisible(),
  );
  await user.type(screen.getByRole("searchbox"), "Bravo");
  expect(screen.queryByText("Alpha")).toBeNull();
  expect(screen.getByText("Bravo")).toBeVisible();
});
it("hides a column, saves a preset, resets and restores it", async () => {
  const user = setup();
  await user.click(screen.getByText("Columns"));
  await user.click(await screen.findByRole("checkbox", { name: "Cost" }));
  await user.keyboard("{Escape}");
  expect(screen.queryByText("Cost")).toBeNull();
  await user.click(screen.getByText("Views"));
  await user.type(await screen.findByLabelText("View name"), "Short");
  await user.click(screen.getByText("Save view"));
  await user.keyboard("{Escape}");
  await user.click(screen.getByText("Reset to default"));
  expect(screen.getByText("Cost")).toBeVisible();
  await user.click(screen.getByText("Views"));
  await user.click(await screen.findByText("Short"));
  await user.keyboard("{Escape}");
  expect(screen.queryByText("Cost")).toBeNull();
});
