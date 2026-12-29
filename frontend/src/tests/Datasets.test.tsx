import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { it, expect, vi } from "vitest";
import { Datasets } from "../features/datasets/Datasets";
import { mount } from "./workspace";
vi.mock("../components/charts/EChartBox", () => ({
  EChartBox: ({ title }: { title: string }) => <div>{title}</div>,
}));
vi.mock("../lib/csv", () => ({ saveFile: vi.fn() }));
it("switches all five detail tabs, exports the active filters and compares versions", async () => {
  const user = userEvent.setup();
  const requests = mount(
    <Datasets />,
    "/datasets?dataset=retail&version=2&tab=summary&stores=West&categories=Drinks&q=Tea&start_date=2026-01-01&end_date=2026-01-02",
    {
      "/datasets/retail/export-filtered": new Response("date"),
      "/datasets/retail/quality-examples": {
        sample_missing_date_gaps: [],
        sample_zero_sales_rows: [],
        sample_missing_price_rows: [],
        version_diff: { version_a: 1, version_b: 2, row_count_delta: 99 },
      },
    },
  );
  expect(await screen.findByText("test-digest")).toBeVisible();
  const tab = async (name: string) => {
    await user.click(screen.getByRole("tab", { name }));
    expect(screen.getByRole("tab", { name })).toHaveAttribute(
      "aria-selected",
      "true",
    );
  };
  await tab("Sales Explorer");
  expect(
    await screen.findByText("West · Tea", { selector: "div" }),
  ).toBeVisible();
  fireEvent.click(screen.getByText("Export Filtered CSV"));
  await waitFor(() =>
    expect(
      requests.some((r) => r.url.pathname.endsWith("export-filtered")),
    ).toBe(true),
  );
  expect(
    Object.fromEntries(
      requests.find((r) => r.url.pathname.endsWith("export-filtered"))!.url
        .searchParams,
    ),
  ).toEqual({
    version: "2",
    stores: "West",
    categories: "Drinks",
    q: "Tea",
    start_date: "2026-01-01",
    end_date: "2026-01-02",
  });
  await tab("Data Quality");
  expect(await screen.findByText("Missing Calendar Date Gaps")).toBeVisible();
  expect(screen.getByText("Observed Zero Sales Rows")).toBeVisible();
  await tab("Demand Patterns");
  expect(await screen.findByText("Intermittency Matrix")).toBeVisible();
  await tab("Versions");
  await user.selectOptions(screen.getByLabelText("Compare Against"), "1");
  expect(await screen.findByText("99")).toBeVisible();
  expect(requests.at(-1)?.url.search).toBe("?version=2&compare_version=1");
  await tab("Summary");
  expect(screen.getByText("test-digest")).toBeVisible();
});
