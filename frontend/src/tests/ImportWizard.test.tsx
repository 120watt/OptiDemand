import { fireEvent, screen, within } from "@testing-library/react";
import { it, expect } from "vitest";
import { ImportWizard } from "../features/datasets/ImportWizard";
import { mount, dataset } from "./workspace";
const columns = ["date", "quantity", "item_id", "store_id", "price"];
const preview = {
  source_columns: columns,
  original_filename: "sales.csv",
  preview_rows: [{ date: "2026-02-01", quantity: 3 }],
  inferred_types: { date: "string" },
  effective_mapping: Object.fromEntries(columns.map((c) => [c, c])),
  mapping_ready: true,
  validation_summary: {
    accepted_rows: 22,
    rejected_rows: 1,
    observed_zero_sales_rows: 7,
    missing_calendar_dates_in_span: 11,
  },
  sample_invalid_rows: [{ row_number: 23, reasons: ["invalid date"] }],
  feature_usage_disclosure: { note: "Historical features only" },
};
it("previews before commit, guards duplicates, and sends null only for an intentional exclusion", async () => {
  const requests = mount(
    <ImportWizard datasets={[dataset]} />,
    "/datasets?import=1&target=retail",
    { "/datasets/preview": preview },
  );
  const bodies = (path: string) =>
    requests
      .filter((r) => r.url.pathname.endsWith(path))
      .map((r) => r.options.body as FormData);
  const next = () => fireEvent.click(screen.getByText("Next"));
  fireEvent.change(screen.getByLabelText("Select File"), {
    target: { files: [new File(["sale"], "sales.csv")] },
  });
  next();
  await screen.findByText("Map Columns");
  expect(bodies("preview")[0].has("column_mapping_json")).toBe(false);
  fireEvent.change(screen.getByLabelText("date"), { target: { value: "1" } });
  expect(screen.getByText("Re-validate Mapping")).toBeDisabled();
  fireEvent.change(screen.getByLabelText("date"), { target: { value: "0" } });
  fireEvent.change(screen.getByLabelText("price"), {
    target: { value: "exclude" },
  });
  expect(screen.getByText("Next")).toBeDisabled();
  fireEvent.click(screen.getByText("Re-validate Mapping"));
  await screen.findByText(
    "sales.csv · First 1 rows. Preview leaves the library unchanged.",
  );
  await screen.findByRole("button", { name: "Next", busy: false });
  const expected = { date: "date", price: null };
  expect(
    JSON.parse(String(bodies("preview")[1].get("column_mapping_json"))),
  ).toEqual(expected);
  next();
  for (const [label, count] of [
    ["Observed zero sales rows", "7"],
    ["Missing calendar dates", "11"],
  ]) {
    const card = (await screen.findByText(label)).closest("section")!;
    expect(within(card).getByText(count)).toBeVisible();
  }
  expect(screen.getByText("invalid date")).toBeVisible();
  next();
  expect(bodies("upload")).toHaveLength(0);
  expect(screen.getByLabelText("Dataset name")).toHaveValue(dataset.name);
  fireEvent.click(screen.getByText("Confirm Import"));
  expect(await screen.findByText("test-digest")).toBeVisible();
  expect(bodies("upload")[0].get("dataset_id")).toBe("retail");
  expect(
    JSON.parse(String(bodies("upload")[0].get("column_mapping_json"))),
  ).toEqual(expected);
  expect(screen.getByTestId("url")).toHaveTextContent(
    "dataset=retail&version=2",
  );
});
