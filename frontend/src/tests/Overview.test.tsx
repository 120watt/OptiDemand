import { fireEvent, screen, waitFor } from "@testing-library/react";
import { it, expect, vi } from "vitest";
import { Overview } from "../features/overview/Overview";
import { mount, eda, series, job } from "./workspace";
vi.mock("../components/charts/EChartBox", () => ({
  EChartBox: ({ title }: { title: string }) => <div>{title}</div>,
}));
it("offers onboarding and selects the existing sample without another upload", async () => {
  const requests = mount(<Overview />, "/");
  expect(screen.getByText("Plan demand and inventory")).toBeVisible();
  expect(screen.getByText("Upload Dataset")).toHaveAttribute(
    "href",
    "/datasets?import=1",
  );
  fireEvent.click(screen.getByText("Try Sample Data"));
  await screen.findByText("Total Demand");
  expect(screen.getByTestId("url")).toHaveTextContent(
    "dataset=retail&version=2",
  );
  expect(requests.some((r) => /sample|upload/.test(r.url.pathname))).toBe(
    false,
  );
});
it("uploads the downloaded sample once when the library is empty", async () => {
  const requests = mount(<Overview />, "/", {
    "/datasets": { items: [], total: 0 },
    "/datasets/sample": new Response("date,quantity"),
  });
  fireEvent.click(screen.getByText("Try Sample Data"));
  await screen.findByText("Total Demand");
  const uploads = requests.filter((r) => r.url.pathname.endsWith("upload"));
  expect(uploads).toHaveLength(1);
  const form = uploads[0].options.body as FormData;
  expect(form.get("name")).toBe("Sample Retail Dataset");
  expect((form.get("file") as File).size).toBe(13);
});
it("keeps deltas neutral and links evidence to quality and jobs", async () => {
  mount(<Overview />, "/?dataset=retail", {
    "/jobs": { items: [{ ...job, status: "paused" }], total: 1 },
  });
  expect(await screen.findAllByText("No prior period")).toHaveLength(2);
  expect(screen.getByText("Recorded zeros (not stockouts)")).toBeVisible();
  expect(screen.getByText("Observed vs calendar span")).toBeVisible();
  expect(await screen.findByText("Open Forecasting")).toHaveAttribute(
    "href",
    "/forecasting?dataset=retail",
  );
  expect(screen.queryByText(/^[+-]\d+%$/)).toBeNull();
  expect(screen.getByText("3 missing calendar dates")).toHaveAttribute(
    "href",
    expect.stringContaining("tab=quality"),
  );
  expect(await screen.findByText("2 null prices across this version")).toBeVisible();
  expect(screen.getByText("feature build · paused")).toHaveAttribute(
    "href",
    "/jobs?dataset=retail",
  );
  expect(screen.queryByText(/confirmed stockouts/i)).toBeNull();
});
it("uses real deltas, model data and URL filters and saves only filters", async () => {
  const requests = mount(
    <Overview />,
    "/?dataset=retail&version=2&stores=West&q=Tea",
    {
      "/datasets/retail/eda": {
        ...eda,
        previous_period_comparison: {
          period_days: 7,
          total_quantity_delta_pct: 12,
          avg_daily_delta_pct: null,
        },
      },
      "/datasets/retail/series": {
        ...series,
        available_models: ["tsb_intermittent"],
        future_predictions: {
          tsb_intermittent: {
            dates: ["2026-01-03"],
            values: [2],
            trained_horizon_days: 1,
            extrapolated_days: 0,
          },
        },
      },
    },
  );
  expect(await screen.findByText("+12%")).toBeVisible();
  expect(await screen.findByText("SKU Forecast Comparison")).toBeVisible();
  expect(
    requests
      .find((r) => r.url.pathname.endsWith("series"))
      ?.url.searchParams.get("item_id"),
  ).toBe("Tea");
  fireEvent.click(screen.getByText("Save View"));
  expect(localStorage.getItem("optidemand.filters")).toBe("stores=West&q=Tea");
  fireEvent.click(screen.getByText("Clear filters"));
  await waitFor(() =>
    expect(screen.getByTestId("url").textContent).toBe(
      "?dataset=retail&version=2",
    ),
  );
  fireEvent.click(screen.getByText("Apply saved view"));
  expect(screen.getByLabelText("SKU search")).toHaveValue("Tea");
});
it("shows zero-baseline copy and truncated-horizon notice honestly", async () => {
  mount(<Overview />, "/?dataset=retail&version=2", {
    "/datasets/retail/eda": {
      ...eda,
      previous_period_comparison: {
        period_days: 7,
        total_quantity_delta_pct: null,
        avg_daily_delta_pct: null,
      },
    },
    "/datasets/retail/series": {
      ...series,
      available_models: ["tsb_intermittent"],
      future_predictions: {
        tsb_intermittent: {
          dates: ["2026-01-03"],
          values: [2],
          trained_horizon_days: 1,
          requested_horizon_days: 7,
          returned_days: 1,
          truncated_days: 6,
          extrapolated_days: 0,
        },
      },
    },
  });
  expect(await screen.findAllByText("Prior demand was 0")).toHaveLength(2);
  expect(
    await screen.findByText("Forecast stops at trained horizon"),
  ).toBeVisible();
  expect(
    screen.queryByText("Forecast includes extrapolated days"),
  ).toBeNull();
});
