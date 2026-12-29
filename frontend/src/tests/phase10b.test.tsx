import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { AppProvider, TOUR_STORAGE_KEY } from "../app/AppContext";
import { WalkthroughTour } from "../components/layout/WalkthroughTour";
import { FaqPage } from "../features/help/FaqPage";
import { HelpPage } from "../features/help/HelpPage";
import { NotFoundPage } from "../features/help/NotFoundPage";
import { LocalSourcesCard } from "../features/datasets/LocalSourcesCard";
import { Benchmarks } from "../features/benchmarks/Benchmarks";

vi.mock("../components/charts/EChartBox", () => ({
  EChartBox: ({ title }: { title: string }) => <div>{title}</div>,
}));

function wrap(ui: React.ReactNode, initialEntry = "/") {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={[initialEntry]}>
        <AppProvider>{ui}</AppProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  localStorage.clear();
  vi.restoreAllMocks();
});

describe("Phase 10B UI features & audit fixes", () => {
  it("opens WalkthroughTour on first visit, navigates steps, and persists Skip", () => {
    wrap(<WalkthroughTour />);
    expect(screen.getByRole("dialog")).toBeVisible();
    expect(screen.getByText(/Step 1 of/)).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: /Next/i }));
    expect(screen.getByText(/Step 2 of/)).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: /Back/i }));
    expect(screen.getByText(/Step 1 of/)).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: /Skip tour/i }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(localStorage.getItem(TOUR_STORAGE_KEY)).toBe("1");
  });

  it("filters FAQ issues by search and expands numbered fixes with walkway links", () => {
    localStorage.setItem(TOUR_STORAGE_KEY, "1");
    wrap(<FaqPage />, "/faq");
    expect(screen.getByText("Datasets & Local Files")).toBeVisible();

    const search = screen.getByLabelText("Search FAQ issues");
    fireEvent.change(search, { target: { value: "500,000" } });
    expect(screen.getByText(/exceeds 50 MB/i)).toBeVisible();
    expect(screen.queryByText(/Entered 0.95 for Min fill rate/i)).toBeNull();

    fireEvent.click(screen.getByText(/exceeds 50 MB/i));
    expect(screen.getByText(/Cause:/)).toBeVisible();
    expect(screen.getByRole("link", { name: /Open Datasets/i })).toHaveAttribute(
      "href",
      "/datasets",
    );
  });

  it("builds mailto issue report link on HelpPage with maintainer email and GitHub link", () => {
    localStorage.setItem(TOUR_STORAGE_KEY, "1");
    wrap(<HelpPage />, "/help");
    expect(screen.getByText(/devsrivastava54@gmail\.com/)).toBeVisible();
    expect(screen.getByRole("link", { name: /GitHub Profile/i })).toHaveAttribute(
      "href",
      "https://github.com/120watt",
    );
    fireEvent.change(screen.getByLabelText("Short issue title"), {
      target: { value: "Broken path test" },
    });
    const draft = screen.getByRole("link", { name: /Open email draft/i });
    expect(draft.getAttribute("href")).toContain("mailto:devsrivastava54%40gmail.com");
    expect(draft.getAttribute("href")).toContain("Broken%20path%20test");
  });

  it("renders explicit 404 NotFoundPage for unknown routes", () => {
    localStorage.setItem(TOUR_STORAGE_KEY, "1");
    wrap(
      <Routes>
        <Route path="*" element={<NotFoundPage />} />
      </Routes>,
      "/does-not-exist",
    );
    expect(screen.getByText("404")).toBeVisible();
    expect(screen.getByText("/does-not-exist")).toBeVisible();
  });

  it("LocalSourcesCard surfaces missing-file error and disables import", async () => {
    localStorage.setItem(TOUR_STORAGE_KEY, "1");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/datasets/local/register")) {
          return new Response(
            JSON.stringify({
              error: {
                code: "local_file_missing",
                message: "File not found at 'C:\\missing.csv'.",
              },
            }),
            { status: 404, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(
          JSON.stringify({
            local_dir: "C:\\data\\external_test",
            total: 2,
            ready_count: 1,
            issue_count: 1,
            items: [
              {
                id: "loc_ready",
                name: "Superstore Sales",
                filename: "superstore_sales.csv",
                path: "C:\\data\\external_test\\superstore_sales.csv",
                origin: "discovered",
                file_format: "csv",
                exists: true,
                size_bytes: 2048,
                estimated_rows: 100,
                modified_at: null,
                status: "ready",
                error_message: null,
                suggested_mapping: null,
                description: "US retail",
                importable: true,
              },
              {
                id: "reg_missing",
                name: "Moved File",
                filename: "moved.csv",
                path: "C:\\moved.csv",
                origin: "registered",
                file_format: "csv",
                exists: false,
                size_bytes: null,
                estimated_rows: null,
                modified_at: null,
                status: "missing",
                error_message: "File not found at 'C:\\moved.csv'. It may have been moved.",
                suggested_mapping: null,
                description: null,
                importable: false,
              },
            ],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }),
    );

    wrap(<LocalSourcesCard />, "/datasets");
    expect(await screen.findByText("Superstore Sales")).toBeVisible();
    expect(screen.getByText("Moved File")).toBeVisible();
    expect(screen.getByText(/It may have been moved/i)).toBeVisible();

    const importBtns = screen.getAllByRole("button", { name: /Import into workspace/i });
    expect(importBtns[0]).not.toBeDisabled();
    expect(importBtns[1]).toBeDisabled();

    fireEvent.change(screen.getByLabelText(/Full file path/i), {
      target: { value: "C:\\missing.csv" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Check & Add Path/i }));
    await waitFor(() =>
      expect(screen.getByText(/File not found at 'C:\\missing\.csv'/i)).toBeVisible(),
    );
  });

  it("Benchmarks CalibrationTab shows em-dash instead of $0.00 for null reference fields", async () => {
    localStorage.setItem(TOUR_STORAGE_KEY, "1");
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        new Response(
          JSON.stringify({
            artifact_name: "phase6e_ltd_calibration.json",
            data: {
              disclosure: "Pre-Fold-4",
              conclusion: "Test",
              method_comparison: [
                {
                  key: "naive_sum_daily_p90",
                  method: "Naive Sum of Daily P90 (Phase 6B Ref)",
                  p10_p90_coverage: null,
                  p10_p90_gap_pp: null,
                  p90_coverage: 0.974,
                  p95_coverage: null,
                  mean_p10_p90_width: null,
                  winkler_score_80: null,
                  downstream_fold4_rss_eoq: null,
                },
              ],
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      ),
    );
    wrap(<Benchmarks />, "/benchmarks");
    fireEvent.click(screen.getByRole("tab", { name: "Fold 4 Calibration" }));
    expect(await screen.findByText("Naive Sum of Daily P90 (Phase 6B Ref)")).toBeVisible();
    expect(screen.queryByText("$0.00")).toBeNull();
    expect(screen.queryByText("0.00%")).toBeNull();
  });
});
