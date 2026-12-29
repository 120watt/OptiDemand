import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { vi } from "vitest";
import type { ReactNode } from "react";
import { AppProvider } from "../app/AppContext";

export const version = {
  id: "v2",dataset_id:"retail",fingerprint_sha256:"test-fingerprint",original_filename:"retail.csv",file_format:"csv",row_count:30,unique_series_count:1,date_min:"2026-01-01",date_max:"2026-01-30",column_mapping:{},created_at:"2026-02-01",
  version: 2,
  parquet_sha256: "test-digest",
  validation_report: {
    null_price_rows: 2,
    invalid_or_nonpositive_price_rows: 1,
  },
};
export const dataset = {
  id: "retail",owner_id:"owner",description:null,created_at:"2026-02-01",updated_at:"2026-02-01",data_scope:"custom_upload",
  name: "Sample Retail Dataset",
  current_version: 2,
  latest_version: version,
};
export const sku = { store_id: "West", item_id: "Tea", category: "Drinks" };
export const eda = {
  dataset_version: 2,
  row_count: 30,
  unique_series_count: 1,
  total_quantity: 123,
  avg_daily_total_quantity: 4.1,
  zero_sales_pct: 10,
  data_coverage_pct: 90,
  missing_calendar_dates_in_span: 3,
  intermittency_summary: { intermittent_series_share_pct: 25 },
  daily_total_series: [{ date: "2026-01-01", total_quantity: 1 }],
  previous_period_comparison: null,
  available_filters: { stores: ["West"], categories: ["Drinks"] },
  top_series: [{ ...sku, total_quantity: 123 }],
  weekly_seasonality: [],
  store_breakdown: [],
  category_breakdown: [],
  monthly_seasonality: [],
  active_assortment_series: [],
  zero_streak_distribution: [],
  intermittency_matrix: [],
  price_summary: { available: false },
  promo_summary: { available: false },
  holiday_summary: { available: false },
};
export const series = {
  dates: ["2026-01-01", "2026-01-02"],
  actual: [1, null],
  sku_meta: sku,
  catalog_sample: [sku],
  available_models: [],
  val_predictions: {},
  future_predictions: {},
};
export const job = {
  id: "job1",owner_id:"owner",dataset_id:"retail",dataset_version:2,experiment_id:null,idempotency_key:null,request_hash:"test",error_message:null,cancel_requested:false,pause_requested:false,has_checkpoint:false,created_at:"2026-02-01",updated_at:"2026-02-01",started_at:null,finished_at:null,
  job_type: "feature_build",
  status: "running",
  stage: "building",
  progress_pct: 43,
  elapsed_sec: 10,
  eta_sec: null,
  attempt_count: 1,
  max_attempts: 2,
  telemetry: {
    cpu_percent: 34,
    peak_rss_mb: null,
    available_ram_gb: null,
    disk_free_gb: null,
  },
};
function Location() {
  return <output data-testid="url">{useLocation().search}</output>;
}
export function mount(
  node: ReactNode,
  path: string,
  routes: Record<string, unknown> = {},
) {
  const data: Record<string, unknown> = {
    "/datasets": { items: [dataset], total: 1 },
    "/datasets/retail/versions": [
      version,
      { ...version, id: "v1", version: 1 },
    ],
    "/datasets/retail/eda": eda,
    "/datasets/retail/series": series,
    "/datasets/retail/models": [],
    "/jobs": { items: [], total: 0 },
    "/capabilities": { upload_limits: { max_upload_bytes: 10000 } },
    "/datasets/upload": dataset,
    ...routes,
  };
  const requests: { url: URL; options: RequestInit }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, options: RequestInit) => {
      const url = new URL(input, "http://localhost");
      requests.push({ url, options });
      const route = url.pathname.replace("/api/v1", "");
      const value = route==="/jobs"&&options.method==="POST"?job:data[route];
      if (value === undefined) throw Error("Unexpected request " + route);
      return value instanceof Response ? value.clone() : Response.json(value);
    }),
  );
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60000 } },
  });
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <AppProvider>
          {node}
          <Location />
        </AppProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return requests;
}
