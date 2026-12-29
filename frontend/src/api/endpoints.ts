import type { components, paths } from "./schema";
import type { SkuSeries } from "../types/series";
import { request, download } from "./client";
type S = components["schemas"];
type Params<P extends keyof paths> = NonNullable<
  paths[P] extends { get: { parameters: { query?: infer Q } } } ? Q : never
>;
export type DatasetParams = Params<"/api/v1/datasets">;
export type JobParams = Params<"/api/v1/jobs">;
export type Filters = Params<"/api/v1/datasets/{dataset_id}/eda">;
export type SeriesParams = Params<"/api/v1/datasets/{dataset_id}/series">;
export type QualityParams =
  Params<"/api/v1/datasets/{dataset_id}/quality-examples">;
type ExportParams = Params<"/api/v1/datasets/{dataset_id}/export-filtered">;
import type {
  DatasetSchema,
  UploadPreview,
  Eda,
  QualityExamples,
  JobResult,
} from "../types/responses";
import type {
  BacktestResponse,
  CalibrationResponse,
  ForecastsResponse,
  M5BenchmarkEnvelope,
  ModelArtifactItem,
  MonteCarloCompareResponse,
  MonteCarloResponse,
  OptimizeResponse,
  RecommendResponse,
  SimulateResponse,
  TrainResponse,
} from "../types/phase5b";
type Preview = { file: File; column_mapping_json?: string };
type Upload = Preview & {
  name: string;
  description?: string;
  dataset_id?: string;
};
export type LocalSourceItem = {
  id: string;
  name: string;
  filename: string;
  path: string;
  origin: "discovered" | "registered";
  file_format: string | null;
  exists: boolean;
  size_bytes: number | null;
  estimated_rows: number | null;
  modified_at: string | null;
  status: "ready" | "missing" | "too_large" | "invalid_format" | "unreadable";
  error_message: string | null;
  suggested_mapping: Record<string, string> | null;
  description: string | null;
  importable: boolean;
};
export type LocalSourceListResponse = {
  local_dir: string;
  items: LocalSourceItem[];
  total: number;
  ready_count: number;
  issue_count: number;
  container_mode?: boolean;
  arbitrary_paths_allowed?: boolean;
  import_dir_hint?: string | null;
};
function multipart(input: Preview | Upload) {
  const data = new FormData();
  for (const [name, value] of Object.entries(input))
    if (value != null) data.set(name, value);
  return data;
}
function pathId(id: string) {
  if (!id || id === "." || id === "..") throw new Error("Invalid resource ID");
  return encodeURIComponent(id);
}
const datasetPath = (id: string) => "/datasets/" + pathId(id);
export const jobPath = (id: string) => "/jobs/" + pathId(id);
export const api = {
  health: (signal?: AbortSignal) =>
    request<S["HealthResponse"]>("/health", { signal }),
  ready: (signal?: AbortSignal) =>
    request<S["ReadinessResponse"]>("/ready", { signal }),
  capabilities: (signal?: AbortSignal) =>
    request<S["CapabilitiesResponse"]>("/capabilities", { signal }),
  datasets: (query: DatasetParams = {}, signal?: AbortSignal) =>
    request<S["DatasetListResponse"]>("/datasets", { query, signal }),
  localDatasets: (signal?: AbortSignal) =>
    request<LocalSourceListResponse>("/datasets/local", { signal }),
  registerLocalDataset: (
    body: { path: string; name?: string | null; column_mapping?: Record<string, string | null> | null },
    signal?: AbortSignal,
  ) =>
    request<LocalSourceItem>("/datasets/local/register", {
      method: "POST",
      body,
      signal,
    }),
  deleteLocalDataset: (sourceId: string, signal?: AbortSignal) =>
    request<void>("/datasets/local/" + pathId(sourceId), {
      method: "DELETE",
      signal,
    }),
  importLocalDataset: (
    sourceId: string,
    body: { name?: string | null; description?: string | null; dataset_id?: string | null } = {},
    signal?: AbortSignal,
  ) =>
    request<S["DatasetResponse"]>("/datasets/local/" + pathId(sourceId) + "/import", {
      method: "POST",
      body,
      signal,
    }),
  sample: (signal?: AbortSignal) => download("/datasets/sample", signal),
  schema: (signal?: AbortSignal) =>
    request<DatasetSchema>("/datasets/schema", { signal }),
  preview: (input: Preview, signal?: AbortSignal) =>
    request<UploadPreview>("/datasets/preview", {
      method: "POST",
      body: multipart(input),
      signal,
    }),
  upload: (input: Upload, signal?: AbortSignal) =>
    request<S["DatasetResponse"]>("/datasets/upload", {
      method: "POST",
      body: multipart(input),
      signal,
    }),
  dataset: (id: string, signal?: AbortSignal) =>
    request<S["DatasetResponse"]>(datasetPath(id), { signal }),
  deleteDataset: (id: string, signal?: AbortSignal) =>
    request<void>(datasetPath(id), { method: "DELETE", signal }),
  versions: (id: string, signal?: AbortSignal) =>
    request<S["DatasetVersionResponse"][]>(datasetPath(id) + "/versions", {
      signal,
    }),
  eda: (id: string, query: Filters = {}, signal?: AbortSignal) =>
    request<Eda>(datasetPath(id) + "/eda", { query, signal }),
  series: (id: string, query: SeriesParams & {
    model_name?: string;
    model_artifact_id?: string;
    include_extension?: boolean;
  } = {}, signal?: AbortSignal) =>
    request<SkuSeries>(datasetPath(id) + "/series", { query, signal }),
  qualityExamples: (
    id: string,
    query: QualityParams = {},
    signal?: AbortSignal,
  ) =>
    request<QualityExamples>(datasetPath(id) + "/quality-examples", {
      query,
      signal,
    }),
  exportFiltered: (
    id: string,
    query: ExportParams = {},
    signal?: AbortSignal,
  ) => download(datasetPath(id) + "/export-filtered", signal, query),
  jobs: (query: JobParams = {}, signal?: AbortSignal) =>
    request<S["JobListResponse"]>("/jobs", { query, signal }),
  submitJob: (input: S["JobSubmitRequest"], signal?: AbortSignal) =>
    request<S["JobResponse"]>("/jobs", { method: "POST", body: input, signal }),
  jobDetail: (id: string, signal?: AbortSignal) =>
    request<S["JobResponse"]>(jobPath(id), { signal }),
  jobLogs: (id: string, signal?: AbortSignal) =>
    download(jobPath(id) + "/logs", signal),
  jobResult: (id: string, signal?: AbortSignal) =>
    request<JobResult>(jobPath(id) + "/result", { signal }),
  cancel: (id: string, signal?: AbortSignal) =>
    request<S["JobActionResponse"]>(jobPath(id) + "/cancel", {
      method: "POST",
      signal,
    }),
  pause: (id: string, signal?: AbortSignal) =>
    request<S["JobActionResponse"]>(jobPath(id) + "/pause", {
      method: "POST",
      signal,
    }),
  resume: (id: string, signal?: AbortSignal) =>
    request<S["JobActionResponse"]>(jobPath(id) + "/resume", {
      method: "POST",
      signal,
    }),
  retry: (id: string, signal?: AbortSignal) =>
    request<S["JobActionResponse"]>(jobPath(id) + "/retry", {
      method: "POST",
      signal,
    }),
  trainModels: (
    id: string,
    body: S["TrainRequest"],
    signal?: AbortSignal,
  ) =>
    request<TrainResponse>(datasetPath(id) + "/train", {
      method: "POST",
      body,
      signal,
    }),
  backtest: (
    id: string,
    body: S["BacktestRequest"],
    signal?: AbortSignal,
  ) =>
    request<BacktestResponse>(datasetPath(id) + "/backtest", {
      method: "POST",
      body,
      signal,
    }),
  models: (id: string, version?: number, signal?: AbortSignal) =>
    request<ModelArtifactItem[]>(datasetPath(id) + "/models", {
      query: version ? { version } : undefined,
      signal,
    }),
  forecasts: (
    id: string,
    query: Params<"/api/v1/datasets/{dataset_id}/forecasts"> & {
      model_artifact_id?: string;
      include_extension?: boolean;
    },
    signal?: AbortSignal,
  ) =>
    request<ForecastsResponse>(datasetPath(id) + "/forecasts", {
      query,
      signal,
    }),
  calibration: (id: string, version?: number, signal?: AbortSignal) =>
    request<CalibrationResponse>(datasetPath(id) + "/calibration", {
      query: version ? { version } : undefined,
      signal,
    }),
  skus: (
    id: string,
    query: {
      version?: number;
      q?: string;
      store?: string;
      category?: string;
      limit?: number;
      offset?: number;
    } = {},
    signal?: AbortSignal,
  ) =>
    request<{
      dataset_id: string;
      dataset_version: number;
      total: number;
      offset: number;
      limit: number;
      available_stores: string[];
      available_categories: string[];
      ordering_rule: string;
      items: {
        store_id: string;
        item_id: string;
        category: string;
        region: string;
        total_quantity: number;
        obs_count: number;
        zero_pct: number;
      }[];
    }>(datasetPath(id) + "/skus", { query, signal }),
  explain: (
    id: string,
    query: {
      version?: number;
      model_artifact_id?: string;
      store_id?: string;
      item_id?: string;
      horizon_step?: number;
    } = {},
    signal?: AbortSignal,
  ) =>
    request<{
      dataset_scope: "custom_upload";
      dataset_id: string;
      dataset_version: number;
      model_artifact_id: string | null;
      experiment_id?: string;
      available: boolean;
      reason?: string;
      model_name?: string;
      feature_schema_version?: string;
      method?: string;
      causal_warning?: string;
      feature_importance?: {
        feature: string;
        label: string;
        gain: number;
        gain_share_pct: number;
        split_count: number;
      }[];
      sku_contributions?: {
        store_id: string;
        item_id: string;
        horizon_step: number;
        target_date: string;
        base_raw_margin: number;
        predicted_raw_margin: number;
        predicted_units: number;
        saved_forecast_units?: number;
        link_function?: string;
        note: string;
        contributions: {
          feature: string;
          label: string;
          value: number | null;
          contribution_margin: number;
        }[];
      } | null;
    }>(datasetPath(id) + "/explain", { query, signal }),
  recommend: (
    id: string,
    body: S["SkuRecommendRequest"],
    signal?: AbortSignal,
  ) =>
    request<RecommendResponse>(datasetPath(id) + "/inventory/recommend", {
      method: "POST",
      body,
      signal,
    }),
  simulate: (
    id: string,
    body: S["CustomSimulateRequest"],
    signal?: AbortSignal,
  ) =>
    request<SimulateResponse>(datasetPath(id) + "/inventory/simulate", {
      method: "POST",
      body,
      signal,
    }),
  monteCarlo: (
    id: string,
    body: S["CustomMonteCarloRequest"],
    signal?: AbortSignal,
  ) =>
    request<MonteCarloResponse>(datasetPath(id) + "/inventory/monte-carlo", {
      method: "POST",
      body,
      signal,
    }),
  monteCarloCompare: (
    id: string,
    body: S["ComparisonRequest"],
    signal?: AbortSignal,
  ) =>
    request<MonteCarloCompareResponse>(
      datasetPath(id) + "/inventory/monte-carlo/compare",
      {
        method: "POST",
        body,
        signal,
      },
    ),
  optimize: (
    id: string,
    body: S["CustomOptimizeRequest"],
    signal?: AbortSignal,
  ) =>
    request<OptimizeResponse>(datasetPath(id) + "/inventory/optimize", {
      method: "POST",
      body,
      signal,
    }),
  exportResult: (
    resultId: string,
    fmt: "csv" | "json",
    mode: "actionable" | "diagnostic" = "actionable",
    signal?: AbortSignal,
  ) =>
    download("/exports/" + pathId(resultId), signal, { fmt, mode }),
  m5Summary: (signal?: AbortSignal) =>
    request<M5BenchmarkEnvelope>("/benchmarks/m5/summary", { signal }),
  m5Attribution: (signal?: AbortSignal) =>
    request<M5BenchmarkEnvelope>("/benchmarks/m5/attribution", { signal }),
  m5Calibration: (signal?: AbortSignal) =>
    request<M5BenchmarkEnvelope>("/benchmarks/m5/calibration", { signal }),
  m5FullScale: (signal?: AbortSignal) =>
    request<M5BenchmarkEnvelope>("/benchmarks/m5/full-scale", { signal }),
};
