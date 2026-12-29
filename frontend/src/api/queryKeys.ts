import type {
  DatasetParams,
  JobParams,
  Filters,
  SeriesParams,
  QualityParams,
} from "./endpoints";
export const queryKeys = {
  health: () => ["health"] as const,
  ready: () => ["ready"] as const,
  capabilities: () => ["capabilities"] as const,
  datasets: (query: DatasetParams = {}) => ["datasets", query] as const,
  localDatasets: () => ["datasets", "local"] as const,
  schema: () => ["schema"] as const,
  dataset: (id: string) => ["datasets", id, "dataset"] as const,
  versions: (id: string) => ["datasets", id, "versions"] as const,
  eda: (id: string, query: Filters = {}) =>
    ["datasets", id, "eda", query] as const,
  series: (
    id: string,
    query: SeriesParams & {
      model_name?: string;
      model_artifact_id?: string;
      include_extension?: boolean;
    } = {},
  ) => ["datasets", id, "series", query] as const,
  qualityExamples: (id: string, query: QualityParams = {}) =>
    ["datasets", id, "qualityExamples", query] as const,
  jobs: (query: JobParams = {}) => ["jobs", query] as const,
  jobDetail: (id: string) => ["jobs", id, "jobDetail"] as const,
  jobLogs: (id: string) => ["jobs", id, "jobLogs"] as const,
  jobResult: (id: string) => ["jobs", id, "jobResult"] as const,
  models: (id: string, version?: number) =>
    ["datasets", id, "models", version ?? "latest"] as const,
  forecasts: (id: string, query: Record<string, unknown>) =>
    ["datasets", id, "forecasts", query] as const,
  skus: (id: string, query: Record<string, unknown>) =>
    ["datasets", id, "skus", query] as const,
  explain: (id: string, query: Record<string, unknown>) =>
    ["datasets", id, "explain", query] as const,
  calibration: (id: string, version?: number) =>
    ["datasets", id, "calibration", version ?? "latest"] as const,
  m5: (kind: "summary" | "attribution" | "calibration" | "full-scale") =>
    ["benchmarks", "m5", kind] as const,
};
