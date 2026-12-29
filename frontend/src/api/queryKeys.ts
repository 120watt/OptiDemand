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
  schema: () => ["schema"] as const,
  dataset: (id: string) => ["datasets", id, "dataset"] as const,
  versions: (id: string) => ["datasets", id, "versions"] as const,
  eda: (id: string, query: Filters = {}) =>
    ["datasets", id, "eda", query] as const,
  series: (id: string, query: SeriesParams = {}) =>
    ["datasets", id, "series", query] as const,
  qualityExamples: (id: string, query: QualityParams = {}) =>
    ["datasets", id, "qualityExamples", query] as const,
  jobs: (query: JobParams = {}) => ["jobs", query] as const,
  jobDetail: (id: string) => ["jobs", id, "jobDetail"] as const,
  jobLogs: (id: string) => ["jobs", id, "jobLogs"] as const,
  jobResult: (id: string) => ["jobs", id, "jobResult"] as const,
};
