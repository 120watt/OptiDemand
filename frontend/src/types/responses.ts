// These endpoints return open objects in OpenAPI. Keep the known fields in
// sync with the v1 handlers while allowing additional server diagnostics.
type Fields = Record<string, unknown>;
type Versioned = { dataset_id: string; dataset_version: number };
type Mapping = Record<string, string | null>;
export interface DatasetSchema extends Fields {
  schema_version: string;
  required_columns: string[];
  optional_columns: string[];
  column_types: Record<string, string>;
  default_column_mapping: Mapping;
  auto_detect_aliases: Record<string, string[]>;
  intentional_exclusion_rule: string;
  forecast_model_usage_disclosure: Fields;
}
export interface UploadPreview extends Fields {
  preview_only: true;
  original_filename: string;
  file_format: string;
  file_size_bytes: number;
  estimated_rows: number;
  source_columns: string[];
  inferred_types: Record<string, string>;
  preview_rows: Fields[];
  effective_mapping: Mapping;
  mapping_ready: boolean;
  missing_required_fields: string[];
  duplicate_mapping_targets: string[];
  validation_summary:
    | (Fields & {
        raw_rows: number;
        accepted_rows: number;
        rejected_rows: number;
      })
    | null;
  sample_invalid_rows: Fields[];
  feature_usage_disclosure: Fields;
}
type Dimensions = { stores: string[]; categories: string[]; regions: string[] };
type Aggregate = {
  total_quantity: number;
  mean_quantity: number;
  rows: number;
};
export interface Eda extends Fields, Versioned, Dimensions {
  data_scope: "custom_upload";
  row_count: number;
  unique_series_count: number;
  total_quantity: number;
  mean_quantity: number;
  median_quantity: number;
  avg_daily_total_quantity: number;
  zero_sales_pct: number;
  data_coverage_pct: number;
  missing_calendar_dates_in_span: number;
  daily_total_series: { date: string; total_quantity: number }[];
  active_assortment_series: { date: string; active_series: number }[];
  weekly_seasonality: { day_of_week: string; mean_quantity: number | null }[];
  monthly_seasonality: {
    month: string;
    month_num: number;
    mean_quantity: number;
  }[];
  category_breakdown: (Aggregate & { category: string })[];
  store_breakdown: (Aggregate & { store_id: string })[];
  top_series: {
    store_id: string;
    item_id: string;
    category: string;
    total_quantity: number;
  }[];
  price_summary: Fields;
  price_quantity_bins: { price_band: string; mean_quantity: number }[];
  promo_summary: Fields;
  holiday_summary: Fields;
  intermittency_summary: Fields;
  intermittency_matrix: {
    store_id: string;
    item_id: string;
    adi: number;
    cv2: number;
  }[];
  zero_streak_distribution: { bucket: string; streak_count: number }[];
  previous_period_comparison:
    | (Fields & {
        period_days: number;
        total_quantity_delta_pct: number | null;
        avg_daily_delta_pct: number | null;
      })
    | null;
  available_filters: Dimensions & {
    date_min: string | null;
    date_max: string | null;
  };
  applied_filters: Mapping;
}
type Identity = { store_id: string; item_id: string };
type Sample = Identity & {
  date: string;
  quantity: number;
  price: number | null;
};
export interface QualityExamples extends Versioned {
  sample_missing_date_gaps: (Identity & {
    previous_observed_date: string;
    next_observed_date: string;
    missing_days: number;
  })[];
  sample_zero_sales_rows: Sample[];
  sample_missing_price_rows: Sample[];
  version_diff: {
    version_a: number;
    version_b: number;
    row_count_delta: number;
    unique_series_delta: number;
    missing_dates_delta: number;
    zero_sales_delta: number;
    date_min_changed: boolean;
    date_max_changed: boolean;
    mapping_changed: boolean;
    fingerprint_changed: boolean;
  } | null;
  note: string;
}
export interface JobResult {
  result_id: string;
  job_id: string;
  result_type: string;
  dataset_id: string | null;
  dataset_version: number | null;
  artifact_sha256: string | null;
  summary: Fields | null;
}
