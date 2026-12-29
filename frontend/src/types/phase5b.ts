export type Fields = Record<string, unknown>;

export interface ModelMetrics {
  training_seconds?: number;
  artifact_bytes?: number;
  rmse: number;
  mae: number;
  wmape: number | null;
  bias: number;
  relative_bias_pct?: number | null;
  total_actual?: number;
  total_pred?: number;
  horizon_evaluated_days?: number;
  calibration?: {
    residual_quantiles?: { q10: number; q50: number; q90: number; q95: number };
    p10_p90_coverage?: number;
    p10_p90_width?: number;
    winkler_score_80?: number;
    pinball_p10?: number;
    pinball_p50?: number;
    pinball_p90?: number;
    pinball_p95?: number;
    note?: string;
  };
}

export interface ModelResultRow {
  model_name: string;
  status: string;
  reason?: string;
  artifact_format?: string;
  artifact_sha256?: string;
  train_rows?: number;
  metrics: ModelMetrics | null;
}

export interface TrainResponse {
  dataset_scope: "custom_upload";
  n_skus: number;
  total_calendar_days: number;
  train_origin_date: string;
  forecast_origin_date: string;
  requested_validation_days: number;
  validation_days: number;
  validation_days_note: string | null;
  horizon_days: number;
  ranking_criterion: string;
  ranking_note: string;
  best_model_by_rmse: string | null;
  feature_usage_disclosure: Fields;
  model_results: ModelResultRow[];
  experiment_id: string;
  result_id: string;
}

export interface ModelArtifactItem {
  id: string;
  model_artifact_id?: string | null;
  experiment_id: string;
  dataset_id: string;
  dataset_version: number;
  model_name: string;
  artifact_format: string;
  artifact_sha256: string;
  manifest_sha256?: string | null;
  forecast_origin_date?: string | null;
  trained_horizon_days?: number | null;
  validation_days?: number | null;
  validation_start_date?: string | null;
  validation_end_date?: string | null;
  training_rows_by_step?: Record<string, number> | null;
  is_latest?: boolean;
  metrics: ModelMetrics;
  feature_cols: string[];
  train_rows: number;
  created_at: string;
}

export interface ForecastsResponse {
  dataset_scope: "custom_upload";
  dataset_id: string;
  dataset_version: number;
  model_artifact_id?: string | null;
  experiment_id?: string | null;
  artifact_sha256?: string | null;
  manifest_sha256?: string | null;
  dates?: string[];
  forecast_origin_date?: string | null;
  model_requested: string | null;
  model_used: string;
  fallback_used: boolean;
  fallback_reason: string | null;
  trained_horizon_days: number;
  validation_days?: number | null;
  requested_horizon_days?: number;
  returned_days?: number;
  truncated_days?: number;
  directly_predicted_days: number;
  extrapolated_days: number;
  extension_method: string;
  point_source?: ("direct" | "extension" | "fallback")[];
  interval_calibration_applicable: boolean;
  direct_horizon_intervals_available?: boolean;
  calibrated_interval_days?: number;
  horizon_days: number;
  intervals_source: string;
  series: {
    store_id: string;
    item_id: string;
    category: string;
    point_forecast: number[];
    p10?: (number | null)[];
    p90?: (number | null)[];
  }[];
}

export interface BacktestResponse {
  dataset_scope?: string;
  n_folds?: number;
  horizon_days?: number;
  folds?: {
    fold?: number;
    origin_date?: string;
    eval_start_date?: string;
    eval_end_date?: string;
    models?: Record<string, ModelMetrics>;
  }[];
  summary?: Record<string, ModelMetrics>;
}

export interface CalibrationResponse {
  dataset_scope: "custom_upload";
  dataset_id: string;
  dataset_version: number;
  models: {
    model_name: string;
    calibration: ModelMetrics["calibration"] | null;
    rmse: number | null;
    wmape: number | null;
  }[];
}

export interface RecommendResponse {
  dataset_scope: "custom_upload";
  store_id: string;
  item_id: string;
  category: string;
  selection_rule?: string;
  calculated_at?: string;
  model_used: string;
  fallback_used: boolean;
  forecast_metadata: Fields;
  protection_days: number;
  retail_price_used: number;
  plan: {
    recommended_order_qty: number;
    inventory_position?: number;
    expected_demand?: number;
    expected_demand_p?: number;
    safety_stock?: number;
    order_up_to?: number;
    target_order_up_to?: number;
    reorder_point?: number;
    shortage_prob_after_order?: number;
    expected_shortage_after_order?: number;
    shortage_prob_after_order_pre_cap?: number;
    expected_shortage_after_order_pre_cap?: number;
    capacity_clamped?: boolean;
    binding_constraint?: string;
    [k: string]: unknown;
  };
  effective_config: Fields;
  assumptions_disclosure: string;
  result_id: string;
}

export interface PolicyMetrics extends Fields {
  total_relevant_cost?: number;
  holding_cost?: number;
  ordering_cost?: number;
  stockout_cost?: number;
  backorder_cost?: number;
  procurement_cost?: number;
  fill_rate?: number;
  cycle_service_level?: number;
  stockout_day_rate?: number;
  avg_on_hand_inventory?: number;
  order_count?: number;
  total_units_ordered?: number;
  total_demand?: number;
  lost_sales?: number;
  units_short?: number;
  ending_backorder?: number;
}

export interface SimulateResponse {
  dataset_scope: "custom_upload";
  n_skus: number;
  eval_days: number;
  prediction_origin: string;
  eval_start_date: string;
  eval_end_date: string;
  missing_calendar_cells_in_eval: number;
  model_requested: string | null;
  model_used: string;
  fallback_used: boolean;
  fallback_reason: string | null;
  prediction_boundary_padded: boolean;
  prediction_boundary_max_padded_days: number;
  prediction_boundary_note: string | null;
  supported_evaluation_windows: {
    model_name: string;
    eval_start_date: string;
    eval_end_date: string;
    eval_days: number;
    origin_date?: string;
  }[];
  policies: Record<string, PolicyMetrics>;
  effective_config: Fields;
  causality_note: string;
  assumptions_disclosure: string;
  result_id: string;
}

export interface MonteCarloResponse {
  dataset_scope: "custom_upload";
  store_id: string;
  item_id: string;
  selection_rule?: string;
  calculated_at?: string;
  model_used: string;
  fallback_used: boolean;
  forecast_metadata: Fields;
  monte_carlo: Fields;
  effective_config: Fields;
  assumptions_disclosure: string;
  result_id: string;
}

export interface PairedStat {
  n_pairs: number;
  baseline_mean: number | null;
  stress_mean: number | null;
  mean_delta: number | null;
  sd_delta: number | null;
  mc_se_delta: number | null;
  ci95_low_mc: number | null;
  ci95_high_mc: number | null;
}

export type PolicyId =
  | "seasonal_naive_7"
  | "lgbm_forecast_driven"
  | "ss_policy";

export interface PolicyComparison {
  policy_id: PolicyId;
  forecast_model_used: string;
  relevant_cost: PairedStat;
  fill_rate: PairedStat;
  cycle_service_level: PairedStat;
  units_short: PairedStat;
  stockout_probability: PairedStat;
  baseline_p95_cost: number;
  stress_p95_cost: number;
  p95_cost_delta: number;
  probability_stress_cost_higher: number;
  probability_cost_tie: number;
  zero_demand_paths_baseline: number;
  zero_demand_paths_stress: number;
}

export interface MonteCarloCompareResponse {
  dataset_id: string;
  dataset_version: number;
  model_name: string;
  model_artifact_id?: string | null;
  experiment_id?: string | null;
  artifact_sha256?: string | null;
  manifest_sha256?: string | null;
  forecast_origin_date?: string | null;
  trained_horizon_days?: number | null;
  validation_days?: number | null;
  result_id: string;
  store_id: string;
  item_id: string;
  seed: number;
  n_paths: number;
  horizon_days: number;
  crn_scheme: "path_indexed_v1";
  delta_direction: "stress_minus_baseline";
  paired: true;
  effective_config: Fields;
  baseline_scenario: Fields;
  stress_scenario: Fields;
  policies: Partial<Record<PolicyId, PolicyComparison>>;
}

export type AllocationStatus =
  | "funded"
  | "partial"
  | "deferred"
  | "no_order_needed";

export interface OptimizeRecommendation {
  store_id: string;
  item_id: string;
  category: string;
  opening_inventory: number;
  expected_demand_p: number;
  unit_cost?: number;
  order_qty: number;
  standalone_order_qty?: number;
  deferred_qty?: number;
  estimated_spend: number;
  allocation_status?: AllocationStatus;
  allocation_reason?: string;
}

export interface OptimizeMethodRow extends Fields {
  status?: string;
  is_feasible?: boolean;
  is_proven_optimal_on_grid?: boolean;
  expected_relevant_cost?: number;
  total_spend?: number;
  expected_fill_rate?: number;
  expected_shortage_units?: number;
  deferred_skus?: number;
  mip_gap?: number | null;
  solve_time_sec?: number | null;
  violated_constraints?: string[];
  reason?: string | null;
}

export interface OptimizeResponse {
  dataset_scope: "custom_upload";
  n_skus: number;
  model_used: string;
  fallback_used: boolean;
  forecast_metadata: Fields;
  protection_days: number;
  solution_available: boolean;
  feasibility_status: string;
  is_zero_order_plan: boolean;
  actionable_export_allowed: boolean;
  diagnostics: {
    solver_status: string;
    independent_verification_passed: boolean;
    verification_errors: string[];
    violated_constraints: string[];
    reason: string | null;
    zero_procurement_explanation: string | null;
    infeasibility_class?: string | null;
    max_attainable_fill_rate_within_limits?: number | null;
    min_required_budget_for_requested_fill?: number | null;
    existing_stock_on_hand_plus_order?: number | null;
    capacity_excess_units?: number | null;
    moq_case_pack_notes?: string[] | null;
  };
  optimization: {
    methods: Record<string, OptimizeMethodRow>;
    unconstrained_reference?: Fields;
    tradeoff_curve?: {
      budget: number;
      expected_relevant_cost: number;
      expected_fill_rate?: number;
      spend?: number;
      is_feasible?: boolean;
    }[];
    [k: string]: unknown;
  };
  recommendations: OptimizeRecommendation[];
  effective_config: Fields;
  assumptions_disclosure: string;
  result_id: string;
}

export interface M5BenchmarkEnvelope<T = Fields> {
  dataset_scope: "m5_official_benchmark";
  read_only: true;
  artifact_source?: "local_full_artifact" | "bundled_aggregate_summary";
  computed_in_current_session?: boolean;
  correction_status?: string;
  data: T;
}
