export type Points = (number | null)[];
export interface PredictionExtension {
  dates: string[];
  values: Points;
  method: string;
  calibrated: false;
}
export interface ArtifactIdentityFields {
  model_name?: string;
  model_artifact_id?: string | null;
  experiment_id?: string | null;
  artifact_sha256?: string | null;
  manifest_sha256?: string | null;
  trained_horizon_days?: number | null;
  validation_days?: number | null;
}
export interface FuturePrediction extends ArtifactIdentityFields {
  origin_date?: string | null;
  dates: string[];
  values: Points;
  trained_horizon_days: number;
  requested_horizon_days?: number;
  returned_days?: number;
  truncated_days?: number;
  extrapolated_days: number;
  extension?: PredictionExtension | null;
}
export interface SkuSeries {
  dataset_id: string;
  dataset_version: number;
  sku_meta: {
    store_id: string;
    item_id: string;
    category: string;
    region: string;
    obs_count: number;
    total_quantity: number;
  };
  dates: string[];
  actual: Points;
  missing_dates_represented_as_null: true;
  available_models: string[];
  val_predictions: Record<
    string,
    ArtifactIdentityFields & {
      origin_date: string | null;
      eval_start_date: string | null;
      eval_end_date: string | null;
      values: Points;
    }
  >;
  future_predictions: Record<string, FuturePrediction>;
  catalog_sample: { store_id: string; item_id: string; category: string }[];
}
