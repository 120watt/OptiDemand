export type Points = (number | null)[];
export interface FuturePrediction {
  origin_date?: string | null;
  dates: string[];
  values: Points;
  trained_horizon_days: number;
  requested_horizon_days?: number;
  returned_days?: number;
  truncated_days?: number;
  extrapolated_days: number;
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
    {
      origin_date: string | null;
      eval_start_date: string | null;
      eval_end_date: string | null;
      values: Points;
    }
  >;
  future_predictions: Record<string, FuturePrediction>;
  catalog_sample: { store_id: string; item_id: string; category: string }[];
}
