export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) {
    return "Not reported";
  }
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb % 1 === 0 ? kb.toFixed(0) : kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb % 1 === 0 ? mb.toFixed(0) : mb.toFixed(1)} MB`;
  const gb = mb / 1024;
  return `${gb.toFixed(2)} GB`;
}

export function plural(
  count: number,
  singular: string,
  pluralForm = singular + "s",
): string {
  return `${count.toLocaleString()} ${Math.abs(count) === 1 ? singular : pluralForm}`;
}

export function formatNum(
  value: number | null | undefined,
  decimals = 2,
): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return value.toLocaleString(undefined, {
    minimumFractionDigits: 0,
    maximumFractionDigits: decimals,
  });
}

export function formatUsd(
  value: number | null | undefined,
  decimals = 2,
): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return value.toLocaleString(undefined, {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function formatPct(
  value: number | null | undefined,
  decimals = 2,
): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return `${value.toFixed(decimals)}%`;
}

const MODEL_LABELS: Record<string, string> = {
  last_value_naive: "Last-Value Naive",
  seasonal_naive_7: "Seasonal Naive (7d)",
  moving_average_28: "Moving Average (28d)",
  moving_average_28_causal: "Moving Average (28d, causal)",
  croston_sba: "Croston / SBA",
  tsb_intermittent: "TSB Intermittent",
  seasonal_tsb_7: "Seasonal TSB (7d)",
  xgb_tweedie: "XGBoost (Tweedie p=1.2)",
  xgb_tweedie_oof_val: "XGBoost (Tweedie, OOF validation)",
  lgbm_tweedie: "LightGBM (Tweedie p=1.2)",
  lgbm_tweedie_oof_val: "LightGBM (Tweedie, OOF validation)",
  lgbm_forecast_driven: "LightGBM Forecast-Driven (R,S)",
  lgbm_uncertainty_aware: "LightGBM Uncertainty-Aware",
  ss_policy: "Periodic (R,s,S) Policy",
  snaive7: "Seasonal Naive (7d)",
  ma28: "Moving Average (28d)",
  stsb7: "Seasonal TSB (7d)",
  tsb: "TSB Intermittent",
  lgbm: "LightGBM (Tweedie p=1.2)",
};

export function friendlyModelName(raw: string | null | undefined): string {
  if (!raw) return "Not selected";
  return Object.hasOwn(MODEL_LABELS, raw)
    ? MODEL_LABELS[raw]
    : raw.replaceAll("_", " ");
}

const LIMIT_LABELS: Record<string, (v: unknown) => [string, string]> = {
  max_upload_bytes: (v) => ["Max upload size", formatBytes(Number(v))],
  max_uncompressed_parquet_bytes: (v) => [
    "Max uncompressed Parquet",
    formatBytes(Number(v)),
  ],
  max_csv_rows: (v) => ["Max rows", Number(v).toLocaleString("en-US")],
  max_columns: (v) => ["Max columns", Number(v).toLocaleString("en-US")],
  allowed_formats: (v) => [
    "Allowed formats",
    Array.isArray(v) ? v.map((x) => String(x).toUpperCase()).join(", ") : String(v),
  ],
};

export function formatUploadLimits(
  raw: Record<string, unknown>,
): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw)) {
    if (Object.hasOwn(LIMIT_LABELS, k)) {
      const [label, val] = LIMIT_LABELS[k](v);
      out[label] = v === 0 ? "No fixed cap" : val;
    } else if (k.endsWith("_bytes") && typeof v === "number") {
      out[k.replace(/_bytes$/, "").replaceAll("_", " ")] = v === 0 ? "No fixed cap" : formatBytes(v);
    } else {
      out[k.replaceAll("_", " ")] = Array.isArray(v)
        ? v.join(", ")
        : String(v ?? "Not reported");
    }
  }
  return out;
}
