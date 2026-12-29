import type { ForecastsResponse } from "../../types/phase5b";
import type { SkuSeries } from "../../types/series";
import type { Intervals } from "./forecast";
import type { IntervalStatusInfo } from "./ForecastComparisonChart";
import { friendlyModelName, plural } from "../../lib/format";

function formatDayRanges(dayNumbers: number[]): string {
  if (!dayNumbers.length) return "";
  const sorted = [...new Set(dayNumbers)].sort((a, b) => a - b);
  const ranges: string[] = [];
  let start = sorted[0];
  let end = sorted[0];
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i] === end + 1) {
      end = sorted[i];
    } else {
      ranges.push(start === end ? `${start}` : `${start}–${end}`);
      start = sorted[i];
      end = sorted[i];
    }
  }
  ranges.push(start === end ? `${start}` : `${start}–${end}`);
  return ranges.join(", ");
}

/**
 * Strictly validate identity, version, origin, and explicit date alignment before
 * combining `/forecasts` residual intervals with `/series` predictions.
 * Never joins arrays blindly by positional index.
 */
export function alignForecastIntervals(
  res: ForecastsResponse,
  expected: {
    datasetId: string;
    datasetVersion?: number;
    modelName: string;
    storeId: string;
    itemId: string;
    series: SkuSeries;
    chartHorizon: number;
  },
): {
  aligned: Intervals[string] | null;
  status: IntervalStatusInfo;
} {
  const mLabel = friendlyModelName(expected.modelName);

  if (res.dataset_id !== expected.datasetId) {
    return {
      aligned: null,
      status: {
        state: "error",
        message: `Interval response dataset mismatch (${res.dataset_id} ≠ ${expected.datasetId}); intervals withheld.`,
      },
    };
  }
  if (
    expected.datasetVersion !== undefined &&
    res.dataset_version !== expected.datasetVersion
  ) {
    return {
      aligned: null,
      status: {
        state: "error",
        message: `Interval response version mismatch (v${res.dataset_version} ≠ v${expected.datasetVersion}); intervals withheld.`,
      },
    };
  }
  if (res.model_used !== expected.modelName) {
    return {
      aligned: null,
      status: {
        state: "fallback",
        message: `Forecast endpoint fell back to ${friendlyModelName(res.model_used)}; intervals withheld to avoid misattribution.`,
      },
    };
  }
  const s0 = res.series.find(
    (s) => s.store_id === expected.storeId && s.item_id === expected.itemId,
  );
  if (!s0) {
    return {
      aligned: null,
      status: {
        state: "error",
        message: `Interval response did not match ${expected.storeId} · ${expected.itemId}; intervals withheld.`,
      },
    };
  }

  const predObj = expected.series.future_predictions?.[expected.modelName];
  if (
    predObj?.model_artifact_id &&
    res.model_artifact_id &&
    predObj.model_artifact_id !== res.model_artifact_id
  ) {
    return {
      aligned: null,
      status: {
        state: "error",
        message: `Artifact mismatch for ${mLabel} (${res.model_artifact_id} ≠ ${predObj.model_artifact_id}); intervals withheld to prevent mixing retrained runs.`,
      },
    };
  }
  if (
    predObj?.origin_date &&
    res.forecast_origin_date &&
    predObj.origin_date !== res.forecast_origin_date
  ) {
    return {
      aligned: null,
      status: {
        state: "error",
        message: `Forecast origin mismatch for ${mLabel} (${res.forecast_origin_date} ≠ ${predObj.origin_date}); intervals withheld.`,
      },
    };
  }

  const directDays = res.directly_predicted_days;
  const hasDirect =
    res.direct_horizon_intervals_available ??
    Boolean(
      s0.p10 &&
        s0.p90 &&
        s0.p10
          .slice(0, directDays)
          .some((v, idx) => v != null && s0.p90?.[idx] != null),
    );
  if (!hasDirect || !s0.p10 || !s0.p90 || directDays <= 0) {
    return {
      aligned: null,
      status: {
        state: "missing",
        message: `No calibrated residual intervals saved for ${mLabel}.`,
      },
    };
  }

  const futDates = predObj?.dates ?? [];
  const resDates = res.dates;
  if (
    !resDates ||
    resDates.length !== s0.p10.length ||
    resDates.length !== s0.p90.length
  ) {
    return {
      aligned: null,
      status: {
        state: "error",
        message: `Interval date array missing or length mismatch for ${mLabel}; intervals withheld.`,
      },
    };
  }

  const futSet = new Set(futDates.slice(0, expected.chartHorizon));
  const byDate: Intervals[string] = {};
  const validDayNumbers: number[] = [];
  let rejectedMalformed = 0;

  for (let i = 0; i < resDates.length; i++) {
    const dt = resDates[i];
    if (!futSet.has(dt)) continue;
    const isExtrap = i >= directDays;
    if (isExtrap) {
      byDate[dt] = { p10: null, p90: null, extrapolated: true };
      continue;
    }
    const lo = s0.p10[i];
    const hi = s0.p90[i];
    if (lo === null || lo === undefined || hi === null || hi === undefined) {
      byDate[dt] = { p10: null, p90: null, extrapolated: false };
      continue;
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi < lo) {
      rejectedMalformed += 1;
      byDate[dt] = { p10: null, p90: null, extrapolated: false };
      continue;
    }
    byDate[dt] = { p10: lo, p90: hi, extrapolated: false };
    validDayNumbers.push(i + 1);
  }

  if (validDayNumbers.length === 0) {
    return {
      aligned: null,
      status: {
        state: rejectedMalformed > 0 ? "error" : "missing",
        message:
          rejectedMalformed > 0
            ? `Rejected ${plural(rejectedMalformed, "malformed or reversed interval bound")} for ${mLabel}.`
            : `No date-aligned direct-horizon intervals available for ${mLabel}.`,
      },
    };
  }

  const isConsecutive =
    validDayNumbers.length ===
    validDayNumbers[validDayNumbers.length - 1] - validDayNumbers[0] + 1;
  const spanLabel = isConsecutive
    ? `direct days ${validDayNumbers[0]}–${validDayNumbers[validDayNumbers.length - 1]}`
    : `${plural(validDayNumbers.length, "nonconsecutive direct day")} (${formatDayRanges(validDayNumbers)})`;
  const malNote =
    rejectedMalformed > 0
      ? `; ${plural(rejectedMalformed, "malformed bound")} skipped`
      : "";
  const extrapNote =
    res.extrapolated_days > 0
      ? ` (${plural(res.extrapolated_days, "extrapolated tail day")} excluded${malNote}).`
      : ` (in-sample validation residuals${malNote}).`;

  return {
    aligned: byDate,
    status: {
      state: "ready",
      message: `P10–P90 bands available for ${spanLabel}${extrapNote}`,
    },
  };
}
