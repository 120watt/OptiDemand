import type { EChartsOption, LineSeriesOption } from "echarts";
import type { SkuSeries, Points } from "../../types/series";
import { forecastMetrics } from "./metrics";
type Style = [string, string, string, "solid" | "dashed" | "dotted" | number[]];
const styles: Record<string, Style> = {
  actual: ["Actual", "#172B4D", "#E6EDF7", "solid"],
  xgb_tweedie: ["XGBoost", "#0F766E", "#2DD4BF", "solid"],
  lgbm_tweedie: ["LightGBM", "#0369A1", "#38BDF8", "solid"],
  seasonal_naive_7: ["Seasonal Naive", "#B45309", "#F59E0B", "dashed"],
  moving_average_28: ["Moving Average", "#7C3AED", "#A78BFA", [8, 4, 2, 4]],
  tsb_intermittent: ["TSB", "#2563EB", "#60A5FA", "dotted"],
  last_value_naive: ["Last value", "#0369A1", "#7DD3FC", [6, 3]],
  croston_sba: ["Croston SBA", "#9F1239", "#FDA4AF", [3, 4]],
  seasonal_tsb_7: ["Seasonal TSB", "#BE185D", "#F9A8D4", [4, 3, 4, 6]],
};
function style(model: string): Style {
  return styles[model] ?? [model, "#475569", "#B6C5D8", "solid"];
}
export const modelName = (model: string) => style(model)[0];
export type Intervals = Record<
  string,
  Record<
    string,
    { p10: number | null; p90: number | null; extrapolated: boolean }
  >
>;
function values(points: Points) {
  return points.map((v) => v ?? "-");
}
function line(model: string, data: Points, dark: boolean): LineSeriesOption {
  const [name, light, night, type] = style(model),
    color = dark ? night : light;
  return {
    type: "line",
    name,
    data: values(data),
    connectNulls: false,
    showSymbol: false,
    symbolSize: 5,
    itemStyle: { color },
    lineStyle: { color, type, width: 2.4 },
  };
}
export function forecastView(
  data: SkuSeries,
  models: string[],
  history: number,
  horizon: number,
  dark: boolean,
  band: boolean,
  intervals?: Intervals,
) {
  const dates = data.dates.slice(-history),
    actual = data.actual.slice(-history);
  const future = [
    ...new Set(
      models.flatMap((m) => [
        ...(data.future_predictions[m]?.dates ?? []),
        ...(data.future_predictions[m]?.extension?.dates ?? []),
      ]),
    ),
  ]
    .sort()
    .slice(0, horizon);
  const axis = [...dates, ...future];
  const origin = dates.at(-1);
  const observed = line("actual", actual, dark);
  const lines: LineSeriesOption[] = [observed];
  if (origin && future.length) {
    observed.markLine = {
      silent: true,
      symbol: "none",
      label: { show: false },
      lineStyle: { type: "dashed", color: dark ? "#8FA3BF" : "#64748B" },
      data: [{ xAxis: origin }],
    };
    observed.markArea = {
      silent: true,
      itemStyle: {
        color: dark ? "rgba(45,212,191,.08)" : "rgba(15,118,110,.06)",
      },
      data: [[{ xAxis: origin }, { xAxis: future[future.length - 1] }]],
    };
  }
  const columns: Points[] = [actual];
  const metrics = models.map((model) => {
    const val =
      data.val_predictions[model]?.values.slice(-history) ??
      dates.map(() => null);
    const pred = data.future_predictions[model];
    const ext = pred?.extension ?? null;
    const directAhead = future.map((date) => {
      const idx = pred?.dates.indexOf(date) ?? -1;
      return idx >= 0 ? (pred?.values[idx] ?? null) : null;
    });
    const extAhead = future.map((date) => {
      const idx = ext?.dates.indexOf(date) ?? -1;
      return idx >= 0 ? (ext?.values[idx] ?? null) : null;
    });
    const ahead = future.map((_, i) => directAhead[i] ?? extAhead[i] ?? null);
    columns.push([...val, ...ahead]);
    // Validation and forward forecasts have different origins. Do not join them.
    lines.push(line(model, val, dark));
    if (pred) {
      const padding = dates.map(() => null);
      const direct = directAhead.map((v, i) =>
        i < pred.trained_horizon_days ? v : null,
      );
      lines.push(line(model, [...padding, ...direct], dark));
      const hasLegacyTail =
        directAhead.length > pred.trained_horizon_days &&
        directAhead.slice(pred.trained_horizon_days).some((v) => v !== null);
      const hasSeparateExt = extAhead.some((v) => v !== null);
      if (hasSeparateExt) {
        // Connect last direct point to first extension point visually using a dashed uncalibrated tail.
        const lastDirectIdx = directAhead.reduce(
          (acc, v, idx) => (v !== null ? idx : acc),
          -1,
        );
        const tailVals = extAhead.map((v, idx) =>
          idx === lastDirectIdx ? directAhead[idx] : v,
        );
        const tail = line(model, [...padding, ...tailVals], dark);
        tail.name = `${modelName(model)} (extended)`;
        tail.lineStyle = { ...tail.lineStyle, type: "dashed", opacity: 0.78 };
        lines.push(tail);
      } else if (hasLegacyTail) {
        const tail = line(
          model,
          [
            ...padding,
            ...directAhead.map((v, i) =>
              i >= pred.trained_horizon_days - 1 ? v : null,
            ),
          ],
          dark,
        );
        tail.lineStyle = { ...tail.lineStyle, type: "dashed" };
        lines.push(tail);
      }
    }
    return {
      model,
      ...forecastMetrics(actual, val),
      available: ahead.filter((v) => v !== null).length,
    };
  });
  const primary = models[0];
  const pred = data.future_predictions[primary];
  const bounds = future.map((date, i) => {
    const b = intervals?.[primary]?.[date];
    if (
      !b ||
      b.extrapolated !== false ||
      !pred ||
      i >= pred.trained_horizon_days ||
      columns[1][dates.length + i] == null ||
      b.p10 == null ||
      b.p90 == null ||
      !Number.isFinite(b.p10) ||
      !Number.isFinite(b.p90) ||
      b.p90 < b.p10
    )
      return null;
    return { p10: b.p10, p90: b.p90 };
  });
  const canBand = bounds.some(Boolean);
  if (canBand && band) {
    const padding = dates.map(() => null);
    const layers = [
      bounds.map((b) => b?.p10 ?? null),
      bounds.map((b) => (b ? b.p90 - b.p10 : null)),
    ];
    for (const [index, points] of layers.entries()) {
      lines.push({
        type: "line",
        stack: "interval",
        stackStrategy: "all",
        data: values([...padding, ...points]),
        silent: true,
        connectNulls: false,
        showSymbol: false,
        lineStyle: { opacity: 0 },
        tooltip: { show: false },
        areaStyle: {
          color: style(primary)[dark ? 2 : 1],
          opacity: index === 1 ? 0.13 : 0,
        },
      });
    }
  }
  const option: EChartsOption = {
    grid: { left: 54, right: 22, top: 28, bottom: 48 },
    tooltip: { trigger: "axis", renderMode: "richText" },
    xAxis: {
      type: "category",
      boundaryGap: false,
      data: axis,
      axisLabel: { formatter: (s: string) => s.slice(5) },
    },
    yAxis: {
      type: "value",
      splitLine: { lineStyle: { color: dark ? "#2D3D59" : "#DFE5EB" } },
    },
    series: lines,
  };
  const intervalHeaders = canBand
    ? [`${modelName(primary)} P10`, `${modelName(primary)} P90`]
    : [];
  const intervalCols: Points[] = canBand
    ? [
        [...dates.map(() => null), ...bounds.map((b) => b?.p10 ?? null)],
        [...dates.map(() => null), ...bounds.map((b) => b?.p90 ?? null)],
      ]
    : [];
  return {
    option,
    metrics,
    canBand,
    legend: ["actual", ...models].map((m) => ({
      name: modelName(m),
      color: style(m)[dark ? 2 : 1],
      dash: style(m)[3],
    })),
    rows: [
      ["Date", "Actual", ...models.map(modelName), ...intervalHeaders],
      ...axis.map((date, i) => [
        date,
        ...columns.map((c) => c[i] ?? null),
        ...intervalCols.map((c) => c[i] ?? null),
      ]),
    ],
  };
}
