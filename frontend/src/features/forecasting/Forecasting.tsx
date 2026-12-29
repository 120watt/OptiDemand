import { useCallback, useEffect, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import type { EChartsCoreOption } from "echarts/core";
import { Download, Play, FlaskConical, AlertTriangle } from "lucide-react";
import { api } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { useApp } from "../../app/AppContext";
import { useMedia } from "../../hooks/useMedia";
import { useCalculationSnapshot } from "../../hooks/useCalculationSnapshot";
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorState,
  Input,
  Select,
  Tabs,
} from "../../components/ui";
import { Facts, Load } from "../../components/feedback/Records";
import { DataTable } from "../../components/tables/DataTable";
import { EChartBox } from "../../components/charts/EChartBox";
import {
  ForecastComparisonChart,
  type IntervalStatusInfo,
} from "../../components/charts/ForecastComparisonChart";
import type { Intervals } from "../../components/charts/forecast";
import { saveFile } from "../../lib/csv";
import { formatNum, formatPct, friendlyModelName, plural } from "../../lib/format";
import type {
  BacktestResponse,
  ModelArtifactItem,
  TrainResponse,
} from "../../types/phase5b";

const STALE_MSG = "Inputs changed. Recalculate to update these results.";

const ALL_MODELS = [
  "last_value_naive",
  "seasonal_naive_7",
  "moving_average_28",
  "croston_sba",
  "tsb_intermittent",
  "seasonal_tsb_7",
  "lgbm_tweedie",
] as const;
type ModelKey = (typeof ALL_MODELS)[number];

const DEFAULT_SELECTED: ModelKey[] = [
  "seasonal_naive_7",
  "moving_average_28",
  "seasonal_tsb_7",
  "lgbm_tweedie",
];

function isAsyncJob(
  res: TrainResponse | { job_id: string; status: string },
): res is { job_id: string; status: string } {
  return "job_id" in res && typeof res.job_id === "string";
}

function MetricBarChart({
  title,
  unit,
  direction,
  labels,
  values,
  color,
  zeroLine = false,
}: {
  title: string;
  unit: string;
  direction: string;
  labels: string[];
  values: (number | null)[];
  color: string;
  zeroLine?: boolean;
}) {
  const isMobile = useMedia("(max-width: 639px)");
  const option: EChartsCoreOption = useMemo(
    () => ({
      grid: {
        left: isMobile ? 46 : 56,
        right: isMobile ? 12 : 20,
        top: 26,
        bottom: isMobile ? 54 : 62,
      },
      tooltip: { trigger: "axis", confine: true, renderMode: "richText" },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: {
          interval: 0,
          rotate: labels.length > 3 || isMobile ? 22 : 0,
          fontSize: isMobile ? 10 : 11,
          width: isMobile ? 76 : 110,
          overflow: "truncate",
        },
      },
      yAxis: {
        type: "value",
        name: unit,
        nameTextStyle: { fontSize: 11 },
        axisLabel: { fontSize: isMobile ? 10 : 11 },
      },
      series: [
        {
          name: `${title} (${unit})`,
          type: "bar",
          data: values.map((v) => (v == null ? null : +v.toFixed(4))),
          color,
          barMaxWidth: 42,
          ...(zeroLine
            ? {
                markLine: {
                  symbol: "none",
                  silent: true,
                  lineStyle: { type: "dashed", color: "#64748B" },
                  data: [{ yAxis: 0 }],
                },
              }
            : {}),
        },
      ],
    }),
    [labels, values, title, unit, color, zeroLine, isMobile],
  );
  return (
    <Card className="stack">
      <EChartBox
        title={title}
        option={option}
        height={isMobile ? 240 : 270}
        empty={!values.some((v) => v != null)}
      />
      <small>
        Unit: {unit} · {direction}
      </small>
    </Card>
  );
}

function latestByModel(items: ModelArtifactItem[]): ModelArtifactItem[] {
  const seen = new Map<string, ModelArtifactItem>();
  for (const m of items) {
    if (!seen.has(m.model_name)) seen.set(m.model_name, m);
  }
  return [...seen.values()].sort(
    (a, b) => (a.metrics?.rmse ?? Infinity) - (b.metrics?.rmse ?? Infinity),
  );
}

type BacktestSnapParams = {
  dataset: string;
  version: number | null;
  models: ModelKey[];
  horizon_days: number;
  n_folds: number;
};

type TrainSnapParams = {
  dataset: string;
  version: number | null;
  models: ModelKey[];
  horizon_days: number;
  validation_days: number;
  seed: number;
  num_boost_round: number;
};

export function Forecasting() {
  const { dataset, version, density, openJob } = useApp();
  const client = useQueryClient();
  const verNum = version ? Number(version) : undefined;
  const scopeKey = `${dataset}@${version || "latest"}`;

  const [selected, setSelected] = useState<ModelKey[]>(DEFAULT_SELECTED);
  const [horizonDays, setHorizonDays] = useState(14);
  const [validationDays, setValidationDays] = useState(14);
  const [boostRounds, setBoostRounds] = useState(80);
  const [seed, setSeed] = useState(42);
  const [nFolds, setNFolds] = useState(2);
  const [skuKey, setSkuKey] = useState("");
  const [chartHorizon, setChartHorizon] = useState(14);
  const [activeTab, setActiveTab] = useState("Compare Models");
  const [exportErr, setExportErr] = useState<string | null>(null);
  const [asyncPending, setAsyncPending] = useState(false);

  useEffect(() => {
    setSkuKey("");
  }, [scopeKey]);

  const modelsQuery = useQuery({
    queryKey: queryKeys.models(dataset, verNum),
    queryFn: ({ signal }) => api.models(dataset, verNum, signal),
    enabled: !!dataset,
  });

  const calibQuery = useQuery({
    queryKey: queryKeys.calibration(dataset, verNum),
    queryFn: ({ signal }) => api.calibration(dataset, verNum, signal),
    enabled: !!dataset,
  });

  const chosenSku = skuKey ? (JSON.parse(skuKey) as [string, string]) : null;
  const seriesQuery = useQuery({
    queryKey: queryKeys.series(dataset, {
      version: verNum,
      store_id: chosenSku?.[0],
      item_id: chosenSku?.[1],
      history_days: 90,
      horizon_days: 28,
      include_val_pred: true,
    }),
    queryFn: ({ signal }) =>
      api.series(
        dataset,
        {
          version: verNum,
          store_id: chosenSku?.[0],
          item_id: chosenSku?.[1],
          history_days: 90,
          horizon_days: 28,
          include_val_pred: true,
        },
        signal,
      ),
    enabled: !!dataset,
  });

  const targetSku = seriesQuery.data?.sku_meta;
  const latestModels = useMemo(
    () => latestByModel(modelsQuery.data ?? []),
    [modelsQuery.data],
  );
  const trainedModelNames = useMemo(
    () => latestModels.map((m) => m.model_name),
    [latestModels],
  );

  // Part 2: Align interval request to the active chart horizon, keep valid direct-day intervals even when tail is extrapolated, and report exact status per model.
  const forecastIntervalQuery = useQuery({
    queryKey: queryKeys.forecasts(dataset, {
      version: verNum,
      store_id: targetSku?.store_id,
      item_id: targetSku?.item_id,
      horizon_days: chartHorizon,
      models: trainedModelNames.join(","),
    }),
    queryFn: async ({ signal }) => {
      const intervals: Intervals = {};
      const status: Record<string, IntervalStatusInfo> = {};
      if (!targetSku || !trainedModelNames.length) {
        return { intervals, status };
      }
      await Promise.all(
        trainedModelNames.map(async (mname) => {
          try {
            const res = await api.forecasts(
              dataset,
              {
                version: verNum,
                model_name: mname,
                horizon_days: chartHorizon,
                store_id: targetSku.store_id,
                item_id: targetSku.item_id,
                limit: 1,
              },
              signal,
            );
            if (res.model_used !== mname) {
              status[mname] = {
                state: "fallback",
                message: `Forecast endpoint fell back to ${friendlyModelName(res.model_used)}; intervals withheld to avoid misattribution.`,
              };
              return;
            }
            const s0 = res.series[0];
            const directDays = res.directly_predicted_days;
            const futDates =
              seriesQuery.data?.future_predictions?.[mname]?.dates ?? [];
            const hasDirect =
              res.direct_horizon_intervals_available ??
              Boolean(
                s0?.p10 &&
                  s0?.p90 &&
                  s0.p10
                    .slice(0, directDays)
                    .some((v, idx) => v != null && s0.p90?.[idx] != null),
              );
            if (!hasDirect || !s0?.p10 || !s0?.p90 || directDays <= 0) {
              status[mname] = {
                state: "missing",
                message: `No calibrated residual intervals saved for ${friendlyModelName(mname)}.`,
              };
              return;
            }
            const byDate: Record<
              string,
              { p10: number | null; p90: number | null; extrapolated: boolean }
            > = {};
            let validCount = 0;
            futDates.slice(0, chartHorizon).forEach((dt, i) => {
              const isExtrap = i >= directDays;
              const lo = s0.p10?.[i] ?? null;
              const hi = s0.p90?.[i] ?? null;
              if (!isExtrap && lo != null && hi != null) validCount += 1;
              byDate[dt] = {
                p10: isExtrap ? null : lo,
                p90: isExtrap ? null : hi,
                extrapolated: isExtrap,
              };
            });
            if (validCount === 0) {
              status[mname] = {
                state: "missing",
                message: `No date-aligned direct-horizon intervals available for ${friendlyModelName(mname)}.`,
              };
              return;
            }
            intervals[mname] = byDate;
            status[mname] = {
              state: "ready",
              message:
                res.extrapolated_days > 0
                  ? `P10–P90 bands available for direct days 1–${res.directly_predicted_days} (${plural(res.extrapolated_days, "extrapolated tail day")} excluded).`
                  : `P10–P90 residual bands available for days 1–${validCount} (in-sample validation residuals).`,
            };
          } catch (err) {
            status[mname] = {
              state: "error",
              message: `Failed to load intervals for ${friendlyModelName(mname)}: ${err instanceof Error ? err.message : String(err)}`,
            };
          }
        }),
      );
      return { intervals, status };
    },
    enabled: !!dataset && !!targetSku && trainedModelNames.length > 0,
  });

  const intervalStatusMap = useMemo(() => {
    const out: Record<string, IntervalStatusInfo> = {};
    if (forecastIntervalQuery.isLoading) {
      for (const m of trainedModelNames) {
        out[m] = {
          state: "loading",
          message: `Loading P10–P90 intervals for ${chartHorizon}d horizon…`,
        };
      }
      return out;
    }
    return forecastIntervalQuery.data?.status ?? out;
  }, [
    forecastIntervalQuery.isLoading,
    forecastIntervalQuery.data,
    trainedModelNames,
    chartHorizon,
  ]);

  const trainParams: TrainSnapParams = useMemo(
    () => ({
      dataset,
      version: verNum ?? null,
      models: [...selected].sort(),
      horizon_days: horizonDays,
      validation_days: validationDays,
      seed,
      num_boost_round: boostRounds,
    }),
    [dataset, verNum, selected, horizonDays, validationDays, seed, boostRounds],
  );

  const runTrainSync = useCallback(
    async (p: TrainSnapParams, signal: AbortSignal) => {
      const res = await api.trainModels(
        p.dataset,
        {
          version: p.version,
          models: p.models,
          horizon_days: p.horizon_days,
          validation_days: p.validation_days,
          seed: p.seed,
          num_boost_round: p.num_boost_round,
          run_async: false,
          idempotency_key: null,
        },
        signal,
      );
      void client.invalidateQueries({ queryKey: ["datasets", p.dataset] });
      return res;
    },
    [client],
  );

  const trainSnap = useCalculationSnapshot<TrainSnapParams, TrainResponse>({
    scopeKey,
    currentParams: trainParams,
    runFn: runTrainSync,
  });

  const backtestParams: BacktestSnapParams = useMemo(() => {
    const btModels = selected.filter((m) => m !== "lgbm_tweedie");
    return {
      dataset,
      version: verNum ?? null,
      models: (btModels.length
        ? btModels
        : ["seasonal_naive_7", "moving_average_28"]
      ).slice().sort() as ModelKey[],
      horizon_days: horizonDays,
      n_folds: nFolds,
    };
  }, [dataset, verNum, selected, horizonDays, nFolds]);

  const runBacktest = useCallback(
    (p: BacktestSnapParams, signal: AbortSignal): Promise<BacktestResponse> =>
      api.backtest(
        p.dataset,
        {
          version: p.version,
          models: p.models,
          horizon_days: p.horizon_days,
          n_folds: p.n_folds,
        },
        signal,
      ),
    [],
  );

  const backtestSnap = useCalculationSnapshot<
    BacktestSnapParams,
    BacktestResponse
  >({
    scopeKey,
    currentParams: backtestParams,
    runFn: runBacktest,
  });

  const runTrainAsync = async () => {
    setAsyncPending(true);
    setExportErr(null);
    try {
      const res = await api.trainModels(dataset, {
        version: verNum ?? null,
        models: selected,
        horizon_days: horizonDays,
        validation_days: validationDays,
        seed,
        num_boost_round: boostRounds,
        run_async: true,
        idempotency_key: crypto.randomUUID(),
      });
      if (isAsyncJob(res)) {
        void client.invalidateQueries({ queryKey: ["jobs"] });
        openJob(res.job_id);
      }
    } catch (err) {
      setExportErr(err instanceof Error ? err.message : String(err));
    } finally {
      setAsyncPending(false);
    }
  };

  const handleExportTrain = async (fmt: "csv" | "json") => {
    if (!trainSnap.data?.result_id || trainSnap.isStale) return;
    setExportErr(null);
    try {
      saveFile(
        `forecast_${trainSnap.data.result_id}.${fmt}`,
        await api.exportResult(trainSnap.data.result_id, fmt),
      );
    } catch (err) {
      setExportErr(err instanceof Error ? err.message : String(err));
    }
  };

  if (!dataset) {
    return (
      <EmptyState title="Select a dataset to forecast">
        <p>
          Choose an uploaded dataset from the top bar, or import a dataset in{" "}
          <Link to="/datasets">Datasets</Link>. Official M5 benchmark results
          live separately under <Link to="/benchmarks">Benchmarks</Link>.
        </p>
      </EmptyState>
    );
  }

  const toggleModel = (m: ModelKey) => {
    setSelected((prev) =>
      prev.includes(m)
        ? prev.length > 1
          ? prev.filter((x) => x !== m)
          : prev
        : [...prev, m],
    );
  };

  const chartLabels = latestModels.map((m) => friendlyModelName(m.model_name));
  const bestRmseName = latestModels[0]?.model_name ?? null;
  const lastTrain = trainSnap.data;

  const leaderboardRows = latestModels.map((m) => ({
    model_name: m.model_name,
    display_name: friendlyModelName(m.model_name),
    train_rows: m.train_rows,
    rmse: m.metrics?.rmse ?? null,
    mae: m.metrics?.mae ?? null,
    wmape: m.metrics?.wmape != null ? m.metrics.wmape * 100 : null,
    bias: m.metrics?.bias ?? null,
    coverage: m.metrics?.calibration?.p10_p90_coverage ?? null,
    winkler80: m.metrics?.calibration?.winkler_score_80 ?? null,
    pinball90: m.metrics?.calibration?.pinball_p90 ?? null,
    is_best_rmse: m.model_name === bestRmseName,
  }));

  const tabs = [
    {
      label: "Compare Models",
      content: (
        <div className="stack">
          {lastTrain?.validation_days_note && (
            <div className="callout-info">
              <strong>Validation window adjusted:</strong>{" "}
              {lastTrain.validation_days_note}
            </div>
          )}
          {lastTrain && trainSnap.snapshot && (
            <Card
              className={`stack${trainSnap.isStale ? " result-stale" : ""}`}
            >
              {trainSnap.isStale && (
                <div className="callout-warn row wrap" role="status">
                  <AlertTriangle size={16} />
                  <strong>{STALE_MSG}</strong>
                </div>
              )}
              <div className="row spread wrap">
                <div className="row wrap">
                  <h2>Latest training run</h2>
                  {trainSnap.isStale && <Badge tone="warning">Outdated</Badge>}
                  {lastTrain.best_model_by_rmse && (
                    <Badge tone="positive">
                      Best RMSE:{" "}
                      {friendlyModelName(lastTrain.best_model_by_rmse)}
                    </Badge>
                  )}
                </div>
                <div className="row wrap">
                  <Button
                    disabled={trainSnap.isStale}
                    title={trainSnap.isStale ? STALE_MSG : undefined}
                    onClick={() => void handleExportTrain("csv")}
                  >
                    <Download /> Export CSV
                  </Button>
                  <Button
                    disabled={trainSnap.isStale}
                    title={trainSnap.isStale ? STALE_MSG : undefined}
                    onClick={() => void handleExportTrain("json")}
                  >
                    Export JSON
                  </Button>
                </div>
              </div>
              <small>
                Submitted run: {trainSnap.snapshot.horizon_days}d horizon ·{" "}
                {trainSnap.snapshot.validation_days}d validation ·{" "}
                {trainSnap.snapshot.num_boost_round} trees · seed{" "}
                {trainSnap.snapshot.seed}
              </small>
              <p>{lastTrain.ranking_note}</p>
              {lastTrain.model_results.some((r) => r.status !== "trained") && (
                <div className="callout-warn stack">
                  <strong>Skipped models (history/data safeguards)</strong>
                  {lastTrain.model_results
                    .filter((r) => r.status !== "trained")
                    .map((r) => (
                      <small key={r.model_name}>
                        <strong>{friendlyModelName(r.model_name)}:</strong>{" "}
                        {r.reason ?? r.status}
                      </small>
                    ))}
                </div>
              )}
            </Card>
          )}

          {latestModels.length > 0 ? (
            <>
              <div className="metrics-grid-2">
                <MetricBarChart
                  title="WMAPE"
                  unit="%"
                  direction="Lower is better"
                  labels={chartLabels}
                  values={latestModels.map((m) =>
                    m.metrics?.wmape != null ? m.metrics.wmape * 100 : null,
                  )}
                  color="#0F766E"
                />
                <MetricBarChart
                  title="RMSE"
                  unit="units"
                  direction="Lower is better"
                  labels={chartLabels}
                  values={latestModels.map((m) => m.metrics?.rmse ?? null)}
                  color="#1D4ED8"
                />
                <MetricBarChart
                  title="MAE"
                  unit="units"
                  direction="Lower is better"
                  labels={chartLabels}
                  values={latestModels.map((m) => m.metrics?.mae ?? null)}
                  color="#7C3AED"
                />
                <MetricBarChart
                  title="Forecast Bias"
                  unit="units"
                  direction="Closer to 0 is better (pred − actual)"
                  labels={chartLabels}
                  values={latestModels.map((m) => m.metrics?.bias ?? null)}
                  color="#B45309"
                  zeroLine
                />
              </div>
              <Card className="stack">
                <div className="row spread wrap">
                  <h2>Model evaluation leaderboard</h2>
                  <Badge tone="info">Custom upload · not M5</Badge>
                </div>
                <small>
                  Separate metric axes above avoid mixing percentages with unit
                  errors. Validation RMSE ranking may differ from lowest
                  inventory cost or WMAPE.
                </small>
                <DataTable
                  id="forecast-models"
                  density={density}
                  data={leaderboardRows}
                  columns={[
                    {
                      accessorKey: "display_name",
                      header: "Model",
                      size: 185,
                      cell: ({ row }) => (
                        <div className="row wrap">
                          <strong>{row.original.display_name}</strong>
                          {row.original.is_best_rmse && (
                            <Badge tone="positive">Best RMSE</Badge>
                          )}
                        </div>
                      ),
                    },
                    {
                      accessorKey: "train_rows",
                      header: "Train rows",
                      size: 92,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {row.original.train_rows.toLocaleString("en-US")}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "rmse",
                      header: "RMSE",
                      size: 80,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {formatNum(row.original.rmse, 3)}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "mae",
                      header: "MAE",
                      size: 80,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {formatNum(row.original.mae, 3)}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "wmape",
                      header: "WMAPE %",
                      size: 86,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {formatPct(row.original.wmape, 2)}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "bias",
                      header: "Bias",
                      size: 80,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {formatNum(row.original.bias, 3)}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "coverage",
                      header: "P10–P90 cov.",
                      size: 102,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {row.original.coverage != null
                            ? formatPct(row.original.coverage * 100, 1)
                            : "—"}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "winkler80",
                      header: "Winkler 80",
                      size: 92,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {formatNum(row.original.winkler80, 3)}
                        </span>
                      ),
                    },
                  ]}
                />
              </Card>
            </>
          ) : (
            <Load query={modelsQuery}>
              {() => (
                <EmptyState title="No models trained for this dataset version yet">
                  <p>
                    Select one or more models above and click{" "}
                    <strong>Train &amp; Evaluate</strong> (or{" "}
                    <strong>Run in Background</strong>).
                  </p>
                </EmptyState>
              )}
            </Load>
          )}
        </div>
      ),
    },
    {
      label: "SKU Forecast Chart",
      content: (
        <Load query={seriesQuery}>
          {(s) => {
            const choices = s.catalog_sample;
            const currentVal = JSON.stringify([
              s.sku_meta.store_id,
              s.sku_meta.item_id,
            ]);
            return (
              <div className="stack">
                <div className="row wrap spread">
                  <label htmlFor="fc-sku-select" style={{ minWidth: 240 }}>
                    Select Store–SKU series
                    <Select
                      id="fc-sku-select"
                      value={currentVal}
                      onChange={(e) => setSkuKey(e.target.value)}
                    >
                      {!choices.some(
                        (c) =>
                          c.store_id === s.sku_meta.store_id &&
                          c.item_id === s.sku_meta.item_id,
                      ) && (
                        <option value={currentVal}>
                          {s.sku_meta.store_id} · {s.sku_meta.item_id}
                        </option>
                      )}
                      {choices.map((c) => {
                        const val = JSON.stringify([c.store_id, c.item_id]);
                        return (
                          <option key={val} value={val}>
                            {c.store_id} · {c.item_id} ({c.category})
                          </option>
                        );
                      })}
                    </Select>
                  </label>
                  <small>
                    Missing calendar dates remain gapped. Intervals appear only
                    when calibrated for the selected model and direct horizon.
                  </small>
                </div>
                <ForecastComparisonChart
                  data={s}
                  intervals={forecastIntervalQuery.data?.intervals}
                  horizon={chartHorizon}
                  onHorizonChange={setChartHorizon}
                  intervalStatusByModel={intervalStatusMap}
                />
              </div>
            );
          }}
        </Load>
      ),
    },
    {
      label: "Backtest & Calibration",
      content: (
        <div className="stack">
          <Card
            className={`stack${backtestSnap.isStale ? " result-stale" : ""}`}
          >
            {backtestSnap.isStale && (
              <div className="callout-warn row wrap" role="status">
                <AlertTriangle size={16} />
                <strong>{STALE_MSG}</strong>
              </div>
            )}
            <div className="row spread wrap">
              <div>
                <h2>Rolling-origin baseline backtest</h2>
                <small>
                  Evaluates statistical baselines across chronological folds.
                  LightGBM Tweedie uses chronological evaluation in Train &amp;
                  Evaluate.
                </small>
              </div>
              <div className="row wrap">
                <label htmlFor="bt-folds">
                  Folds
                  <Select
                    id="bt-folds"
                    value={nFolds}
                    onChange={(e) => setNFolds(Number(e.target.value))}
                  >
                    {[1, 2, 3, 4].map((n) => (
                      <option key={n} value={n}>
                        {plural(n, "fold")}
                      </option>
                    ))}
                  </Select>
                </label>
                <Button
                  disabled={backtestSnap.isPending}
                  onClick={() => void backtestSnap.execute()}
                >
                  <FlaskConical />
                  {backtestSnap.isPending ? "Running…" : "Run Backtest"}
                </Button>
              </div>
            </div>
            {backtestSnap.error && (
              <ErrorState
                error={backtestSnap.error}
                retry={() => void backtestSnap.execute()}
              />
            )}
            {backtestSnap.data && backtestSnap.snapshot && (
              <div className="stack">
                <div className="row wrap">
                  <Badge tone={backtestSnap.isStale ? "warning" : "info"}>
                    {backtestSnap.isStale ? "Outdated snapshot" : "Current snapshot"}
                  </Badge>
                  <small>
                    Executed with {plural(backtestSnap.snapshot.n_folds, "fold")}{" "}
                    · {backtestSnap.snapshot.horizon_days}d horizon ·{" "}
                    {backtestSnap.snapshot.models.map(friendlyModelName).join(", ")}
                  </small>
                </div>
                <Facts
                  data={
                    (backtestSnap.data.summary ??
                      backtestSnap.data) as Record<string, unknown>
                  }
                />
              </div>
            )}
          </Card>
          <Card className="stack">
            <h2>Prediction interval calibration</h2>
            <small>
              In-sample empirical residual quantiles from the chronological
              validation window (diagnostic only — not out-of-sample conformal
              guarantees).
            </small>
            <Load query={calibQuery}>
              {(cal) =>
                cal.models.length ? (
                  <DataTable
                    id="forecast-calibration"
                    density={density}
                    data={cal.models.map((m) => ({
                      model: friendlyModelName(m.model_name),
                      coverage: m.calibration?.p10_p90_coverage ?? null,
                      width: m.calibration?.p10_p90_width ?? null,
                      winkler: m.calibration?.winkler_score_80 ?? null,
                      q10: m.calibration?.residual_quantiles?.q10 ?? null,
                      q50: m.calibration?.residual_quantiles?.q50 ?? null,
                      q90: m.calibration?.residual_quantiles?.q90 ?? null,
                      q95: m.calibration?.residual_quantiles?.q95 ?? null,
                    }))}
                    columns={[
                      { accessorKey: "model", header: "Model", size: 175 },
                      {
                        accessorKey: "coverage",
                        header: "P10–P90 cov.",
                        cell: ({ row }) =>
                          row.original.coverage != null
                            ? formatPct(row.original.coverage * 100, 1)
                            : "—",
                      },
                      {
                        accessorKey: "width",
                        header: "Mean width",
                        cell: ({ row }) => formatNum(row.original.width, 3),
                      },
                      {
                        accessorKey: "winkler",
                        header: "Winkler 80",
                        cell: ({ row }) => formatNum(row.original.winkler, 3),
                      },
                      {
                        accessorKey: "q10",
                        header: "q10",
                        cell: ({ row }) => formatNum(row.original.q10, 3),
                      },
                      {
                        accessorKey: "q50",
                        header: "q50",
                        cell: ({ row }) => formatNum(row.original.q50, 3),
                      },
                      {
                        accessorKey: "q90",
                        header: "q90",
                        cell: ({ row }) => formatNum(row.original.q90, 3),
                      },
                      {
                        accessorKey: "q95",
                        header: "q95",
                        cell: ({ row }) => formatNum(row.original.q95, 3),
                      },
                    ]}
                  />
                ) : (
                  <EmptyState title="No calibration diagnostics yet">
                    <p>Train a model to generate residual interval metrics.</p>
                  </EmptyState>
                )
              }
            </Load>
          </Card>
        </div>
      ),
    },
  ];

  return (
    <div className="stack">
      <Card className="stack">
        <div className="row spread wrap">
          <div>
            <h2>Forecasting workbench</h2>
            <small>
              Train &amp; compare statistical baselines and LightGBM Tweedie
              chronologically on the active uploaded dataset.
            </small>
          </div>
          <div className="row wrap">
            <Button
              variant="primary"
              disabled={trainSnap.isPending || asyncPending}
              onClick={() => void trainSnap.execute()}
            >
              <Play />
              {trainSnap.isPending ? "Training…" : "Train & Evaluate"}
            </Button>
            <Button
              disabled={trainSnap.isPending || asyncPending}
              onClick={() => void runTrainAsync()}
            >
              Run in Background
            </Button>
          </div>
        </div>

        <div className="row wrap">
          {ALL_MODELS.map((m) => (
            <label key={m} className="check-pill">
              <input
                type="checkbox"
                checked={selected.includes(m)}
                onChange={() => toggleModel(m)}
              />
              <span>{friendlyModelName(m)}</span>
            </label>
          ))}
        </div>

        <div className="form-grid">
          <label>
            Forecast horizon
            <span className="param-unit">Days (1–28)</span>
            <Input
              type="number"
              min={1}
              max={28}
              value={horizonDays}
              onChange={(e) =>
                setHorizonDays(Math.min(28, Math.max(1, Number(e.target.value))))
              }
            />
          </label>
          <label>
            Validation window
            <span className="param-unit">Days (7–56)</span>
            <Input
              type="number"
              min={7}
              max={56}
              value={validationDays}
              onChange={(e) =>
                setValidationDays(
                  Math.min(56, Math.max(7, Number(e.target.value))),
                )
              }
            />
          </label>
          <label>
            LightGBM rounds
            <span className="param-unit">Trees (10–500)</span>
            <Input
              type="number"
              min={10}
              max={500}
              value={boostRounds}
              onChange={(e) =>
                setBoostRounds(
                  Math.min(500, Math.max(10, Number(e.target.value))),
                )
              }
            />
          </label>
          <label>
            Random seed
            <span className="param-unit">Deterministic RNG</span>
            <Input
              type="number"
              min={0}
              value={seed}
              onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))}
            />
          </label>
        </div>

        {trainSnap.error && (
          <ErrorState
            error={trainSnap.error}
            retry={() => void trainSnap.execute()}
          />
        )}
        {exportErr && <p role="alert">{exportErr}</p>}
      </Card>

      <Tabs items={tabs} value={activeTab} onValueChange={setActiveTab} />
    </div>
  );
}
