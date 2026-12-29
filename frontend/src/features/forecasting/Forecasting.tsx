import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import type { EChartsCoreOption } from "echarts/core";
import { Download, Play, FlaskConical } from "lucide-react";
import { api } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { useApp } from "../../app/AppContext";
import { useMedia } from "../../hooks/useMedia";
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
import { ForecastComparisonChart } from "../../components/charts/ForecastComparisonChart";
import type { Intervals } from "../../components/charts/forecast";
import { saveFile } from "../../lib/csv";
import { formatNum, formatPct, friendlyModelName, plural } from "../../lib/format";
import type { ModelArtifactItem, TrainResponse } from "../../types/phase5b";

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

export function Forecasting() {
  const { dataset, version, density, openJob } = useApp();
  const client = useQueryClient();
  const verNum = version ? Number(version) : undefined;

  const [selected, setSelected] = useState<ModelKey[]>(DEFAULT_SELECTED);
  const [horizonDays, setHorizonDays] = useState(14);
  const [validationDays, setValidationDays] = useState(14);
  const [boostRounds, setBoostRounds] = useState(80);
  const [seed, setSeed] = useState(42);
  const [nFolds, setNFolds] = useState(2);
  const [skuKey, setSkuKey] = useState("");
  const [lastTrain, setLastTrain] = useState<TrainResponse | null>(null);
  const [activeTab, setActiveTab] = useState("Compare Models");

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

  // Pull strictly model-specific non-extrapolated intervals for the active SKU
  const forecastIntervalQuery = useQuery({
    queryKey: queryKeys.forecasts(dataset, {
      version: verNum,
      store_id: targetSku?.store_id,
      item_id: targetSku?.item_id,
      horizon_days: horizonDays,
      models: trainedModelNames.join(","),
    }),
    queryFn: async ({ signal }) => {
      if (!targetSku || !trainedModelNames.length) return {} as Intervals;
      const out: Intervals = {};
      await Promise.all(
        trainedModelNames.map(async (mname) => {
          const res = await api.forecasts(
            dataset,
            {
              version: verNum,
              model_name: mname,
              horizon_days: 28,
              store_id: targetSku.store_id,
              item_id: targetSku.item_id,
              limit: 1,
            },
            signal,
          );
          const s0 = res.series[0];
          if (!res.interval_calibration_applicable || !s0?.p10 || !s0?.p90) {
            return;
          }
          const byDate: Record<
            string,
            { p10: number | null; p90: number | null; extrapolated: boolean }
          > = {};
          const futDates =
            seriesQuery.data?.future_predictions?.[mname]?.dates ?? [];
          futDates.forEach((dt, i) => {
            byDate[dt] = {
              p10: s0.p10?.[i] ?? null,
              p90: s0.p90?.[i] ?? null,
              extrapolated: i >= res.directly_predicted_days,
            };
          });
          out[mname] = byDate;
        }),
      );
      return out;
    },
    enabled: !!dataset && !!targetSku && trainedModelNames.length > 0,
  });

  const trainMut = useMutation({
    mutationFn: (runAsync: boolean) =>
      api.trainModels(dataset, {
        version: verNum ?? null,
        models: selected,
        horizon_days: horizonDays,
        validation_days: validationDays,
        seed,
        num_boost_round: boostRounds,
        run_async: runAsync,
        idempotency_key: runAsync ? crypto.randomUUID() : null,
      }),
    onSuccess: (res, runAsync) => {
      if (runAsync && "job_id" in (res as unknown as Record<string, unknown>)) {
        const jid = String((res as unknown as Record<string, unknown>).job_id);
        void client.invalidateQueries({ queryKey: ["jobs"] });
        openJob(jid);
        return;
      }
      setLastTrain(res);
      void client.invalidateQueries({ queryKey: ["datasets", dataset] });
    },
  });

  const backtestMut = useMutation({
    mutationFn: () => {
      const btModels = selected.filter((m) => m !== "lgbm_tweedie");
      return api.backtest(dataset, {
        version: verNum ?? null,
        models: btModels.length ? btModels : ["seasonal_naive_7", "moving_average_28"],
        horizon_days: horizonDays,
        n_folds: nFolds,
      });
    },
  });

  const exportMut = useMutation({
    mutationFn: async (fmt: "csv" | "json") => {
      if (!lastTrain?.result_id) return;
      saveFile(
        `forecast_${lastTrain.result_id}.${fmt}`,
        await api.exportResult(lastTrain.result_id, fmt),
      );
    },
  });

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
          {lastTrain && (
            <Card className="stack">
              <div className="row spread wrap">
                <div className="row wrap">
                  <h2>Latest training run</h2>
                  {lastTrain.best_model_by_rmse && (
                    <Badge tone="positive">
                      Best RMSE:{" "}
                      {friendlyModelName(lastTrain.best_model_by_rmse)}
                    </Badge>
                  )}
                </div>
                <div className="row wrap">
                  <Button
                    disabled={exportMut.isPending}
                    onClick={() => exportMut.mutate("csv")}
                  >
                    <Download /> Export CSV
                  </Button>
                  <Button
                    disabled={exportMut.isPending}
                    onClick={() => exportMut.mutate("json")}
                  >
                    Export JSON
                  </Button>
                </div>
              </div>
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
                          {row.original.train_rows.toLocaleString()}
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
                  <label style={{ minWidth: 240 }}>
                    Select Store–SKU series
                    <Select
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
                  intervals={forecastIntervalQuery.data}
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
          <Card className="stack">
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
                <label>
                  Folds
                  <Select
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
                  disabled={backtestMut.isPending}
                  onClick={() => backtestMut.mutate()}
                >
                  <FlaskConical />
                  {backtestMut.isPending ? "Running…" : "Run Backtest"}
                </Button>
              </div>
            </div>
            {backtestMut.error && (
              <ErrorState
                error={backtestMut.error}
                retry={() => backtestMut.mutate()}
              />
            )}
            {backtestMut.data && (
              <Facts
                data={
                  (backtestMut.data.summary ??
                    backtestMut.data) as Record<string, unknown>
                }
              />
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
              disabled={trainMut.isPending}
              onClick={() => trainMut.mutate(false)}
            >
              <Play />
              {trainMut.isPending ? "Training…" : "Train & Evaluate"}
            </Button>
            <Button
              disabled={trainMut.isPending}
              onClick={() => trainMut.mutate(true)}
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

        {trainMut.error && (
          <ErrorState
            error={trainMut.error}
            retry={() => trainMut.mutate(false)}
          />
        )}
      </Card>

      <Tabs items={tabs} value={activeTab} onValueChange={setActiveTab} />
    </div>
  );
}
