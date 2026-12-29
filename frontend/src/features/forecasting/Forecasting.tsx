import { useCallback, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import type { EChartsCoreOption } from "echarts/core";
import { Download, Play, FlaskConical, AlertTriangle } from "lucide-react";
import { api } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { useApp } from "../../app/AppContext";
import { useMedia } from "../../hooks/useMedia";
import { useUrlSkuContext } from "../../hooks/useUrlSkuContext";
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
import { SkuPicker } from "../../components/ui/SkuPicker";
import {
  ForecastComparisonChart,
  type IntervalStatusInfo,
} from "../../components/charts/ForecastComparisonChart";
import type { Intervals } from "../../components/charts/forecast";
import { alignForecastIntervals } from "../../components/charts/alignIntervals";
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
  "xgb_tweedie",
  "lgbm_tweedie",
] as const;
type ModelKey = (typeof ALL_MODELS)[number];

const DEFAULT_SELECTED: ModelKey[] = [
  "seasonal_naive_7",
  "moving_average_28",
  "seasonal_tsb_7",
  "xgb_tweedie",
  ...(import.meta.env.VITE_DUAL_BOOST === "true" ? (["lgbm_tweedie"] as const) : []),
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

  const {
    skuChoice,
    urlModel,
    partialUrlSku,
    setSkuInUrl,
    buildWorkspaceHref,
  } = useUrlSkuContext(dataset, version);
  const [selected, setSelected] = useState<ModelKey[]>(DEFAULT_SELECTED);
  const [horizonDays, setHorizonDays] = useState(14);
  const [validationDays, setValidationDays] = useState(14);
  const [boostRounds, setBoostRounds] = useState(80);
  const [seed, setSeed] = useState(42);
  const [nFolds, setNFolds] = useState(2);
  const [chartHorizon, setChartHorizon] = useState(14);
  const [includeExtension, setIncludeExtension] = useState(false);
  const [baselineModel, setBaselineModel] = useState("seasonal_naive_7");
  const [search] = useSearchParams();
  const [activeTab, setActiveTab] = useState("SKU Forecast");
  const [exportErr, setExportErr] = useState<string | null>(null);
  const [asyncPending, setAsyncPending] = useState(false);
  const [userChoseTabScope, setUserChoseTabScope] = useState<string | null>(null);
  const userChoseTab = userChoseTabScope === scopeKey;
  const setUserChoseTab = (chosen: boolean) =>
    setUserChoseTabScope(chosen ? scopeKey : null);

  const setSkuAndUrl = setSkuInUrl;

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

  const chosenSku = skuChoice
    ? ([skuChoice.store_id, skuChoice.item_id] as [string, string])
    : null;
  const seriesQuery = useQuery({
    queryKey: queryKeys.series(dataset, {
      version: verNum,
      store_id: chosenSku?.[0],
      item_id: chosenSku?.[1],
      history_days: 90,
      horizon_days: 28,
      include_val_pred: true,
      include_extension: includeExtension,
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
          include_extension: includeExtension,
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

  const trainedModelKey = useMemo(
    () =>
      latestModels
        .map((m) => `${m.model_name}:${m.id}:${m.artifact_sha256.slice(0, 8)}`)
        .join("|"),
    [latestModels],
  );

  // Part 2 / 5B.2: Strict identity, version, origin & date-aligned interval binding.
  const forecastIntervalQuery = useQuery({
    queryKey: queryKeys.forecasts(dataset, {
      version: verNum,
      store_id: targetSku?.store_id,
      item_id: targetSku?.item_id,
      horizon_days: chartHorizon,
      models: trainedModelKey,
    }),
    queryFn: async ({ signal }) => {
      const intervals: Intervals = {};
      const status: Record<string, IntervalStatusInfo> = {};
      if (!targetSku || !trainedModelNames.length || !seriesQuery.data) {
        return { intervals, status };
      }
      await Promise.all(
        trainedModelNames.map(async (mname) => {
          try {
            const pinnedArtifactId =
              seriesQuery.data?.future_predictions?.[mname]?.model_artifact_id ??
              latestModels.find((m) => m.model_name === mname)?.model_artifact_id ??
              latestModels.find((m) => m.model_name === mname)?.id ??
              undefined;
            const res = await api.forecasts(
              dataset,
              {
                version: verNum,
                model_name: mname,
                model_artifact_id: pinnedArtifactId,
                horizon_days: chartHorizon,
                store_id: targetSku.store_id,
                item_id: targetSku.item_id,
                limit: 1,
              },
              signal,
            );
            const checked = alignForecastIntervals(res, {
              datasetId: dataset,
              datasetVersion: verNum,
              modelName: mname,
              storeId: targetSku.store_id,
              itemId: targetSku.item_id,
              series: seriesQuery.data,
              chartHorizon,
            });
            status[mname] = checked.status;
            if (checked.aligned) intervals[mname] = checked.aligned;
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
    enabled:
      !!dataset && !!targetSku && !!seriesQuery.data && trainedModelNames.length > 0,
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
    const btModels = selected.filter(
      (m) => m !== "xgb_tweedie" && m !== "lgbm_tweedie",
    );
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

  const [choice, setChoice] = useState({scope: "", model: ""});
  const preferred = choice.scope === scopeKey ? choice.model : urlModel;
  const boosters = latestModels.filter(m => ["xgb_tweedie", "lgbm_tweedie"].includes(m.model_name));
  const explanation = boosters.find(m => m.model_name === preferred)
    ?? boosters.find(m => m.model_name === "xgb_tweedie") ?? boosters[0];
  const explainId = explanation?.model_artifact_id ?? explanation?.id;
  const chooseModel = (model: string) => setChoice({scope: scopeKey, model});
  const showShap = !userChoseTab && search.get("tab") === "shap";
  const explainQuery = useQuery({
    queryKey: queryKeys.explain(dataset, {
      model_artifact_id: explainId,
      version: verNum,
      store_id: targetSku?.store_id,
      item_id: targetSku?.item_id,
      horizon_step: 1,
    }),
    queryFn: ({ signal }) =>
      api.explain(
        dataset,
        {
          model_artifact_id: explainId,
          version: verNum,
          store_id: targetSku?.store_id,
          item_id: targetSku?.item_id,
          horizon_step: 1,
        },
        signal,
      ),
    enabled:
      !!dataset &&
      !!explainId && !!targetSku &&
      (showShap || (userChoseTab && activeTab === "SHAP Explainability")),
  });

  const bestWmapeModel = useMemo(() => {
    const withW = latestModels.filter((m) => m.metrics?.wmape != null);
    if (!withW.length) return null;
    return withW.reduce((best, cur) =>
      (cur.metrics?.wmape ?? Infinity) < (best.metrics?.wmape ?? Infinity)
        ? cur
        : best,
    );
  }, [latestModels]);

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
  const effectiveTab = userChoseTab
    ? activeTab
    : showShap ? "SHAP Explainability"
    : modelsQuery.isSuccess && latestModels.length === 0
      ? "Training & Configuration"
      : "SKU Forecast";
  const lastTrain = trainSnap.data;

  const baseRow = latestModels.find((m) => m.model_name === baselineModel);
  const baseRmse = baseRow?.metrics?.rmse ?? null;
  const leaderboardRows = latestModels.map((m) => {
    const rmse = m.metrics?.rmse ?? null;
    const deltaPct =
      rmse != null && baseRmse != null && baseRmse > 0
        ? ((rmse - baseRmse) / baseRmse) * 100
        : null;
    return {
      model_name: m.model_name,
      display_name: friendlyModelName(m.model_name),
      train_rows: m.train_rows,
      eval_days: m.metrics?.horizon_evaluated_days ?? null,
      rmse,
      delta_rmse_pct: deltaPct,
      mae: m.metrics?.mae ?? null,
      wmape: m.metrics?.wmape != null ? m.metrics.wmape * 100 : null,
      bias: m.metrics?.bias ?? null,
      coverage: m.metrics?.calibration?.p10_p90_coverage ?? null,
      winkler80: m.metrics?.calibration?.winkler_score_80 ?? null,
      is_best_rmse: m.model_name === bestRmseName,
      is_best_wmape:
        bestWmapeModel !== null && m.model_name === bestWmapeModel.model_name,
    };
  });

  const trainingCard = (
    <Card className="stack">
      <div className="row spread wrap">
        <div>
          <h2>Training &amp; evaluation configuration</h2>
          <small>
            Train &amp; compare statistical baselines, LightGBM and XGBoost Tweedie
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
        <Button onClick={() => setSelected([...ALL_MODELS])}>Select all models</Button>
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
        <label htmlFor="tr-horizon">
          Training horizon
          <span className="param-unit">Days (1–28)</span>
          <Input
            id="tr-horizon"
            type="number"
            min={1}
            max={28}
            value={horizonDays}
            onChange={(e) =>
              setHorizonDays(Math.min(28, Math.max(1, Number(e.target.value))))
            }
          />
        </label>
        <label htmlFor="tr-val-days">
          Validation window
          <span className="param-unit">Days (7–56)</span>
          <Input
            id="tr-val-days"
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
        <label htmlFor="tr-rounds">
          Boosting rounds
          <span className="param-unit">Trees (10–500)</span>
          <Input
            id="tr-rounds"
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
        <label htmlFor="tr-seed">
          Random seed
          <span className="param-unit">Deterministic RNG</span>
          <Input
            id="tr-seed"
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
  );

  const tabs = [
    {
      label: "SKU Forecast",
      content: (
        <Load query={seriesQuery}>
          {(s) => (
              <div className="stack">
                {partialUrlSku && (
                  <div className="callout-warn" role="status">
                    Incomplete SKU link in URL (both <code>store</code> and <code>item</code> are required).
                    Showing the leading SKU by volume until both are selected.
                  </div>
                )}
                <Card className="stack">
                  <div className="row wrap spread" style={{ alignItems: "end" }}>
                    <SkuPicker
                      datasetId={dataset}
                      version={verNum}
                      value={
                        skuChoice ?? {
                          store_id: s.sku_meta.store_id,
                          item_id: s.sku_meta.item_id,
                          category: s.sku_meta.category,
                        }
                      }
                      onChange={setSkuAndUrl}
                      idPrefix="fc-sku"
                    />
                    <small>
                      Missing calendar dates remain gapped (never 0). Intervals
                      appear only when calibrated and date-aligned for the
                      selected model.
                    </small>
                  </div>
                </Card>
                {latestModels.length === 0 ? (
                  <EmptyState title="No trained models for this dataset version yet">
                    <p>
                      Train baselines, LightGBM or XGBoost Tweedie in{" "}
                      <Button
                        onClick={() => {
                          setUserChoseTab(true);
                          setActiveTab("Training & Configuration");
                        }}
                      >
                        Training &amp; Configuration
                      </Button>{" "}
                      to overlay forecasts and intervals.
                    </p>
                  </EmptyState>
                ) : null}
                <ForecastComparisonChart
                  key={urlModel ? `${scopeKey}:${urlModel}` : scopeKey}
                  initialModel={preferred}
                  onModelChange={chooseModel}
                  data={s}
                  intervals={forecastIntervalQuery.data?.intervals}
                  horizon={chartHorizon}
                  onHorizonChange={setChartHorizon}
                  includeExtension={includeExtension}
                  onIncludeExtensionChange={setIncludeExtension}
                  intervalStatusByModel={intervalStatusMap}
                  buildCrossLinks={(activeModel) => ({
                    inventoryHref: buildWorkspaceHref("/inventory", {
                      store_id: s.sku_meta.store_id,
                      item_id: s.sku_meta.item_id,
                      model: activeModel,
                    }),
                    riskHref: buildWorkspaceHref("/risk", {
                      store_id: s.sku_meta.store_id,
                      item_id: s.sku_meta.item_id,
                      model: activeModel,
                    }),
                  })}
                />
              </div>
            )}
        </Load>
      ),
    },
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
              {bestRmseName &&
                bestWmapeModel &&
                bestWmapeModel.model_name !== bestRmseName && (
                  <div className="callout-info">
                    <strong>Metrics disagree:</strong>{" "}
                    {friendlyModelName(bestRmseName)} leads on RMSE while{" "}
                    {friendlyModelName(bestWmapeModel.model_name)} leads on
                    WMAPE — inspect inventory simulation cost before choosing a
                    production policy.
                  </div>
                )}
              <Card className="stack">
                {bestWmapeModel && latestModels.length > 1 && (
                  new Set(latestModels.map(m => m.experiment_id)).size === 1
                    ? <strong>Recommended by validation WMAPE · {friendlyModelName(bestWmapeModel.model_name)} has the lowest absolute error relative to sales.</strong>
                    : <small>Results span different runs. Train the models together for a comparable recommendation.</small>
                )}
                <small>Training and validation time · model file size</small>
                {latestModels.map(m => <div className="row spread wrap" key={m.id}>
                  <strong>{friendlyModelName(m.model_name)}</strong>
                  <span>{m.metrics?.training_seconds?.toFixed(3) ?? "—"} s · {m.metrics?.artifact_bytes == null ? "—" : (m.metrics.artifact_bytes / 1024).toFixed(1)} KiB</span>
                </div>)}
              </Card>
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
                  <div>
                    <h2>Model evaluation leaderboard</h2>
                    <small>
                      RMSE ranking may differ from WMAPE or lowest simulated
                      inventory cost.
                    </small>
                  </div>
                  <div className="row wrap">
                    <label htmlFor="fc-baseline-sel" style={{ minWidth: 170 }}>
                      Baseline comparison
                      <Select
                        id="fc-baseline-sel"
                        value={baselineModel}
                        onChange={(e) => setBaselineModel(e.target.value)}
                      >
                        {latestModels.map((m) => (
                          <option key={m.model_name} value={m.model_name}>
                            {friendlyModelName(m.model_name)}
                          </option>
                        ))}
                      </Select>
                    </label>
                    <Badge tone="info">Custom upload · not M5</Badge>
                  </div>
                </div>
                <DataTable
                  id="forecast-models"
                  density={density}
                  data={leaderboardRows}
                  columns={[
                    {
                      accessorKey: "display_name",
                      header: "Model",
                      size: 180,
                      cell: ({ row }) => (
                        <div className="row wrap" style={{ gap: 4 }}>
                          <strong>{row.original.display_name}</strong>
                          {row.original.is_best_rmse && (
                            <Badge tone="positive">Best RMSE</Badge>
                          )}
                          {row.original.is_best_wmape &&
                            !row.original.is_best_rmse && (
                              <Badge tone="info">Best WMAPE</Badge>
                            )}
                        </div>
                      ),
                    },
                    {
                      accessorKey: "train_rows",
                      header: "Train rows",
                      size: 86,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {row.original.train_rows.toLocaleString("en-US")}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "rmse",
                      header: "RMSE",
                      size: 74,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {formatNum(row.original.rmse, 3)}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "delta_rmse_pct",
                      header: "Δ RMSE vs base",
                      size: 108,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {row.original.delta_rmse_pct == null
                            ? "—"
                            : `${row.original.delta_rmse_pct > 0 ? "+" : ""}${row.original.delta_rmse_pct.toFixed(1)}%`}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "mae",
                      header: "MAE",
                      size: 70,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {formatNum(row.original.mae, 3)}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "wmape",
                      header: "WMAPE %",
                      size: 82,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {formatPct(row.original.wmape, 2)}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "bias",
                      header: "Bias",
                      size: 70,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {formatNum(row.original.bias, 3)}
                        </span>
                      ),
                    },
                    {
                      accessorKey: "coverage",
                      header: "P10–P90",
                      size: 82,
                      cell: ({ row }) => (
                        <span className="tabular-nums">
                          {row.original.coverage != null
                            ? formatPct(row.original.coverage * 100, 1)
                            : "—"}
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
                    Open <strong>Training &amp; Configuration</strong> to train
                    baselines, LightGBM and XGBoost Tweedie.
                  </p>
                </EmptyState>
              )}
            </Load>
          )}
        </div>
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
                  LightGBM and XGBoost Tweedie use chronological
                  evaluation in Train &amp; Evaluate.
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
    {
      label: "SHAP Explainability",
      content: !(
        trainedModelNames.includes("xgb_tweedie") ||
        trainedModelNames.includes("lgbm_tweedie")
      ) ? (
        <EmptyState title="No boosting model trained for this dataset version">
          <p>
            Feature importance and per-SKU TreeSHAP log-link contributions come
            directly from this dataset&apos;s own native LightGBM or XGBoost
            artifact — M5 SHAP values are never reused for uploaded
            datasets.
          </p>
        </EmptyState>
      ) : (
        <div className="stack">
        <label>Explain model
          <Select value={explanation?.model_name ?? ""} onChange={e => chooseModel(e.target.value)}>
            {boosters.map(m => <option key={m.id} value={m.model_name}>{friendlyModelName(m.model_name)}</option>)}
          </Select>
        </label>
        <Load query={explainQuery}>
          {(ex) =>
            !ex.available ? (
              <EmptyState title="Explainability unavailable">
                <p>{ex.reason}</p>
              </EmptyState>
            ) : (
              <div className="stack">
                <div className="callout-info">
                  <strong>Non-causal associative explanation:</strong>{" "}
                  {ex.causal_warning}
                </div>
                <Card className="stack">
                  <h2>
                    Native{" "}
                    {ex.model_name === "lgbm_tweedie" ? "LightGBM" : "XGBoost"}{" "}
                    Feature Importance (Gain Share %)
                  </h2>
                  <DataTable
                    id="fc-explain-gain"
                    density={density}
                    data={ex.feature_importance ?? []}
                    columns={[
                      {
                        accessorKey: "label",
                        header: "Feature",
                        size: 220,
                        cell: ({ row }) => (
                          <span title={row.original.feature}>
                            <strong>{row.original.label}</strong>{" "}
                            <small>({row.original.feature})</small>
                          </span>
                        ),
                      },
                      {
                        accessorKey: "gain_share_pct",
                        header: "Gain Share %",
                        cell: ({ row }) =>
                          formatPct(row.original.gain_share_pct, 2),
                      },
                      {
                        accessorKey: "gain",
                        header: "Total Gain",
                        cell: ({ row }) => formatNum(row.original.gain, 2),
                      },
                      {
                        accessorKey: "split_count",
                        header: "Splits",
                        cell: ({ row }) =>
                          row.original.split_count.toLocaleString("en-US"),
                      },
                    ]}
                  />
                </Card>
                {ex.sku_contributions && (
                  <Card className="stack">
                    <div className="row spread wrap">
                      <h2>
                        Step-1 TreeSHAP Contributions ·{" "}
                        {ex.sku_contributions.store_id} ·{" "}
                        {ex.sku_contributions.item_id}
                      </h2>
                      <div className="row wrap" style={{ gap: 6 }}>
                        <Badge tone="info">
                          Pred ({ex.sku_contributions.target_date}):{" "}
                          {formatNum(ex.sku_contributions.predicted_units, 3)} units
                        </Badge>
                        {ex.sku_contributions.saved_forecast_units != null && (
                          <Badge tone="info">
                            Saved: {formatNum(ex.sku_contributions.saved_forecast_units, 3)} units
                          </Badge>
                        )}
                      </div>
                    </div>
                    <small>
                      {ex.sku_contributions.note}
                      {ex.feature_schema_version
                        ? ` · Schema: ${ex.feature_schema_version}`
                        : ""}
                    </small>
                    <DataTable
                      id="fc-explain-sku"
                      density={density}
                      data={ex.sku_contributions.contributions}
                      columns={[
                        {
                          accessorKey: "label",
                          header: "Feature",
                          size: 220,
                          cell: ({ row }) => (
                            <span title={row.original.feature}>
                              <strong>{row.original.label}</strong>
                            </span>
                          ),
                        },
                        {
                          accessorKey: "value",
                          header: "Observed Value",
                          cell: ({ row }) =>
                            row.original.value == null
                              ? "—"
                              : formatNum(row.original.value, 3),
                        },
                        {
                          accessorKey: "contribution_margin",
                          header: "Log-Link Δ",
                          cell: ({ row }) =>
                            `${row.original.contribution_margin >= 0 ? "+" : ""}${row.original.contribution_margin.toFixed(4)}`,
                        },
                      ]}
                    />
                  </Card>
                )}
              </div>
            )
          }
        </Load>
        </div>
      ),
    },
    {
      label: "Training & Configuration",
      content: (
        <div className="stack">
          {trainingCard}
          {lastTrain && trainSnap.snapshot && (
            <Card className="stack">
              <div className="row spread wrap">
                <strong>
                  Last run completed: {lastTrain.best_model_by_rmse
                    ? `Best RMSE = ${friendlyModelName(lastTrain.best_model_by_rmse)}`
                    : "Complete"}
                </strong>
                <Button
                  onClick={() => {
                    setUserChoseTab(true);
                    setActiveTab("Compare Models");
                  }}
                >
                  View Model Comparison →
                </Button>
              </div>
            </Card>
          )}
        </div>
      ),
    },
  ];

  return (
    <div className="stack">
      {latestModels.length > 0 && (
        <div className="metrics">
          <Card className="tabular-nums">
            <small>Trained Models</small>
            <div className="kpi">{latestModels.length}</div>
            <small>Custom upload · v{verNum ?? "latest"}</small>
          </Card>
          <Card className="tabular-nums">
            <small>Best Validation RMSE</small>
            <div className="kpi">
              {formatNum(latestModels[0]?.metrics?.rmse ?? null, 3)}
            </div>
            <small>{friendlyModelName(latestModels[0]?.model_name ?? "")}</small>
          </Card>
          <Card className="tabular-nums">
            <small>Best Validation WMAPE</small>
            <div className="kpi">
              {bestWmapeModel?.metrics?.wmape != null
                ? formatPct(bestWmapeModel.metrics.wmape * 100, 2)
                : "—"}
            </div>
            <small>
              {bestWmapeModel
                ? friendlyModelName(bestWmapeModel.model_name)
                : "—"}
            </small>
          </Card>
          <Card className="tabular-nums">
            <small>Quick Actions</small>
            <div className="row wrap" style={{ marginTop: 8 }}>
              <Button
                variant="primary"
                onClick={() => {
                  setUserChoseTab(true);
                  setActiveTab("Training & Configuration");
                }}
              >
                <Play size={14} /> Train / Retrain
              </Button>
              {explainId && (
                <Button onClick={() => {
                  setUserChoseTab(true);
                  setActiveTab("SHAP Explainability");
                }}>
                  View SHAP
                </Button>
              )}
            </div>
          </Card>
        </div>
      )}

      <Tabs
        items={tabs}
        value={effectiveTab}
        onValueChange={(t) => {
          setUserChoseTab(true);
          setActiveTab(t);
        }}
      />
    </div>
  );
}
