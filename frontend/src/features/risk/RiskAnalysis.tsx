import { useCallback, useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import type { EChartsCoreOption } from "echarts/core";
import { Download, Play, AlertTriangle } from "lucide-react";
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
} from "../../components/ui";
import { Facts } from "../../components/feedback/Records";
import { DataTable } from "../../components/tables/DataTable";
import { EChartBox } from "../../components/charts/EChartBox";
import { SkuPicker } from "../../components/ui/SkuPicker";
import { SavedScenarios } from "../../components/ui/SavedScenarios";
import { saveFile } from "../../lib/csv";
import { formatPct, formatUsd, friendlyModelName } from "../../lib/format";
import type {
  MonteCarloCompareResponse,
  MonteCarloResponse,
  PolicyComparison,
  PolicyId,
} from "../../types/phase5b";

const STALE_MSG = "Inputs changed. Recalculate to update these results.";
const ALL_POLICY_IDS: PolicyId[] = [
  "seasonal_naive_7",
  "lgbm_forecast_driven",
  "ss_policy",
];

function fmtSignedUsd(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(val)) return "—";
  const sign = val > 0 ? "+" : val < 0 ? "−" : "";
  return `${sign}${formatUsd(Math.abs(val))}`;
}

function fmtSignedPp(val: number | null | undefined): string {
  if (val == null || !Number.isFinite(val)) return "—";
  const pp = val * 100;
  const sign = pp > 0 ? "+" : pp < 0 ? "−" : "";
  return `${sign}${Math.abs(pp).toFixed(2)} pp`;
}

function fmtFillNullable(val: number | null | undefined, zeroPaths: number): string {
  if (val == null || !Number.isFinite(val)) {
    return zeroPaths > 0 ? "N/A (0 demand)" : "—";
  }
  return formatPct(val * 100, 1);
}

type RiskSnapParams = {
  dataset: string;
  version: number | null;
  store_id: string | null;
  item_id: string | null;
  model_name: string | null;
  strict_model: boolean;
  strict_horizon: boolean;
  current_inventory: number;
  demand_multiplier: number;
  lead_time_delta_days: number;
  variable_delay: boolean;
  holding_cost_multiplier: number;
  shortage_penalty_multiplier: number;
  n_paths: number;
  seed: number;
  default_retail_price: number;
  lost_margin_multiplier: number;
};

export function RiskAnalysis() {
  const { dataset, version, density } = useApp();
  const isMobile = useMedia("(max-width: 639px)");
  const verNum = version ? Number(version) : undefined;
  const scopeKey = `${dataset}@${version || "latest"}`;

  const {
    skuChoice,
    urlModel,
    partialUrlSku,
    setSkuInUrl,
    setModelInUrl,
    buildWorkspaceHref,
  } = useUrlSkuContext(dataset, version);
  const [modelName, setModelName] = useState(urlModel);
  const [strictModel, setStrictModel] = useState(false);
  const [strictHorizon, setStrictHorizon] = useState(false);
  const [onHand, setOnHand] = useState(10);
  const [demandMult, setDemandMult] = useState(1.0);
  const [ltDelta, setLtDelta] = useState(0);
  const [variableDelay, setVariableDelay] = useState(false);
  const [holdMult, setHoldMult] = useState(1.0);
  const [shortMult, setShortMult] = useState(1.0);
  const [nPaths, setNPaths] = useState(200);
  const [seed, setSeed] = useState(42);
  const [defaultRetailPrice, setDefaultRetailPrice] = useState(10.0);
  const [lostMarginMultiplier, setLostMarginMultiplier] = useState(1.0);
  const [selectedPolicyId, setSelectedPolicyId] = useState<PolicyId>("ss_policy");

  const setSkuAndUrl = setSkuInUrl;
  const handleModelChange = (nextModel: string) => {
    setModelName(nextModel);
    setModelInUrl(nextModel);
  };

  const modelsQuery = useQuery({
    queryKey: queryKeys.models(dataset, verNum),
    queryFn: ({ signal }) => api.models(dataset, verNum, signal),
    enabled: !!dataset,
  });

  const availableModelNames = useMemo(
    () => [...new Set((modelsQuery.data ?? []).map((m) => m.model_name))],
    [modelsQuery.data],
  );

  // Scope artifact invalidation to the selected model (or resolved best model) so unrelated retraining does not invalidate fresh results.
  const artifactKey = useMemo(() => {
    const items = modelsQuery.data ?? [];
    if (!items.length) return "";
    if (modelName) {
      const hit = items.find((m) => m.model_name === modelName);
      return hit
        ? `${hit.model_name}:${hit.id}:${hit.artifact_sha256.slice(0, 8)}`
        : `missing:${modelName}`;
    }
    const sorted = [...items].sort(
      (a, b) => (a.metrics?.rmse ?? Infinity) - (b.metrics?.rmse ?? Infinity),
    );
    const best = sorted[0];
    return best
      ? `auto:${best.model_name}:${best.id}:${best.artifact_sha256.slice(0, 8)}`
      : "";
  }, [modelsQuery.data, modelName]);

  const chosenSku = useMemo(
    () =>
      skuChoice
        ? ([skuChoice.store_id, skuChoice.item_id] as [string, string])
        : null,
    [skuChoice],
  );

  const mcParams: RiskSnapParams = useMemo(
    () => ({
      dataset,
      version: verNum ?? null,
      store_id: chosenSku?.[0] ?? null,
      item_id: chosenSku?.[1] ?? null,
      model_name: modelName || null,
      strict_model: strictModel,
      strict_horizon: strictHorizon,
      current_inventory: onHand,
      demand_multiplier: demandMult,
      lead_time_delta_days: ltDelta,
      variable_delay: variableDelay,
      holding_cost_multiplier: holdMult,
      shortage_penalty_multiplier: shortMult,
      n_paths: nPaths,
      seed,
      default_retail_price: defaultRetailPrice,
      lost_margin_multiplier: lostMarginMultiplier,
    }),
    [
      dataset,
      verNum,
      chosenSku,
      modelName,
      strictModel,
      strictHorizon,
      onHand,
      demandMult,
      ltDelta,
      variableDelay,
      holdMult,
      shortMult,
      nPaths,
      seed,
      defaultRetailPrice,
      lostMarginMultiplier,
    ],
  );

  const runMc = useCallback(
    (p: RiskSnapParams, signal: AbortSignal): Promise<MonteCarloResponse> =>
      api.monteCarlo(
        p.dataset,
        {
          version: p.version,
          store_id: p.store_id,
          item_id: p.item_id,
          model_name: p.model_name as never,
          strict_model: p.strict_model,
          strict_horizon: p.strict_horizon,
          current_inventory: p.current_inventory,
          demand_multiplier: p.demand_multiplier,
          lead_time_delta_days: p.lead_time_delta_days,
          variable_delay: p.variable_delay,
          holding_cost_multiplier: p.holding_cost_multiplier,
          shortage_penalty_multiplier: p.shortage_penalty_multiplier,
          n_paths: p.n_paths,
          seed: p.seed,
          horizon_days: 14,
          batch_size: 50,
          params: {
            mode: "lost_sales",
            lead_time_days: 7,
            review_period_days: 7,
            target_service_level: 0.9,
            target_fill_rate: 0.95,
            assumed_gross_margin: 0.3,
            annual_holding_rate: 0.25,
            fixed_ordering_cost: 2.0,
            lost_margin_multiplier: p.lost_margin_multiplier,
            default_retail_price: p.default_retail_price,
            min_order_qty: 0,
            case_pack_size: 1,
          },
        },
        signal,
      ),
    [],
  );

  const mcSnap = useCalculationSnapshot<RiskSnapParams, MonteCarloResponse>({
    scopeKey,
    artifactKey,
    currentParams: mcParams,
    runFn: runMc,
  });

  const runMcCompare = useCallback(
    (
      p: RiskSnapParams,
      signal: AbortSignal,
    ): Promise<MonteCarloCompareResponse> =>
      api.monteCarloCompare(
        p.dataset,
        {
          version: p.version,
          store_id: p.store_id,
          item_id: p.item_id,
          model_name: p.model_name as never,
          strict_model: p.strict_model,
          strict_horizon: p.strict_horizon,
          current_inventory: p.current_inventory,
          n_paths: p.n_paths,
          seed: p.seed,
          horizon_days: 14,
          batch_size: 50,
          policy_ids: ALL_POLICY_IDS,
          stress: {
            demand_multiplier: p.demand_multiplier,
            lead_time_delta_days: p.lead_time_delta_days,
            variable_delay: p.variable_delay,
            holding_cost_multiplier: p.holding_cost_multiplier,
            shortage_penalty_multiplier: p.shortage_penalty_multiplier,
          },
          params: {
            mode: "lost_sales",
            lead_time_days: 7,
            review_period_days: 7,
            target_service_level: 0.9,
            target_fill_rate: 0.95,
            assumed_gross_margin: 0.3,
            annual_holding_rate: 0.25,
            fixed_ordering_cost: 2.0,
            lost_margin_multiplier: p.lost_margin_multiplier,
            default_retail_price: p.default_retail_price,
            min_order_qty: 0,
            case_pack_size: 1,
          },
        },
        signal,
      ),
    [],
  );

  const cmpSnap = useCalculationSnapshot<
    RiskSnapParams,
    MonteCarloCompareResponse
  >({
    scopeKey,
    artifactKey,
    currentParams: mcParams,
    runFn: runMcCompare,
  });

  const exportMut = useMutation({
    mutationFn: async (fmt: "csv" | "json") => {
      if (!mcSnap.data?.result_id || mcSnap.isStale) {
        throw new Error(STALE_MSG);
      }
      saveFile(
        `risk_mc_${mcSnap.data.result_id}.${fmt}`,
        await api.exportResult(mcSnap.data.result_id, fmt),
      );
    },
  });

  const cmpExportMut = useMutation({
    mutationFn: async (fmt: "csv" | "json") => {
      if (!cmpSnap.data?.result_id || cmpSnap.isStale) {
        throw new Error(STALE_MSG);
      }
      saveFile(
        `risk_mc_compare_${cmpSnap.data.result_id}.${fmt}`,
        await api.exportResult(cmpSnap.data.result_id, fmt),
      );
    },
  });

  const mcRaw = mcSnap.data?.monte_carlo as Record<string, unknown> | undefined;
  const mcUsed = mcSnap.snapshot;
  const policyStats = useMemo(() => {
    const raw = (mcRaw?.policy_summaries ?? mcRaw?.policies) as
      | Record<string, Record<string, unknown>>
      | undefined;
    if (!raw || typeof raw !== "object") return [];
    return Object.entries(raw).map(([name, s]) => ({
      policy: friendlyModelName(name),
      mean_cost: Number(s.mean_relevant_cost ?? s.mean_total_cost ?? 0),
      p50_cost: Number(s.p50_cost ?? 0),
      p95_cost: Number(s.p95_cost ?? s.p95_total_cost ?? 0),
      mc_se: Number(s.mc_standard_error ?? 0),
      exp_short: Number(s.expected_units_short ?? 0),
      mean_fill: Number(s.mean_fill_rate ?? s.fill_rate ?? 0),
    }));
  }, [mcRaw]);

  const costOption: EChartsCoreOption = useMemo(
    () => ({
      legend: { top: 0, type: "scroll" },
      grid: {
        left: isMobile ? 48 : 64,
        right: 20,
        top: 52,
        bottom: isMobile ? 54 : 58,
      },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, confine: true },
      xAxis: {
        type: "category",
        data: policyStats.map((r) => r.policy),
        axisLabel: {
          interval: 0,
          rotate: isMobile ? 22 : 12,
          fontSize: isMobile ? 10 : 11,
        },
      },
      yAxis: { type: "value", name: "USD ($)", nameGap: 14 },
      series: [
        {
          name: "P50 Median Cost",
          type: "bar",
          color: "#1D4ED8",
          data: policyStats.map((r) => +r.p50_cost.toFixed(2)),
        },
        {
          name: "Mean Cost",
          type: "bar",
          color: "#0F766E",
          data: policyStats.map((r) => +r.mean_cost.toFixed(2)),
        },
        {
          name: "P95 Tail Cost",
          type: "bar",
          color: "#B45309",
          data: policyStats.map((r) => +r.p95_cost.toFixed(2)),
        },
      ],
    }),
    [policyStats, isMobile],
  );

  if (!dataset) {
    return (
      <EmptyState title="Select a dataset for risk analysis">
        <p>
          Choose an uploaded dataset from the top bar, or import data in{" "}
          <Link to="/datasets">Datasets</Link>.
        </p>
      </EmptyState>
    );
  }

  return (
    <div className="stack">
      <Card className="stack">
        <div className="row spread wrap">
          <div>
            <h2>Monte Carlo risk &amp; stress analysis</h2>
            <small>
              Uses common random numbers (CRN) across competing policies with
              block-resampled residuals. Stress multipliers are configurable
              what-if assumptions, not observed historical disruptions.
            </small>
          </div>
          <div className="row wrap">
            <Button
              variant="primary"
              disabled={mcSnap.isPending}
              onClick={() => void mcSnap.execute()}
            >
              <Play />
              {mcSnap.isPending ? "Simulating…" : "Run Monte Carlo"}
            </Button>
            <Button
              disabled={cmpSnap.isPending}
              onClick={() => void cmpSnap.execute()}
            >
              {cmpSnap.isPending
                ? "Comparing…"
                : "Compare Baseline vs Stress (CRN)"}
            </Button>
          </div>
        </div>

        <div className="preset-bar">
          <Button
            onClick={() => {
              setDemandMult(1.0);
              setLtDelta(0);
              setVariableDelay(false);
              setHoldMult(1.0);
              setShortMult(1.0);
            }}
          >
            Baseline
          </Button>
          <Button
            onClick={() => {
              setDemandMult(1.25);
              setLtDelta(0);
              setVariableDelay(false);
              setHoldMult(1.0);
              setShortMult(1.0);
            }}
          >
            Demand +25%
          </Button>
          <Button
            onClick={() => {
              setDemandMult(1.0);
              setLtDelta(4);
              setVariableDelay(true);
              setHoldMult(1.0);
              setShortMult(1.0);
            }}
          >
            Supplier Delay (+4d variable)
          </Button>
          <Button
            onClick={() => {
              setDemandMult(1.2);
              setLtDelta(0);
              setVariableDelay(false);
              setShortMult(2.5);
              setHoldMult(1.5);
            }}
          >
            Severe Cost Shock
          </Button>
        </div>

        <div className="form-grid">
          <SkuPicker
            datasetId={dataset}
            version={verNum}
            value={skuChoice}
            onChange={setSkuAndUrl}
            idPrefix="risk-sku"
          />
          <label htmlFor="risk-model">
            Model
            <span className="param-unit">Optional override</span>
            <Select
              id="risk-model"
              value={modelName}
              onChange={(e) => handleModelChange(e.target.value)}
            >
              <option value="">Default</option>
              <option value="xgb_tweedie">XGBoost (Tweedie p=1.2)</option>
              <option value="lgbm_tweedie">LightGBM (Tweedie p=1.2, optional)</option>
              <option value="seasonal_naive_7">Seasonal Naive (7d)</option>
              <option value="moving_average_28">Moving Average (28d)</option>
              <option value="seasonal_tsb_7">Seasonal TSB (7d)</option>
            </Select>
          </label>
          <label htmlFor="risk-on-hand">
            Opening stock
            <span className="param-unit">Units</span>
            <Input
              id="risk-on-hand"
              type="number"
              min={0}
              value={onHand}
              onChange={(e) => setOnHand(Math.max(0, Number(e.target.value)))}
            />
          </label>
          <label htmlFor="risk-demand-mult">
            Demand multiplier
            <span className="param-unit">0.2–3.0×</span>
            <Input
              id="risk-demand-mult"
              type="number"
              step={0.1}
              min={0.2}
              max={3.0}
              value={demandMult}
              onChange={(e) => setDemandMult(Number(e.target.value))}
            />
          </label>
          <label htmlFor="risk-lt-delta">
            Lead-time shift
            <span className="param-unit">Days (−5 to +10)</span>
            <Input
              id="risk-lt-delta"
              type="number"
              min={-5}
              max={10}
              value={ltDelta}
              onChange={(e) => setLtDelta(Number(e.target.value))}
            />
          </label>
          <label htmlFor="risk-n-paths">
            Paths (CRN)
            <span className="param-unit">20–1,000</span>
            <Input
              id="risk-n-paths"
              type="number"
              min={20}
              max={1000}
              step={20}
              value={nPaths}
              onChange={(e) =>
                setNPaths(Math.min(1000, Math.max(20, Number(e.target.value))))
              }
            />
          </label>
          <label htmlFor="risk-hold-mult">
            Holding mult.
            <span className="param-unit">0.1–5.0×</span>
            <Input
              id="risk-hold-mult"
              type="number"
              step={0.1}
              min={0.1}
              max={5.0}
              value={holdMult}
              onChange={(e) => setHoldMult(Number(e.target.value))}
            />
          </label>
          <label htmlFor="risk-short-mult">
            Shortage mult.
            <span className="param-unit">0.1–5.0×</span>
            <Input
              id="risk-short-mult"
              type="number"
              step={0.1}
              min={0.1}
              max={5.0}
              value={shortMult}
              onChange={(e) => setShortMult(Number(e.target.value))}
            />
          </label>
          <label htmlFor="risk-seed">
            Seed
            <span className="param-unit">Reproducible RNG</span>
            <Input
              id="risk-seed"
              type="number"
              min={0}
              value={seed}
              onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))}
            />
          </label>
        </div>

        <details className="advanced-params">
          <summary>Advanced cost assumptions</summary>
          <div className="form-grid">
            <label htmlFor="risk-default-price">
              Fallback retail price
              <span className="param-unit">USD (&gt; 0, used if missing)</span>
              <Input
                id="risk-default-price"
                type="number"
                min={0.01}
                max={100000}
                step={0.5}
                value={defaultRetailPrice}
                onChange={(e) =>
                  setDefaultRetailPrice(
                    Math.min(100000, Math.max(0.01, Number(e.target.value))),
                  )
                }
              />
            </label>
            <label htmlFor="risk-lost-mult">
              Lost-margin multiplier
              <span className="param-unit">Penalty factor (0–10×)</span>
              <Input
                id="risk-lost-mult"
                type="number"
                min={0}
                max={10}
                step={0.1}
                value={lostMarginMultiplier}
                onChange={(e) =>
                  setLostMarginMultiplier(
                    Math.min(10, Math.max(0, Number(e.target.value))),
                  )
                }
              />
            </label>
          </div>
        </details>

        {partialUrlSku && (
          <div className="callout-warn" role="status">
            Incomplete SKU link in URL (both <code>store</code> and <code>item</code> are required).
            Using explicit picker or leading SKU by volume until both are selected.
          </div>
        )}
        <SavedScenarios
          type="risk"
          datasetId={dataset}
          datasetVersion={verNum ?? null}
          activeStoreId={skuChoice?.store_id ?? null}
          activeItemId={skuChoice?.item_id ?? null}
          availableModels={availableModelNames}
          currentAssumptions={{
            modelName,
            onHand,
            demandMult,
            ltDelta,
            variableDelay,
            holdMult,
            shortMult,
            nPaths,
            seed,
            defaultRetailPrice,
            lostMarginMultiplier,
          }}
          onLoad={(a) => {
            if (typeof a.modelName === "string") setModelName(a.modelName);
            if (typeof a.onHand === "number") setOnHand(a.onHand);
            if (typeof a.demandMult === "number") setDemandMult(a.demandMult);
            if (typeof a.ltDelta === "number") setLtDelta(a.ltDelta);
            if (typeof a.variableDelay === "boolean") setVariableDelay(a.variableDelay);
            if (typeof a.holdMult === "number") setHoldMult(a.holdMult);
            if (typeof a.shortMult === "number") setShortMult(a.shortMult);
            if (typeof a.nPaths === "number") setNPaths(a.nPaths);
            if (typeof a.seed === "number") setSeed(a.seed);
            if (typeof a.defaultRetailPrice === "number") setDefaultRetailPrice(a.defaultRetailPrice);
            if (typeof a.lostMarginMultiplier === "number") setLostMarginMultiplier(a.lostMarginMultiplier);
          }}
          onResetDefaults={() => {
            setModelName("");
            setOnHand(10);
            setDemandMult(1.0);
            setLtDelta(0);
            setVariableDelay(false);
            setHoldMult(1.0);
            setShortMult(1.0);
            setNPaths(200);
            setSeed(42);
            setDefaultRetailPrice(10.0);
            setLostMarginMultiplier(1.0);
          }}
        />

        <div className="row wrap">
          <label className="check-pill">
            <input
              type="checkbox"
              checked={variableDelay}
              onChange={(e) => setVariableDelay(e.target.checked)}
            />
            <span>
              Enable stochastic supplier delay (+0 to +3 extra days sampled per
              order)
            </span>
          </label>
          <label className="check-pill" htmlFor="risk-strict-model">
            <input
              id="risk-strict-model"
              type="checkbox"
              checked={strictModel}
              onChange={(e) => setStrictModel(e.target.checked)}
            />
            <span>Strict model (422 if unavailable)</span>
          </label>
          <label className="check-pill" htmlFor="risk-strict-horizon">
            <input
              id="risk-strict-horizon"
              type="checkbox"
              checked={strictHorizon}
              onChange={(e) => setStrictHorizon(e.target.checked)}
            />
            <span>Strict horizon (422 if extrapolated)</span>
          </label>
        </div>

        {mcSnap.error && (
          <ErrorState
            error={mcSnap.error}
            retry={() => void mcSnap.execute()}
          />
        )}
        {cmpSnap.error && (
          <ErrorState
            error={cmpSnap.error}
            retry={() => void cmpSnap.execute()}
          />
        )}
        {(exportMut.error || cmpExportMut.error) && (
          <p role="alert" className="negative">
            {(exportMut.error ?? cmpExportMut.error)?.message}
          </p>
        )}
      </Card>

      {cmpSnap.data && cmpSnap.snapshot && (() => {
        const cmp = cmpSnap.data;
        const cmpUsed = cmpSnap.snapshot;
        const cmpPolicies = ALL_POLICY_IDS.map((pid) => cmp.policies[pid]).filter(
          (p): p is PolicyComparison => Boolean(p),
        );
        const activePol =
          cmp.policies[selectedPolicyId] ?? cmpPolicies[0] ?? null;
        const isNeutralStress =
          cmpUsed.demand_multiplier === 1.0 &&
          cmpUsed.lead_time_delta_days === 0 &&
          !cmpUsed.variable_delay &&
          cmpUsed.holding_cost_multiplier === 1.0 &&
          cmpUsed.shortage_penalty_multiplier === 1.0;
        const baseMeanCost = activePol?.relevant_cost.baseline_mean ?? null;
        const costDeltaPct =
          baseMeanCost != null &&
          baseMeanCost > 0 &&
          activePol?.relevant_cost.mean_delta != null
            ? (activePol.relevant_cost.mean_delta / baseMeanCost) * 100
            : null;
        return (
          <div className={`stack${cmpSnap.isStale ? " result-stale" : ""}`}>
            {cmpSnap.isStale && (
              <div className="callout-warn row wrap" role="status">
                <AlertTriangle size={16} />
                <strong>{STALE_MSG}</strong>
                <Badge tone="warning">Outdated</Badge>
              </div>
            )}
            <Card className="stack">
              <div className="row spread wrap">
                <div className="row wrap">
                  <h2>
                    Paired Baseline vs Stress · {cmp.store_id} · {cmp.item_id}
                    {cmpSnap.isStale ? " (Outdated)" : ""}
                  </h2>
                  <Badge tone="info">CRN {cmp.crn_scheme}</Badge>
                  <Badge tone="neutral">{cmp.n_paths} paired paths</Badge>
                  <Badge tone="neutral">seed {cmp.seed}</Badge>
                </div>
                <div className="row wrap">
                  <Select
                    aria-label="Comparison policy"
                    value={activePol?.policy_id ?? selectedPolicyId}
                    onChange={(e) =>
                      setSelectedPolicyId(e.target.value as PolicyId)
                    }
                  >
                    {cmpPolicies.map((p) => (
                      <option key={p.policy_id} value={p.policy_id}>
                        {friendlyModelName(p.policy_id)}
                      </option>
                    ))}
                  </Select>
                  <Button
                    disabled={cmpSnap.isStale || cmpExportMut.isPending}
                    title={cmpSnap.isStale ? STALE_MSG : undefined}
                    onClick={() => cmpExportMut.mutate("csv")}
                  >
                    <Download /> CSV
                  </Button>
                  <Button
                    disabled={cmpSnap.isStale || cmpExportMut.isPending}
                    title={cmpSnap.isStale ? STALE_MSG : undefined}
                    onClick={() => cmpExportMut.mutate("json")}
                  >
                    JSON
                  </Button>
                </div>
              </div>
              <small>
                <strong>Delta direction:</strong> stress minus baseline ·
                model {friendlyModelName(cmp.model_name)} · demand{" "}
                {cmpUsed.demand_multiplier}× · LT shift{" "}
                {cmpUsed.lead_time_delta_days >= 0 ? "+" : ""}
                {cmpUsed.lead_time_delta_days}d · variable delay{" "}
                {cmpUsed.variable_delay ? "on" : "off"} · holding{" "}
                {cmpUsed.holding_cost_multiplier}× · shortage{" "}
                {cmpUsed.shortage_penalty_multiplier}× · stock{" "}
                {cmpUsed.current_inventory}
                {isNeutralStress
                  ? " · Scenario matches baseline (expected zero delta)."
                  : ""}
              </small>
              {activePol && (
                <div className="metrics">
                  <Card className="tabular-nums">
                    <small>Mean Cost Delta (paired)</small>
                    <div className="kpi">
                      {fmtSignedUsd(activePol.relevant_cost.mean_delta)}
                    </div>
                    <small>
                      {formatUsd(activePol.relevant_cost.baseline_mean)} →{" "}
                      {formatUsd(activePol.relevant_cost.stress_mean)}
                      {costDeltaPct != null
                        ? ` (${costDeltaPct >= 0 ? "+" : ""}${costDeltaPct.toFixed(1)}%)`
                        : ""}
                    </small>
                  </Card>
                  <Card className="tabular-nums">
                    <small>Paired 95% MC CI (cost Δ)</small>
                    <div className="kpi" style={{ fontSize: "1.1rem" }}>
                      {fmtSignedUsd(activePol.relevant_cost.ci95_low_mc)} to{" "}
                      {fmtSignedUsd(activePol.relevant_cost.ci95_high_mc)}
                    </div>
                    <small>
                      SE {formatUsd(activePol.relevant_cost.mc_se_delta)} · n=
                      {activePol.relevant_cost.n_pairs} pairs
                    </small>
                  </Card>
                  <Card className="tabular-nums">
                    <small>Fill Rate Δ (valid pairs)</small>
                    <div className="kpi">
                      {activePol.fill_rate.mean_delta != null
                        ? fmtSignedPp(activePol.fill_rate.mean_delta)
                        : "N/A (0 demand)"}
                    </div>
                    <small>
                      {fmtFillNullable(
                        activePol.fill_rate.baseline_mean,
                        activePol.zero_demand_paths_baseline,
                      )}{" "}
                      →{" "}
                      {fmtFillNullable(
                        activePol.fill_rate.stress_mean,
                        activePol.zero_demand_paths_stress,
                      )}{" "}
                      · n={activePol.fill_rate.n_pairs}
                    </small>
                  </Card>
                  <Card className="tabular-nums">
                    <small>Marginal P95 Cost Δ</small>
                    <div className="kpi">
                      {fmtSignedUsd(activePol.p95_cost_delta)}
                    </div>
                    <small>
                      {formatUsd(activePol.baseline_p95_cost)} →{" "}
                      {formatUsd(activePol.stress_p95_cost)} · P(higher){" "}
                      {formatPct(
                        activePol.probability_stress_cost_higher * 100,
                        1,
                      )}{" "}
                      · tie {formatPct(activePol.probability_cost_tie * 100, 1)}
                    </small>
                  </Card>
                </div>
              )}
              <DataTable
                id="risk-mc-compare"
                density={density}
                exportDisabled={cmpSnap.isStale}
                exportDisabledReason={STALE_MSG}
                data={cmpPolicies}
                columns={[
                  {
                    id: "policy",
                    header: "Policy",
                    size: 185,
                    accessorFn: (p) => friendlyModelName(p.policy_id),
                  },
                  {
                    id: "base_cost",
                    header: "Base Cost",
                    cell: ({ row }) =>
                      formatUsd(row.original.relevant_cost.baseline_mean),
                  },
                  {
                    id: "stress_cost",
                    header: "Stress Cost",
                    cell: ({ row }) =>
                      formatUsd(row.original.relevant_cost.stress_mean),
                  },
                  {
                    id: "cost_delta",
                    header: "Δ Cost",
                    cell: ({ row }) =>
                      fmtSignedUsd(row.original.relevant_cost.mean_delta),
                  },
                  {
                    id: "mc_se",
                    header: "Paired SE",
                    cell: ({ row }) =>
                      formatUsd(row.original.relevant_cost.mc_se_delta),
                  },
                  {
                    id: "fill_delta",
                    header: "Δ Fill",
                    cell: ({ row }) =>
                      row.original.fill_rate.mean_delta != null
                        ? fmtSignedPp(row.original.fill_rate.mean_delta)
                        : "N/A",
                  },
                  {
                    id: "short_delta",
                    header: "Δ Shortage",
                    cell: ({ row }) => {
                      const d = row.original.units_short.mean_delta;
                      return d == null ? "—" : `${d >= 0 ? "+" : ""}${d.toFixed(2)}`;
                    },
                  },
                  {
                    id: "p95_delta",
                    header: "Δ P95 (marginal)",
                    cell: ({ row }) =>
                      fmtSignedUsd(row.original.p95_cost_delta),
                  },
                ]}
              />
              <small>
                Synthetic stress scenario — not an observed disruption. Fill
                rate excludes zero-demand paths (0-demand paths: baseline{" "}
                {activePol?.zero_demand_paths_baseline ?? 0}, stress{" "}
                {activePol?.zero_demand_paths_stress ?? 0}). P95 delta compares
                marginal P95 quantiles rather than paired path differences.
              </small>
            </Card>
          </div>
        );
      })()}

      {mcSnap.data && mcUsed && (
        <div className={`stack${mcSnap.isStale ? " result-stale" : ""}`}>
          {mcSnap.isStale && (
            <div className="callout-warn row wrap" role="status">
              <AlertTriangle size={16} />
              <strong>{STALE_MSG}</strong>
              <Badge tone="warning">Outdated</Badge>
            </div>
          )}
          {mcSnap.data.fallback_used && (
            <div className="callout-warn row wrap">
              <AlertTriangle size={16} />
              <span>
                <strong>Model fallback used:</strong>{" "}
                {friendlyModelName(mcSnap.data.model_used)}.
              </span>
            </div>
          )}
          <Card className="stack">
            <div className="row spread wrap">
              <div className="row wrap">
                <h2>
                  Risk distribution · {mcSnap.data.store_id} ·{" "}
                  {mcSnap.data.item_id}
                  {mcSnap.isStale ? " (Outdated)" : ""}
                </h2>
                <Badge tone="info">{mcUsed.n_paths} paths</Badge>
              </div>
              <div className="row wrap">
                <Button
                  disabled={mcSnap.isStale || exportMut.isPending}
                  title={mcSnap.isStale ? STALE_MSG : undefined}
                  onClick={() => exportMut.mutate("csv")}
                >
                  <Download /> CSV
                </Button>
                <Button
                  disabled={mcSnap.isStale || exportMut.isPending}
                  title={mcSnap.isStale ? STALE_MSG : undefined}
                  onClick={() => exportMut.mutate("json")}
                >
                  JSON
                </Button>
                <Link
                  className="btn"
                  to={buildWorkspaceHref("/inventory", {
                    store_id: mcSnap.data.store_id,
                    item_id: mcSnap.data.item_id,
                    model: mcSnap.data.model_used,
                  })}
                >
                  Plan this SKU →
                </Link>
              </div>
            </div>
            <small>
              <strong>Simulated scenario snapshot:</strong>{" "}
              {mcSnap.data.store_id} · {mcSnap.data.item_id} (
              {mcSnap.data.selection_rule === "explicit_selection"
                ? "explicit"
                : "highest observed volume"}
              ) · model {friendlyModelName(mcSnap.data.model_used)} · demand{" "}
              {mcUsed.demand_multiplier}× · LT shift{" "}
              {mcUsed.lead_time_delta_days >= 0 ? "+" : ""}
              {mcUsed.lead_time_delta_days}d · variable delay{" "}
              {mcUsed.variable_delay ? "on" : "off"} · holding{" "}
              {mcUsed.holding_cost_multiplier}× · shortage{" "}
              {mcUsed.shortage_penalty_multiplier}× · stock{" "}
              {mcUsed.current_inventory} · seed {mcUsed.seed} · fallback price{" "}
              {formatUsd(mcUsed.default_retail_price)} · lost-margin{" "}
              {mcUsed.lost_margin_multiplier}×
            </small>
            {policyStats.length > 0 && (
              <>
                <EChartBox
                  title="P50, Mean, and P95 Simulated Cost (USD)"
                  option={costOption}
                />
                <DataTable
                  id="risk-mc-summary"
                  density={density}
                  exportDisabled={mcSnap.isStale}
                  exportDisabledReason={STALE_MSG}
                  data={policyStats}
                  columns={[
                    { accessorKey: "policy", header: "Policy", size: 200 },
                    {
                      accessorKey: "p50_cost",
                      header: "P50 Median",
                      cell: ({ row }) => formatUsd(row.original.p50_cost),
                    },
                    {
                      accessorKey: "mean_cost",
                      header: "Mean Cost",
                      cell: ({ row }) => formatUsd(row.original.mean_cost),
                    },
                    {
                      accessorKey: "p95_cost",
                      header: "P95 Tail Cost",
                      cell: ({ row }) => formatUsd(row.original.p95_cost),
                    },
                    {
                      accessorKey: "mc_se",
                      header: "MC Std. Err.",
                      cell: ({ row }) => formatUsd(row.original.mc_se),
                    },
                    {
                      accessorKey: "mean_fill",
                      header: "Mean Fill Rate",
                      cell: ({ row }) =>
                        formatPct(row.original.mean_fill * 100, 1),
                    },
                    {
                      accessorKey: "exp_short",
                      header: "Expected Shortage",
                      size: 120,
                      cell: ({ row }) => row.original.exp_short.toFixed(1),
                    },
                  ]}
                />
              </>
            )}
            <small>{mcSnap.data.assumptions_disclosure}</small>
            <details>
              <summary>Technical Details</summary>
              <Facts data={mcRaw ?? {}} />
              <details>
                <summary>Raw Monte Carlo JSON</summary>
                <pre>{JSON.stringify(mcSnap.data.monte_carlo, null, 2)}</pre>
              </details>
            </details>
          </Card>
        </div>
      )}
    </div>
  );
}
