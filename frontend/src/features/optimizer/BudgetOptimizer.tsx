import { useCallback, useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import type { EChartsCoreOption } from "echarts/core";
import {
  Download,
  Play,
  AlertTriangle,
  CheckCircle2,
  XCircle,
} from "lucide-react";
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
} from "../../components/ui";
import { Facts } from "../../components/feedback/Records";
import { DataTable } from "../../components/tables/DataTable";
import { EChartBox } from "../../components/charts/EChartBox";
import { SavedScenarios } from "../../components/ui/SavedScenarios";
import { saveFile } from "../../lib/csv";
import {
  formatNum,
  formatPct,
  formatUsd,
  friendlyModelName,
  plural,
} from "../../lib/format";
import type { OptimizeResponse } from "../../types/phase5b";

const STALE_MSG = "Inputs changed. Recalculate to update these results.";

const OPT_METHOD_NAMES: Record<string, string> = {
  unconstrained_reference: "Unconstrained Reference",
  unconstrained: "Unconstrained Reference",
  proportional: "Proportional Allocation",
  highest_demand_first: "Highest Demand First",
  greedy_marginal_benefit: "Greedy Marginal Benefit",
  milp_highs: "MILP Optimizer (HiGHS)",
};
const optMethodLabel = (k: string) =>
  Object.hasOwn(OPT_METHOD_NAMES, k) ? OPT_METHOD_NAMES[k] : friendlyModelName(k);

const CONSTRAINT_LABELS: Record<string, string> = {
  budget: "Procurement budget",
  total_capacity: "Warehouse capacity",
  category_budgets: "Category budget cap",
  min_portfolio_fill_rate: "Minimum portfolio fill rate",
  existing_stock_exceeds_capacity: "Opening stock exceeds warehouse capacity",
  existing_sku_stock_exceeds_capacity: "SKU opening stock exceeds SKU capacity",
  grid_limited_fill_rate: "Candidate grid cannot reach requested fill rate",
  invalid_budget: "Invalid budget value",
};
const constraintLabel = (k: string) =>
  Object.hasOwn(CONSTRAINT_LABELS, k)
    ? CONSTRAINT_LABELS[k]
    : k.replaceAll("_", " ");

const PRESETS = [
  {
    label: "Zero Procurement",
    budget: 0,
    fill: "",
    cap: "",
    dos: 7,
    moq: 0,
    pack: 1,
  },
  {
    label: "Restrictive ($25)",
    budget: 25,
    fill: "",
    cap: "",
    dos: 7,
    moq: 2,
    pack: 2,
  },
  {
    label: "Moderate ($250)",
    budget: 250,
    fill: "",
    cap: "",
    dos: 7,
    moq: 0,
    pack: 1,
  },
  {
    label: "Generous ($1,500)",
    budget: 1500,
    fill: "",
    cap: "",
    dos: 7,
    moq: 2,
    pack: 2,
  },
  {
    label: "High Service (95%)",
    budget: 1500,
    fill: "95",
    cap: "",
    dos: 7,
    moq: 0,
    pack: 1,
  },
  {
    label: "Infeasible ($25 / 95%)",
    budget: 25,
    fill: "95",
    cap: "",
    dos: 0,
    moq: 2,
    pack: 2,
  },
  {
    label: "Zero Capacity",
    budget: 250,
    fill: "",
    cap: "0",
    dos: 7,
    moq: 0,
    pack: 1,
  },
];

type OptSnapParams = {
  dataset: string;
  version: number | null;
  model_name: string | null;
  strict_model: boolean;
  strict_horizon: boolean;
  budget: number;
  min_fill_rate_pct: number | null;
  total_capacity: number | null;
  max_skus: number;
  initial_days_of_supply: number;
  lead_time_days: number;
  review_period_days: number;
  assumed_gross_margin: number;
  annual_holding_rate: number;
  fixed_ordering_cost: number;
  default_retail_price: number;
  lost_margin_multiplier: number;
  min_order_qty: number;
  case_pack_size: number;
};

export function BudgetOptimizer() {
  const { dataset, version, density } = useApp();
  const isMobile = useMedia("(max-width: 639px)");
  const verNum = version ? Number(version) : undefined;
  const scopeKey = `${dataset}@${version || "latest"}`;

  const [modelName, setModelName] = useState("");
  const [strictModel, setStrictModel] = useState(false);
  const [strictHorizon, setStrictHorizon] = useState(false);
  const [budget, setBudget] = useState(250);
  const [minFillPct, setMinFillPct] = useState("");
  const [totalCap, setTotalCap] = useState("");
  const [maxSkus, setMaxSkus] = useState(25);
  const [initDos, setInitDos] = useState(7);
  const [moq, setMoq] = useState(0);
  const [casePack, setCasePack] = useState(1);
  const [leadTime, setLeadTime] = useState(7);
  const [reviewPeriod, setReviewPeriod] = useState(7);
  const [grossMargin, setGrossMargin] = useState(0.3);
  const [holdingRate, setHoldingRate] = useState(0.25);
  const [orderCost, setOrderCost] = useState(2.0);
  const [defaultRetailPrice, setDefaultRetailPrice] = useState(10.0);
  const [lostMarginMultiplier, setLostMarginMultiplier] = useState(1.0);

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
      return hit ? `${hit.model_name}:${hit.id}:${hit.artifact_sha256.slice(0, 8)}` : `missing:${modelName}`;
    }
    const sortedByRmse = [...items].sort(
      (a, b) => (a.metrics?.rmse ?? Infinity) - (b.metrics?.rmse ?? Infinity),
    );
    const best = sortedByRmse[0];
    return best ? `auto:${best.model_name}:${best.id}:${best.artifact_sha256.slice(0, 8)}` : "";
  }, [modelsQuery.data, modelName]);

  const optParams: OptSnapParams = useMemo(
    () => ({
      dataset,
      version: verNum ?? null,
      model_name: modelName || null,
      strict_model: strictModel,
      strict_horizon: strictHorizon,
      budget,
      min_fill_rate_pct: minFillPct.trim() === "" ? null : Number(minFillPct),
      total_capacity: totalCap.trim() === "" ? null : Number(totalCap),
      max_skus: maxSkus,
      initial_days_of_supply: initDos,
      lead_time_days: leadTime,
      review_period_days: reviewPeriod,
      assumed_gross_margin: grossMargin,
      annual_holding_rate: holdingRate,
      fixed_ordering_cost: orderCost,
      default_retail_price: defaultRetailPrice,
      lost_margin_multiplier: lostMarginMultiplier,
      min_order_qty: moq,
      case_pack_size: Math.max(1, casePack),
    }),
    [
      dataset,
      verNum,
      modelName,
      strictModel,
      strictHorizon,
      budget,
      minFillPct,
      totalCap,
      maxSkus,
      initDos,
      leadTime,
      reviewPeriod,
      grossMargin,
      holdingRate,
      orderCost,
      defaultRetailPrice,
      lostMarginMultiplier,
      moq,
      casePack,
    ],
  );

  const runOptimize = useCallback(
    (p: OptSnapParams, signal: AbortSignal): Promise<OptimizeResponse> =>
      api.optimize(
        p.dataset,
        {
          version: p.version,
          model_name: p.model_name as never,
          budget: p.budget,
          min_fill_rate_pct: p.min_fill_rate_pct,
          total_capacity: p.total_capacity,
          max_skus: p.max_skus,
          initial_days_of_supply: p.initial_days_of_supply,
          time_limit_sec: 10.0,
          mip_rel_gap: 0.005,
          strict_model: p.strict_model,
          strict_horizon: p.strict_horizon,
          params: {
            mode: "lost_sales" as const,
            lead_time_days: p.lead_time_days,
            review_period_days: p.review_period_days,
            target_service_level: 0.9,
            target_fill_rate: 0.95,
            assumed_gross_margin: p.assumed_gross_margin,
            annual_holding_rate: p.annual_holding_rate,
            fixed_ordering_cost: p.fixed_ordering_cost,
            lost_margin_multiplier: p.lost_margin_multiplier,
            default_retail_price: p.default_retail_price,
            min_order_qty: p.min_order_qty,
            case_pack_size: p.case_pack_size,
          },
        },
        signal,
      ),
    [],
  );

  const optSnap = useCalculationSnapshot<OptSnapParams, OptimizeResponse>({
    scopeKey,
    artifactKey,
    currentParams: optParams,
    runFn: runOptimize,
  });

  const exportMut = useMutation({
    mutationFn: async ({
      rid,
      fmt,
      mode,
      stale,
    }: {
      rid: string;
      fmt: "csv" | "json";
      mode: "actionable" | "diagnostic";
      stale: boolean;
    }) => {
      if (stale) throw new Error(STALE_MSG);
      saveFile(
        `${mode === "diagnostic" ? "DIAGNOSTIC_" : ""}optimize_${rid}.${fmt}`,
        await api.exportResult(rid, fmt, mode),
      );
    },
  });

  const res: OptimizeResponse | undefined = optSnap.data;
  const used = optSnap.snapshot;
  const stale = optSnap.isStale;

  const constrainedEntries = useMemo(() => {
    if (!res) return [];
    return Object.entries(res.optimization.methods).filter(
      ([k]) => k !== "unconstrained_reference" && k !== "unconstrained",
    );
  }, [res]);

  const unconstRef = useMemo(() => {
    if (!res) return null;
    return (
      res.optimization.unconstrained_reference ??
      res.optimization.methods.unconstrained_reference ??
      res.optimization.methods.unconstrained ??
      null
    );
  }, [res]);

  const costOption: EChartsCoreOption = useMemo(
    () => ({
      grid: { left: isMobile ? 48 : 64, right: 20, top: 28, bottom: 58 },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, confine: true },
      xAxis: {
        type: "category",
        data: constrainedEntries.map(([k]) => optMethodLabel(k)),
        axisLabel: {
          interval: 0,
          rotate: isMobile ? 25 : 15,
          fontSize: isMobile ? 10 : 11,
        },
      },
      yAxis: { type: "value", name: "USD ($)" },
      series: [
        {
          name: "Expected Relevant Cost ($)",
          type: "bar",
          color: "#0F766E",
          data: constrainedEntries.map(([, v]) =>
            v.expected_relevant_cost != null
              ? +Number(v.expected_relevant_cost).toFixed(2)
              : null,
          ),
        },
      ],
    }),
    [constrainedEntries, isMobile],
  );

  const fillOption: EChartsCoreOption = useMemo(
    () => ({
      grid: { left: isMobile ? 46 : 56, right: 20, top: 28, bottom: 58 },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, confine: true },
      xAxis: {
        type: "category",
        data: constrainedEntries.map(([k]) => optMethodLabel(k)),
        axisLabel: {
          interval: 0,
          rotate: isMobile ? 25 : 15,
          fontSize: isMobile ? 10 : 11,
        },
      },
      yAxis: { type: "value", max: 100, name: "%" },
      series: [
        {
          name: "Expected Fill Rate (%)",
          type: "bar",
          color: "#1D4ED8",
          data: constrainedEntries.map(([, v]) =>
            v.expected_fill_rate != null
              ? +(Number(v.expected_fill_rate) * 100).toFixed(2)
              : null,
          ),
        },
      ],
    }),
    [constrainedEntries, isMobile],
  );

  const curveOption: EChartsCoreOption = useMemo(() => {
    const pts = res?.optimization.tradeoff_curve ?? [];
    if (!pts.length) return {};
    return {
      grid: { left: isMobile ? 48 : 64, right: 24, top: 32, bottom: 48 },
      tooltip: { trigger: "axis", confine: true },
      xAxis: {
        type: "category",
        name: "Budget ($)",
        data: pts.map((p) => formatUsd(p.budget, 0)),
      },
      yAxis: { type: "value", name: "Relevant Cost ($)" },
      series: [
        {
          name: "Expected Relevant Cost",
          type: "line",
          smooth: false,
          color: "#0F766E",
          data: pts.map((p) => +Number(p.expected_relevant_cost).toFixed(2)),
        },
      ],
    };
  }, [res, isMobile]);

  if (!dataset) {
    return (
      <EmptyState title="Select a dataset to optimize budget">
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
            <h2>Portfolio budget optimizer (HiGHS MILP)</h2>
            <small>
              Optimizes discrete candidate order quantities per SKU subject to
              procurement budget, warehouse capacity, MOQ, case pack, and
              minimum fill rate.
            </small>
          </div>
          <Button
            variant="primary"
            disabled={optSnap.isPending}
            onClick={() => void optSnap.execute()}
          >
            <Play />
            {optSnap.isPending ? "Solving…" : "Run Optimization"}
          </Button>
        </div>

        <div className="preset-bar">
          {PRESETS.map((p) => (
            <Button
              key={p.label}
              onClick={() => {
                setBudget(p.budget);
                setMinFillPct(p.fill);
                setTotalCap(p.cap);
                setInitDos(p.dos);
                setMoq(p.moq);
                setCasePack(p.pack);
              }}
            >
              {p.label}
            </Button>
          ))}
        </div>

        <div className="form-grid">
          <label htmlFor="opt-budget">
            Budget ($)
            <span className="param-unit">Procurement cap ≥ $0</span>
            <Input
              id="opt-budget"
              type="number"
              min={0}
              step={25}
              value={budget}
              onChange={(e) => setBudget(Math.max(0, Number(e.target.value)))}
            />
          </label>
          <label htmlFor="opt-min-fill">
            Min fill rate (%)
            <span className="param-unit">Percentage 0–100 (NOT 0.95)</span>
            <Input
              id="opt-min-fill"
              type="number"
              min={0}
              max={100}
              step={1}
              placeholder="None"
              value={minFillPct}
              onChange={(e) => setMinFillPct(e.target.value)}
            />
          </label>
          <label htmlFor="opt-total-cap">
            Total capacity
            <span className="param-unit">Optional units cap</span>
            <Input
              id="opt-total-cap"
              type="number"
              min={0}
              placeholder="Unlimited"
              value={totalCap}
              onChange={(e) => setTotalCap(e.target.value)}
            />
          </label>
          <label htmlFor="opt-max-skus">
            Max SKUs
            <span className="param-unit">1–1,000 SKUs</span>
            <Input
              id="opt-max-skus"
              type="number"
              min={1}
              max={1000}
              value={maxSkus}
              onChange={(e) =>
                setMaxSkus(Math.min(1000, Math.max(1, Number(e.target.value))))
              }
            />
          </label>
          <label htmlFor="opt-init-dos">
            Initial days of supply
            <span className="param-unit">Opening stock days</span>
            <Input
              id="opt-init-dos"
              type="number"
              min={0}
              max={90}
              value={initDos}
              onChange={(e) => setInitDos(Math.max(0, Number(e.target.value)))}
            />
          </label>
          <label htmlFor="opt-moq">
            MOQ
            <span className="param-unit">Units (0 = none)</span>
            <Input
              id="opt-moq"
              type="number"
              min={0}
              value={moq}
              onChange={(e) => setMoq(Math.max(0, Number(e.target.value)))}
            />
          </label>
          <label htmlFor="opt-case-pack">
            Case pack
            <span className="param-unit">Multiple ≥ 1</span>
            <Input
              id="opt-case-pack"
              type="number"
              min={1}
              value={casePack}
              onChange={(e) => setCasePack(Math.max(1, Number(e.target.value)))}
            />
          </label>
          <label htmlFor="opt-model">
            Forecast model
            <span className="param-unit">Optional override</span>
            <Select
              id="opt-model"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
            >
              <option value="">Default</option>
              <option value="xgb_tweedie">XGBoost (Tweedie p=1.2)</option>
              <option value="lgbm_tweedie">LightGBM (Tweedie p=1.2, optional)</option>
              <option value="seasonal_naive_7">Seasonal Naive (7d)</option>
              <option value="moving_average_28">Moving Average (28d)</option>
              <option value="seasonal_tsb_7">Seasonal TSB (7d)</option>
            </Select>
          </label>
        </div>

        <details className="advanced-params">
          <summary>Advanced cost assumptions</summary>
          <div className="form-grid">
            <label htmlFor="opt-default-price">
              Fallback retail price
              <span className="param-unit">USD (&gt; 0, used if missing)</span>
              <Input
                id="opt-default-price"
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
            <label htmlFor="opt-lost-mult">
              Lost-margin multiplier
              <span className="param-unit">Penalty factor (0–10×)</span>
              <Input
                id="opt-lost-mult"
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
            <label htmlFor="opt-gross-margin">
              Gross margin proxy
              <span className="param-unit">Fraction (0.05–0.89)</span>
              <Input
                id="opt-gross-margin"
                type="number"
                min={0.05}
                max={0.89}
                step={0.05}
                value={grossMargin}
                onChange={(e) => setGrossMargin(Number(e.target.value))}
              />
            </label>
            <label htmlFor="opt-holding-rate">
              Annual holding rate
              <span className="param-unit">Fraction of unit cost</span>
              <Input
                id="opt-holding-rate"
                type="number"
                min={0}
                max={2}
                step={0.05}
                value={holdingRate}
                onChange={(e) => setHoldingRate(Number(e.target.value))}
              />
            </label>
            <label htmlFor="opt-order-cost">
              Fixed order fee
              <span className="param-unit">USD per SKU PO</span>
              <Input
                id="opt-order-cost"
                type="number"
                min={0}
                step={0.5}
                value={orderCost}
                onChange={(e) =>
                  setOrderCost(Math.max(0, Number(e.target.value)))
                }
              />
            </label>
            <label htmlFor="opt-lead-time">
              Lead time (L)
              <span className="param-unit">Days (0–21)</span>
              <Input
                id="opt-lead-time"
                type="number"
                min={0}
                max={21}
                value={leadTime}
                onChange={(e) =>
                  setLeadTime(Math.min(21, Math.max(0, Number(e.target.value))))
                }
              />
            </label>
            <label htmlFor="opt-review-period">
              Review period (R)
              <span className="param-unit">Days (1–14)</span>
              <Input
                id="opt-review-period"
                type="number"
                min={1}
                max={14}
                value={reviewPeriod}
                onChange={(e) =>
                  setReviewPeriod(
                    Math.min(14, Math.max(1, Number(e.target.value))),
                  )
                }
              />
            </label>
          </div>
        </details>

        <SavedScenarios
          type="optimizer"
          datasetId={dataset}
          datasetVersion={verNum ?? null}
          availableModels={availableModelNames}
          currentAssumptions={{
            modelName,
            budget,
            minFillPct,
            totalCap,
            maxSkus,
            initDos,
            moq,
            casePack,
            leadTime,
            reviewPeriod,
            grossMargin,
            holdingRate,
            orderCost,
            defaultRetailPrice,
            lostMarginMultiplier,
          }}
          onLoad={(a) => {
            if (typeof a.modelName === "string") setModelName(a.modelName);
            if (typeof a.budget === "number") setBudget(a.budget);
            if (typeof a.minFillPct === "string") setMinFillPct(a.minFillPct);
            if (typeof a.totalCap === "string") setTotalCap(a.totalCap);
            if (typeof a.maxSkus === "number") setMaxSkus(a.maxSkus);
            if (typeof a.initDos === "number") setInitDos(a.initDos);
            if (typeof a.moq === "number") setMoq(a.moq);
            if (typeof a.casePack === "number") setCasePack(a.casePack);
            if (typeof a.leadTime === "number") setLeadTime(a.leadTime);
            if (typeof a.reviewPeriod === "number") setReviewPeriod(a.reviewPeriod);
            if (typeof a.grossMargin === "number") setGrossMargin(a.grossMargin);
            if (typeof a.holdingRate === "number") setHoldingRate(a.holdingRate);
            if (typeof a.orderCost === "number") setOrderCost(a.orderCost);
            if (typeof a.defaultRetailPrice === "number") setDefaultRetailPrice(a.defaultRetailPrice);
            if (typeof a.lostMarginMultiplier === "number") setLostMarginMultiplier(a.lostMarginMultiplier);
          }}
          onResetDefaults={() => {
            setModelName("");
            setBudget(250);
            setMinFillPct("");
            setTotalCap("");
            setMaxSkus(25);
            setInitDos(7);
            setMoq(0);
            setCasePack(1);
            setLeadTime(7);
            setReviewPeriod(7);
            setGrossMargin(0.3);
            setHoldingRate(0.25);
            setOrderCost(2.0);
            setDefaultRetailPrice(10.0);
            setLostMarginMultiplier(1.0);
          }}
        />

        <div className="row wrap">
          <label className="check-pill" htmlFor="opt-strict-model">
            <input
              id="opt-strict-model"
              type="checkbox"
              checked={strictModel}
              onChange={(e) => setStrictModel(e.target.checked)}
            />
            <span>Strict model (422 if unavailable)</span>
          </label>
          <label className="check-pill" htmlFor="opt-strict-horizon">
            <input
              id="opt-strict-horizon"
              type="checkbox"
              checked={strictHorizon}
              onChange={(e) => setStrictHorizon(e.target.checked)}
            />
            <span>Strict horizon (422 if extrapolated)</span>
          </label>
        </div>

        {optSnap.error && (
          <ErrorState
            error={optSnap.error}
            retry={() => void optSnap.execute()}
          />
        )}
      </Card>

      {res && used && (
        <div className={`stack${stale ? " result-stale" : ""}`}>
          {stale && (
            <div className="callout-warn row wrap" role="status">
              <AlertTriangle size={16} />
              <strong>{STALE_MSG}</strong>
              <Badge tone="warning">Outdated</Badge>
            </div>
          )}

          <small>
            <strong>Solved snapshot:</strong> budget {formatUsd(used.budget)} ·
            min fill{" "}
            {used.min_fill_rate_pct !== null
              ? `${used.min_fill_rate_pct}%`
              : "none"}{" "}
            · capacity{" "}
            {used.total_capacity !== null ? used.total_capacity : "unlimited"} ·
            max SKUs {used.max_skus} · init DOS {used.initial_days_of_supply} ·
            MOQ {used.min_order_qty}, pack {used.case_pack_size} · model{" "}
            {friendlyModelName(res.model_used)} · fallback price{" "}
            {formatUsd(used.default_retail_price)} · lost-margin{" "}
            {used.lost_margin_multiplier}×
          </small>

          {res.solution_available ? (
            <div className="callout-ok row spread wrap">
              <div className="row wrap">
                <CheckCircle2 size={18} />
                <div>
                  <strong>
                    Feasible plan verified (
                    {res.feasibility_status.replaceAll("_", " ")})
                    {stale ? " — outdated" : ""}
                  </strong>
                  {res.is_zero_order_plan && (
                    <small style={{ display: "block" }}>
                      $0 procurement is a legitimate feasible decision under the
                      current constraints (e.g., no minimum fill requirement or
                      sufficient opening stock).
                    </small>
                  )}
                </div>
              </div>
              <div className="row wrap">
                <Button
                  disabled={exportMut.isPending || stale}
                  title={stale ? STALE_MSG : undefined}
                  onClick={() =>
                    exportMut.mutate({
                      rid: res.result_id,
                      fmt: "csv",
                      mode: "actionable",
                      stale,
                    })
                  }
                >
                  <Download /> Export Order CSV
                </Button>
                <Button
                  disabled={exportMut.isPending || stale}
                  title={stale ? STALE_MSG : undefined}
                  onClick={() =>
                    exportMut.mutate({
                      rid: res.result_id,
                      fmt: "json",
                      mode: "actionable",
                      stale,
                    })
                  }
                >
                  JSON
                </Button>
              </div>
            </div>
          ) : (
            <div className="callout-error stack">
              <div className="row spread wrap">
                <div className="row wrap">
                  <XCircle size={18} />
                  <strong>
                    No actionable order plan —{" "}
                    {res.feasibility_status.replaceAll("_", " ")}
                  </strong>
                </div>
                <Button
                  disabled={exportMut.isPending || stale}
                  title={stale ? STALE_MSG : undefined}
                  onClick={() =>
                    exportMut.mutate({
                      rid: res.result_id,
                      fmt: "csv",
                      mode: "diagnostic",
                      stale,
                    })
                  }
                >
                  <Download /> Download Diagnostic CSV
                </Button>
              </div>
              <p>
                {res.diagnostics.reason ??
                  "Requested constraints could not be satisfied simultaneously on the discrete candidate grid."}
              </p>
              <Facts
                data={{
                  "Infeasibility class":
                    res.diagnostics.infeasibility_class?.replaceAll("_", " ") ??
                    "Proven infeasible",
                  "Violated constraints":
                    res.diagnostics.violated_constraints.length
                      ? res.diagnostics.violated_constraints
                          .map(constraintLabel)
                          .join(", ")
                      : "None",
                  "Max attainable fill rate":
                    res.diagnostics.max_attainable_fill_rate_within_limits != null
                      ? formatPct(
                          res.diagnostics
                            .max_attainable_fill_rate_within_limits * 100,
                          2,
                        )
                      : "Not available",
                  "Min budget for requested fill":
                    res.diagnostics.min_required_budget_for_requested_fill != null
                      ? formatUsd(
                          res.diagnostics.min_required_budget_for_requested_fill,
                        )
                      : "Not available",
                  "Capacity excess units":
                    res.diagnostics.capacity_excess_units != null
                      ? formatNum(res.diagnostics.capacity_excess_units, 1)
                      : "None",
                }}
              />
              {res.diagnostics.moq_case_pack_notes?.length ? (
                <small>
                  Notes: {res.diagnostics.moq_case_pack_notes.join(" · ")}
                </small>
              ) : null}
            </div>
          )}

          {unconstRef && (() => {
            const u = unconstRef as Record<string, unknown>;
            const uRelaxed = Array.isArray(u.relaxed_constraints)
              ? (u.relaxed_constraints as string[])
              : [];
            const uViolated = Array.isArray(u.violated_constraints)
              ? (u.violated_constraints as string[])
              : [];
            const uRelaxedMet = uRelaxed.filter((c) => {
              const lc = c.toLowerCase();
              return !uViolated.some((v) => {
                const lv = v.toLowerCase();
                if (lv === lc || lv.startsWith(lc)) return true;
                if (lc === "total_capacity" && lv.startsWith("capacity")) return true;
                if (lc === "min_portfolio_fill_rate" && lv.includes("fill")) return true;
                if (lc === "category_budgets" && lv.includes("category")) return true;
                return false;
              });
            });
            return (
              <Card className="stack">
                <div className="row spread wrap">
                  <h2>
                    Unconstrained reference (separate from constrained methods)
                  </h2>
                  <Badge tone="info">Relaxed budget &amp; capacity</Badge>
                </div>
                <Facts
                  data={{
                    "Expected relevant cost": formatUsd(
                      Number(u.expected_relevant_cost ?? 0),
                    ),
                    "Procurement spend": formatUsd(
                      Number(u.budget_utilized ?? u.total_spend ?? 0),
                    ),
                    "Expected fill rate":
                      u.expected_fill_rate != null
                        ? formatPct(Number(u.expected_fill_rate) * 100, 2)
                        : "—",
                    ...(u.additional_funding_required != null &&
                    Number(u.additional_funding_required) > 0
                      ? {
                          "Additional funding required": formatUsd(
                            Number(u.additional_funding_required),
                          ),
                        }
                      : {}),
                    ...(uViolated.length > 0
                      ? {
                          "Violated constraints": uViolated
                            .map(constraintLabel)
                            .join(", "),
                        }
                      : { "Violated constraints": "None (meets all user limits)" }),
                    ...(uRelaxedMet.length > 0
                      ? {
                          "Structurally relaxed (already met)": uRelaxedMet
                            .map(constraintLabel)
                            .join(", "),
                        }
                      : {}),
                  }}
                />
              </Card>
            );
          })()}

          <div className="metrics-grid-2">
            <Card className={!res.solution_available ? "chart-infeasible" : ""}>
              {!res.solution_available && (
                <div className="row spread wrap" style={{ marginBottom: 6 }}>
                  <Badge tone="negative">Non-actionable preview</Badge>
                  <small>Constraints infeasible — do not execute</small>
                </div>
              )}
              <EChartBox
                title={
                  res.solution_available
                    ? "Constrained Method Cost (USD)"
                    : "Method Cost Preview (USD · Infeasible)"
                }
                option={costOption}
                empty={!constrainedEntries.length}
              />
            </Card>
            <Card className={!res.solution_available ? "chart-infeasible" : ""}>
              {!res.solution_available && (
                <div className="row spread wrap" style={{ marginBottom: 6 }}>
                  <Badge tone="negative">Non-actionable preview</Badge>
                  <small>Constraints infeasible — do not execute</small>
                </div>
              )}
              <EChartBox
                title={
                  res.solution_available
                    ? "Constrained Method Fill Rate (%)"
                    : "Method Fill Rate Preview (% · Infeasible)"
                }
                option={fillOption}
                empty={!constrainedEntries.length}
              />
            </Card>
          </div>

          {(res.optimization.tradeoff_curve?.length ?? 0) > 0 && (
            <Card>
              <EChartBox
                title="Budget vs Expected Relevant Cost Trade-Off"
                option={curveOption}
              />
            </Card>
          )}

          {res.solution_available && (() => {
            const totalSpend = res.recommendations.reduce(
              (acc, r) => acc + Number(r.estimated_spend ?? 0),
              0,
            );
            const remaining = Math.max(0, used.budget - totalSpend);
            const utilPct =
              used.budget > 0 ? Math.min(100, (totalSpend / used.budget) * 100) : 0;
            const statusOf = (r: (typeof res.recommendations)[number]) => {
              if (r.allocation_status) return r.allocation_status;
              const q = Number(r.order_qty ?? 0);
              const d = Number(r.deferred_qty ?? 0);
              if (q > 0 && d <= 1e-6) return "funded";
              if (q > 0 && d > 1e-6) return "partial";
              if (q <= 0 && d > 1e-6) return "deferred";
              return "no_order_needed";
            };
            const fullyFunded = res.recommendations.filter(
              (r) => statusOf(r) === "funded",
            ).length;
            const partialSkus = res.recommendations.filter(
              (r) => statusOf(r) === "partial",
            ).length;
            const fullyDeferred = res.recommendations.filter(
              (r) => statusOf(r) === "deferred",
            ).length;
            const noOrderNeeded = res.recommendations.filter(
              (r) => statusOf(r) === "no_order_needed",
            ).length;
            const milp = res.optimization.methods.milp_highs as
              | Record<string, unknown>
              | undefined;
            return (
              <div className="metrics">
                <Card className="tabular-nums">
                  <small>Allocated Spend</small>
                  <div className="kpi">{formatUsd(totalSpend)}</div>
                  <small>Budget {formatUsd(used.budget)} ({utilPct.toFixed(1)}% used)</small>
                </Card>
                <Card className="tabular-nums">
                  <small>Remaining Budget</small>
                  <div className="kpi">{formatUsd(remaining)}</div>
                  <small>
                    {fullyFunded} funded · {partialSkus} partial · {fullyDeferred} deferred
                    {noOrderNeeded > 0 ? ` · ${noOrderNeeded} no order` : ""}
                  </small>
                </Card>
                <Card className="tabular-nums">
                  <small>Expected Fill Rate</small>
                  <div className="kpi">
                    {milp?.expected_fill_rate != null
                      ? formatPct(Number(milp.expected_fill_rate) * 100, 2)
                      : "—"}
                  </div>
                  <small>MILP Optimizer (HiGHS)</small>
                </Card>
                <Card className="tabular-nums">
                  <small>Optimality Gap / Time</small>
                  <div className="kpi">
                    {milp?.mip_gap != null
                      ? `${(Number(milp.mip_gap) * 100).toFixed(3)}%`
                      : "—"}
                  </div>
                  <small>
                    Solve time:{" "}
                    {milp?.solve_time_sec != null
                      ? `${Number(milp.solve_time_sec).toFixed(2)}s`
                      : "—"}
                  </small>
                </Card>
              </div>
            );
          })()}

          {res.solution_available && (
            <Card className="stack">
              <div className="row spread wrap">
                <h2>
                  Recommended order allocations
                  {stale ? " (Outdated — recalculate before ordering)" : ""}
                </h2>
                <small>
                  {plural(res.recommendations.length, "SKU")} ·{" "}
                  {plural(res.protection_days, "day")} protection period · Model:{" "}
                  {friendlyModelName(res.model_used)}
                </small>
              </div>
              <DataTable
                id="optimizer-recs"
                density={density}
                exportDisabled={stale}
                exportDisabledReason={STALE_MSG}
                data={res.recommendations}
                columns={[
                  {
                    id: "sku",
                    header: "Store · SKU",
                    accessorFn: (r) => `${r.store_id} · ${r.item_id}`,
                    size: 185,
                  },
                  { accessorKey: "category", header: "Category", size: 96 },
                  {
                    accessorKey: "opening_inventory",
                    header: "Opening",
                    size: 74,
                    cell: ({ row }) =>
                      formatNum(row.original.opening_inventory, 0),
                  },
                  {
                    accessorKey: "expected_demand_p",
                    header: "Exp. Dem.",
                    size: 80,
                    cell: ({ row }) =>
                      formatNum(row.original.expected_demand_p, 1),
                  },
                  {
                    accessorKey: "unit_cost",
                    header: "Unit Cost",
                    size: 78,
                    cell: ({ row }) =>
                      row.original.unit_cost != null
                        ? formatUsd(row.original.unit_cost)
                        : "—",
                  },
                  {
                    id: "allocation_status",
                    header: "Status",
                    size: 112,
                    accessorFn: (r) => {
                      const st =
                        r.allocation_status ??
                        (Number(r.order_qty ?? 0) > 0 && Number(r.deferred_qty ?? 0) <= 1e-6
                          ? "funded"
                          : Number(r.order_qty ?? 0) > 0 && Number(r.deferred_qty ?? 0) > 1e-6
                            ? "partial"
                            : Number(r.order_qty ?? 0) <= 0 && Number(r.deferred_qty ?? 0) > 1e-6
                              ? "deferred"
                              : "no_order_needed");
                      if (st === "funded") return "Fully funded";
                      if (st === "partial") return "Partially funded";
                      if (st === "deferred") return "Fully deferred";
                      return "No order needed";
                    },
                    cell: ({ row }) => {
                      const r = row.original;
                      const st =
                        r.allocation_status ??
                        (Number(r.order_qty ?? 0) > 0 && Number(r.deferred_qty ?? 0) <= 1e-6
                          ? "funded"
                          : Number(r.order_qty ?? 0) > 0 && Number(r.deferred_qty ?? 0) > 1e-6
                            ? "partial"
                            : Number(r.order_qty ?? 0) <= 0 && Number(r.deferred_qty ?? 0) > 1e-6
                              ? "deferred"
                              : "no_order_needed");
                      if (st === "funded")
                        return <Badge tone="positive">Funded</Badge>;
                      if (st === "partial")
                        return <Badge tone="warning">Partial</Badge>;
                      if (st === "deferred")
                        return <Badge tone="negative">Deferred</Badge>;
                      return <Badge tone="info">No order</Badge>;
                    },
                  },
                  {
                    accessorKey: "order_qty",
                    header: "Order Qty",
                    size: 80,
                    cell: ({ row }) => (
                      <strong>{formatNum(row.original.order_qty, 0)}</strong>
                    ),
                  },
                  {
                    accessorKey: "deferred_qty",
                    header: "Deferred Qty",
                    size: 92,
                    cell: ({ row }) =>
                      row.original.deferred_qty != null
                        ? formatNum(row.original.deferred_qty, 1)
                        : "—",
                  },
                  {
                    accessorKey: "estimated_spend",
                    header: "Est. Spend",
                    size: 88,
                    cell: ({ row }) =>
                      formatUsd(row.original.estimated_spend),
                  },
                  {
                    accessorKey: "allocation_reason",
                    header: "Reason",
                    size: 170,
                    cell: ({ row }) => (
                      <small>{row.original.allocation_reason ?? "—"}</small>
                    ),
                  },
                ]}
              />
            </Card>
          )}

          <Card className="stack">
            <small>{res.assumptions_disclosure}</small>
            <details>
              <summary>Solver Diagnostics &amp; Technical Details</summary>
              <Facts
                data={{
                  "Solver status": res.diagnostics.solver_status,
                  "Independent verification": res.diagnostics
                    .independent_verification_passed
                    ? "Passed"
                    : "Not passed",
                  "Model used": friendlyModelName(res.model_used),
                }}
              />
              {exportMut.error && (
                <p role="alert" className="negative">
                  {exportMut.error.message}
                </p>
              )}
            </details>
          </Card>
        </div>
      )}
    </div>
  );
}
