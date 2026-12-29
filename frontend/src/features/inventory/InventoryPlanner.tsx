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
  Tabs,
} from "../../components/ui";
import { Facts } from "../../components/feedback/Records";
import { DataTable } from "../../components/tables/DataTable";
import { EChartBox } from "../../components/charts/EChartBox";
import { SkuPicker } from "../../components/ui/SkuPicker";
import { SavedScenarios } from "../../components/ui/SavedScenarios";
import { saveFile } from "../../lib/csv";
import {
  formatNum,
  formatPct,
  formatUsd,
  friendlyModelName,
  plural,
} from "../../lib/format";
import type { RecommendResponse, SimulateResponse } from "../../types/phase5b";

const STALE_MSG = "Inputs changed. Recalculate to update these results.";

const MODEL_OPTIONS = [
  "",
  "xgb_tweedie",
  "lgbm_tweedie",
  "seasonal_naive_7",
  "moving_average_28",
  "seasonal_tsb_7",
  "tsb_intermittent",
  "croston_sba",
  "last_value_naive",
] as const;

type SharedParams = {
  mode: "lost_sales" | "backorder";
  lead_time_days: number;
  review_period_days: number;
  target_service_level: number;
  target_fill_rate: number;
  assumed_gross_margin: number;
  annual_holding_rate: number;
  fixed_ordering_cost: number;
  lost_margin_multiplier: number;
  default_retail_price: number;
  min_order_qty: number;
  case_pack_size: number;
  max_storage_capacity: number | null;
};

type RecSnapParams = {
  dataset: string;
  version: number | null;
  store_id: string | null;
  item_id: string | null;
  model_name: string | null;
  strict_model: boolean;
  strict_horizon: boolean;
  current_inventory: number;
  outstanding_orders: number;
  params: SharedParams;
};

type SimSnapParams = {
  dataset: string;
  version: number | null;
  model_name: string | null;
  eval_days: number;
  initial_days_of_supply: number;
  strict_model: boolean;
  params: SharedParams;
};

function formatSnapCap(cap: number | null): string {
  return cap === null ? "unlimited" : `${cap} units`;
}

function simPolicyDisplayName(policyKey: string, sim: SimulateResponse): string {
  if (
    sim.fallback_used &&
    (policyKey === "lgbm_forecast_driven" || policyKey === "lgbm_uncertainty_aware")
  ) {
    const base = friendlyModelName(sim.model_used);
    return policyKey === "lgbm_forecast_driven"
      ? `${base} Forecast-Driven (R,S)`
      : `${base} Uncertainty-Aware (Fallback)`;
  }
  return friendlyModelName(policyKey);
}

export function InventoryPlanner() {
  const { dataset, version, density } = useApp();
  const isMobile = useMedia("(max-width: 639px)");
  const verNum = version ? Number(version) : undefined;
  const scopeKey = `${dataset}@${version || "latest"}`;
  const [activeTab, setActiveTab] = useState("SKU Planner");

  const {
    skuChoice,
    urlModel,
    partialUrlSku,
    setSkuInUrl,
    setModelInUrl,
    buildWorkspaceHref,
  } = useUrlSkuContext(dataset, version);

  // Shared inventory params (units match backend schema explicitly)
  const [modelName, setModelName] = useState(urlModel);
  const [strictModel, setStrictModel] = useState(false);
  const [strictHorizon, setStrictHorizon] = useState(false);
  const [mode, setMode] = useState<"lost_sales" | "backorder">("lost_sales");
  const [leadTime, setLeadTime] = useState(7);
  const [reviewPeriod, setReviewPeriod] = useState(7);
  const [targetSL, setTargetSL] = useState(0.9);
  const [targetFR, setTargetFR] = useState(0.95);
  const [grossMargin, setGrossMargin] = useState(0.3);
  const [holdingRate, setHoldingRate] = useState(0.25);
  const [orderCost, setOrderCost] = useState(2.0);
  const [defaultRetailPrice, setDefaultRetailPrice] = useState(10.0);
  const [lostMarginMultiplier, setLostMarginMultiplier] = useState(1.0);
  const [moq, setMoq] = useState(0);
  const [casePack, setCasePack] = useState(1);
  const [maxCap, setMaxCap] = useState("");

  // SKU planner state
  const [onHand, setOnHand] = useState(10);
  const [onOrder, setOnOrder] = useState(0);

  // Simulation state
  const [evalDays, setEvalDays] = useState(14);
  const [initDos, setInitDos] = useState(14);

  const setSkuAndUrl = setSkuInUrl;
  const handleModelChange = (nextModel: string) => {
    setModelName(nextModel);
    setModelInUrl(nextModel);
  };

  const protectionDays = reviewPeriod + Math.max(leadTime - 1, 0);
  const pInvalid = protectionDays > 28;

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

  const sharedParams: SharedParams = useMemo(
    () => ({
      mode,
      lead_time_days: leadTime,
      review_period_days: reviewPeriod,
      target_service_level: targetSL,
      target_fill_rate: targetFR,
      assumed_gross_margin: grossMargin,
      annual_holding_rate: holdingRate,
      fixed_ordering_cost: orderCost,
      lost_margin_multiplier: lostMarginMultiplier,
      default_retail_price: defaultRetailPrice,
      min_order_qty: moq,
      case_pack_size: Math.max(1, casePack),
      max_storage_capacity: maxCap.trim() === "" ? null : Number(maxCap),
    }),
    [
      mode,
      leadTime,
      reviewPeriod,
      targetSL,
      targetFR,
      grossMargin,
      holdingRate,
      orderCost,
      lostMarginMultiplier,
      defaultRetailPrice,
      moq,
      casePack,
      maxCap,
    ],
  );

  const chosenSku = useMemo(
    () =>
      skuChoice
        ? ([skuChoice.store_id, skuChoice.item_id] as [string, string])
        : null,
    [skuChoice],
  );

  const recParams: RecSnapParams = useMemo(
    () => ({
      dataset,
      version: verNum ?? null,
      store_id: chosenSku?.[0] ?? null,
      item_id: chosenSku?.[1] ?? null,
      model_name: modelName || null,
      strict_model: strictModel,
      strict_horizon: strictHorizon,
      current_inventory: onHand,
      outstanding_orders: onOrder,
      params: sharedParams,
    }),
    [
      dataset,
      verNum,
      chosenSku,
      modelName,
      strictModel,
      strictHorizon,
      onHand,
      onOrder,
      sharedParams,
    ],
  );

  const runRecommend = useCallback(
    (p: RecSnapParams, signal: AbortSignal): Promise<RecommendResponse> =>
      api.recommend(
        p.dataset,
        {
          version: p.version,
          store_id: p.store_id,
          item_id: p.item_id,
          model_name: p.model_name as never,
          strict_model: p.strict_model,
          strict_horizon: p.strict_horizon,
          current_inventory: p.current_inventory,
          outstanding_orders: p.outstanding_orders,
          params: p.params,
        },
        signal,
      ),
    [],
  );

  const recSnap = useCalculationSnapshot<RecSnapParams, RecommendResponse>({
    scopeKey,
    artifactKey,
    currentParams: recParams,
    runFn: runRecommend,
  });

  const simParams: SimSnapParams = useMemo(
    () => ({
      dataset,
      version: verNum ?? null,
      model_name: modelName || null,
      eval_days: evalDays,
      initial_days_of_supply: initDos,
      strict_model: strictModel,
      params: sharedParams,
    }),
    [dataset, verNum, modelName, evalDays, initDos, strictModel, sharedParams],
  );

  const runSimulate = useCallback(
    (p: SimSnapParams, signal: AbortSignal): Promise<SimulateResponse> =>
      api.simulate(
        p.dataset,
        {
          version: p.version,
          model_name: p.model_name as never,
          eval_days: p.eval_days,
          initial_days_of_supply: p.initial_days_of_supply,
          strict_model: p.strict_model,
          params: p.params,
        },
        signal,
      ),
    [],
  );

  const simSnap = useCalculationSnapshot<SimSnapParams, SimulateResponse>({
    scopeKey,
    artifactKey,
    currentParams: simParams,
    runFn: runSimulate,
  });

  const exportMut = useMutation({
    mutationFn: async ({
      rid,
      fmt,
      stale,
    }: {
      rid: string;
      fmt: "csv" | "json";
      stale: boolean;
    }) => {
      if (stale) throw new Error(STALE_MSG);
      saveFile(`inventory_${rid}.${fmt}`, await api.exportResult(rid, fmt));
    },
  });

  const rec: RecommendResponse | undefined = recSnap.data;
  const recUsed = recSnap.snapshot;
  const sim: SimulateResponse | undefined = simSnap.data;
  const simUsed = simSnap.snapshot;

  const compOption: EChartsCoreOption = useMemo(() => {
    if (!rec || !recUsed) return {};
    const expD = Number(
      rec.plan.expected_protection_demand ??
        rec.plan.expected_demand ??
        rec.plan.expected_demand_p ??
        0,
    );
    const ss = Number(rec.plan.safety_stock ?? 0);
    const ordQ = Number(rec.plan.recommended_order_qty ?? 0);
    return {
      grid: {
        left: isMobile ? 96 : 130,
        right: 24,
        top: 24,
        bottom: 40,
      },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, confine: true },
      legend: { top: 0, type: "scroll" },
      xAxis: { type: "value", name: "Units" },
      yAxis: {
        type: "category",
        data: ["Target Position", "Current + Order"],
      },
      series: [
        {
          name: "Expected Demand",
          type: "bar",
          stack: "pos",
          data: [round2(expD), 0],
          color: "#1D4ED8",
        },
        {
          name: "Safety Stock",
          type: "bar",
          stack: "pos",
          data: [round2(ss), 0],
          color: "#7C3AED",
        },
        {
          name: "On-Hand",
          type: "bar",
          stack: "pos",
          data: [0, round2(recUsed.current_inventory)],
          color: "#475569",
        },
        {
          name: "In-Transit",
          type: "bar",
          stack: "pos",
          data: [0, round2(recUsed.outstanding_orders)],
          color: "#B45309",
        },
        {
          name: "Recommended Order",
          type: "bar",
          stack: "pos",
          data: [0, round2(ordQ)],
          color: "#0F766E",
        },
      ],
    };
  }, [rec, recUsed, isMobile]);

  const simCostOption: EChartsCoreOption = useMemo(() => {
    if (!sim) return {};
    const names = Object.keys(sim.policies);
    const labels = names.map((n) => simPolicyDisplayName(n, sim));
    return {
      legend: { top: 0, type: "scroll" },
      grid: {
        left: isMobile ? 48 : 64,
        right: 20,
        top: 56,
        bottom: isMobile ? 58 : 62,
      },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, confine: true },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: {
          interval: 0,
          rotate: isMobile ? 25 : 15,
          fontSize: isMobile ? 10 : 11,
        },
      },
      yAxis: { type: "value", name: "USD ($)", nameGap: 14 },
      series: [
        {
          name: "Holding Cost",
          type: "bar",
          stack: "cost",
          color: "#1D4ED8",
          data: names.map((n) => round2(Number(sim.policies[n].holding_cost ?? 0))),
        },
        {
          name: "Ordering Cost",
          type: "bar",
          stack: "cost",
          color: "#7C3AED",
          data: names.map((n) => round2(Number(sim.policies[n].ordering_cost ?? 0))),
        },
        {
          name: "Shortage / Backorder Cost",
          type: "bar",
          stack: "cost",
          color: "#B91C1C",
          data: names.map((n) =>
            round2(
              Number(sim.policies[n].stockout_cost ?? 0) +
                Number(sim.policies[n].backorder_cost ?? 0),
            ),
          ),
        },
      ],
    };
  }, [sim, isMobile]);

  const simServiceOption: EChartsCoreOption = useMemo(() => {
    if (!sim) return {};
    const names = Object.keys(sim.policies);
    const labels = names.map((n) => simPolicyDisplayName(n, sim));
    return {
      legend: { top: 0, type: "scroll" },
      grid: {
        left: isMobile ? 46 : 56,
        right: 20,
        top: 40,
        bottom: isMobile ? 58 : 62,
      },
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, confine: true },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: {
          interval: 0,
          rotate: isMobile ? 25 : 15,
          fontSize: isMobile ? 10 : 11,
        },
      },
      yAxis: { type: "value", max: 100, name: "%" },
      series: [
        {
          name: "Fill Rate (%)",
          type: "bar",
          color: "#0F766E",
          data: names.map((n) =>
            round2(Number(sim.policies[n].fill_rate ?? 0) * 100),
          ),
        },
        {
          name: "Cycle Service Level (%)",
          type: "bar",
          color: "#15803D",
          data: names.map((n) =>
            round2(Number(sim.policies[n].cycle_service_level ?? 0) * 100),
          ),
        },
      ],
    };
  }, [sim, isMobile]);

  if (!dataset) {
    return (
      <EmptyState title="Select a dataset to plan inventory">
        <p>
          Choose an uploaded dataset from the top bar, or import data in{" "}
          <Link to="/datasets">Datasets</Link>.
        </p>
      </EmptyState>
    );
  }

  const tabs = [
    {
      label: "SKU Planner",
      content: (
        <div className="stack">
          <Card className="stack">
            <div className="row spread wrap">
              <div>
                <h2>Single-SKU replenishment calculator</h2>
                <small>
                  Computes protection period{" "}
                  <strong>
                    P = R + max(L − 1, 0) = {plural(protectionDays, "day")}
                  </strong>{" "}
                  using current inventory position and MOQ / case-pack / capacity
                  constraints.
                </small>
              </div>
              <Button
                variant="primary"
                disabled={recSnap.isPending || pInvalid}
                onClick={() => void recSnap.execute()}
              >
                <Play />
                {recSnap.isPending ? "Calculating…" : "Calculate Order"}
              </Button>
            </div>
            <div className="form-grid">
              <SkuPicker
                datasetId={dataset}
                version={verNum}
                value={skuChoice}
                onChange={setSkuAndUrl}
                idPrefix="inv-sku"
              />
              <label htmlFor="inv-on-hand">
                Opening on-hand
                <span className="param-unit">Physical units</span>
                <Input
                  id="inv-on-hand"
                  type="number"
                  min={0}
                  value={onHand}
                  onChange={(e) => setOnHand(Math.max(0, Number(e.target.value)))}
                />
              </label>
              <label htmlFor="inv-on-order">
                Outstanding POs
                <span className="param-unit">In-transit units</span>
                <Input
                  id="inv-on-order"
                  type="number"
                  min={0}
                  value={onOrder}
                  onChange={(e) =>
                    setOnOrder(Math.max(0, Number(e.target.value)))
                  }
                />
              </label>
            </div>
            {recSnap.error && (
              <ErrorState
                error={recSnap.error}
                retry={() => void recSnap.execute()}
              />
            )}
          </Card>

          {rec && recUsed && (
            <div className={`stack${recSnap.isStale ? " result-stale" : ""}`}>
              {recSnap.isStale && (
                <div className="callout-warn row wrap" role="status">
                  <AlertTriangle size={16} />
                  <strong>{STALE_MSG}</strong>
                  <Badge tone="warning">Outdated</Badge>
                </div>
              )}
              {rec.fallback_used && (
                <div className="callout-warn row wrap">
                  <AlertTriangle size={16} />
                  <span>
                    <strong>Model fallback used:</strong>{" "}
                    {friendlyModelName(rec.model_used)}.{" "}
                    {String(rec.forecast_metadata.fallback_reason ?? "")}
                  </span>
                </div>
              )}
              {rec.plan.capacity_clamped && (
                <div className="callout-warn">
                  <strong>Storage capacity clamp applied:</strong> shortage
                  probability rose from{" "}
                  {formatPct(
                    Number(rec.plan.shortage_prob_after_order_pre_cap ?? 0) * 100,
                    1,
                  )}{" "}
                  to{" "}
                  {formatPct(
                    Number(rec.plan.shortage_prob_after_order ?? 0) * 100,
                    1,
                  )}{" "}
                  after respecting storage limits.
                </div>
              )}
              <small>
                <strong>Calculated for snapshot:</strong> {rec.store_id} ·{" "}
                {rec.item_id} (
                {rec.selection_rule === "explicit_selection"
                  ? "explicit"
                  : "highest observed volume"}
                ) · model {friendlyModelName(rec.model_used)} · L=
                {recUsed.params.lead_time_days}d, R=
                {recUsed.params.review_period_days}d (P={rec.protection_days}d) ·
                on-hand {recUsed.current_inventory}, on-order{" "}
                {recUsed.outstanding_orders} · cap{" "}
                {formatSnapCap(recUsed.params.max_storage_capacity)} · MOQ{" "}
                {recUsed.params.min_order_qty}, pack{" "}
                {recUsed.params.case_pack_size} · margin{" "}
                {Math.round(recUsed.params.assumed_gross_margin * 100)}% ·
                fallback price{" "}
                {formatUsd(recUsed.params.default_retail_price)} · lost-margin{" "}
                {recUsed.params.lost_margin_multiplier}×
              </small>
              <div className="metrics">
                <Card className="tabular-nums">
                  <small>
                    Recommended Order Quantity
                    {recSnap.isStale ? " (Outdated)" : ""}
                  </small>
                  <div className="kpi">
                    {formatNum(rec.plan.recommended_order_qty, 0)} units
                  </div>
                  <small>
                    {rec.store_id} · {rec.item_id}
                  </small>
                </Card>
                <Card className="tabular-nums">
                  <small>Expected Demand ({rec.protection_days}d)</small>
                  <div className="kpi">
                    {formatNum(
                      Number(
                        rec.plan.expected_protection_demand ??
                          rec.plan.expected_demand ??
                          rec.plan.expected_demand_p ??
                          0,
                      ),
                      2,
                    )}
                  </div>
                  <small>Model: {friendlyModelName(rec.model_used)}</small>
                </Card>
                <Card className="tabular-nums">
                  <small>Safety Stock Buffer</small>
                  <div className="kpi">
                    {formatNum(Number(rec.plan.safety_stock ?? 0), 2)}
                  </div>
                  <small>
                    Post-order shortage prob:{" "}
                    {formatPct(
                      Number(rec.plan.shortage_prob_after_order ?? 0) * 100,
                      1,
                    )}
                  </small>
                </Card>
                <Card className="tabular-nums">
                  <small>Retail Price Proxy</small>
                  <div className="kpi">{formatUsd(rec.retail_price_used)}</div>
                  <small>
                    Est. unit cost (margin{" "}
                    {Math.round(recUsed.params.assumed_gross_margin * 100)}%):{" "}
                    {formatUsd(
                      rec.retail_price_used *
                        (1 - recUsed.params.assumed_gross_margin),
                    )}
                  </small>
                </Card>
              </div>
              <Card className="stack">
                {(() => {
                  const steps = rec.plan.calculation_steps as
                    | Record<string, unknown>
                    | undefined;
                  if (!steps) return null;
                  const binds = Array.isArray(steps.binding_constraints)
                    ? (steps.binding_constraints as string[])
                    : [];
                  return (
                    <div className="stack">
                      <div className="row spread wrap">
                        <h2>Why this order?</h2>
                        <div className="row wrap" style={{ gap: 6 }}>
                          {binds.map((b) => (
                            <Badge key={b} tone={b === "max_storage_capacity" ? "warning" : "info"}>
                              {b.replaceAll("_", " ")}
                            </Badge>
                          ))}
                          <Link
                            className="link"
                            to={buildWorkspaceHref("/forecasting", {
                              store_id: rec.store_id,
                              item_id: rec.item_id,
                              model: rec.model_used,
                            })}
                          >
                            View forecast →
                          </Link>
                          <Link
                            className="link"
                            to={buildWorkspaceHref("/risk", {
                              store_id: rec.store_id,
                              item_id: rec.item_id,
                              model: rec.model_used,
                            })}
                          >
                            Stress-test →
                          </Link>
                        </div>
                      </div>
                      <div className="order-steps-grid tabular-nums">
                        <div className="order-step">
                          <small>1. Expected Demand (P={rec.protection_days}d)</small>
                          <strong>{formatNum(Number(steps.expected_protection_demand ?? 0), 2)}</strong>
                        </div>
                        <div className="order-step">
                          <small>2. + Safety Stock</small>
                          <strong>{formatNum(Number(steps.safety_stock ?? 0), 2)}</strong>
                        </div>
                        {steps.signed_target_adjustment != null && (
                          <div className="order-step">
                            <small>
                              2b. Target Adj. (
                              {steps.selected_target_source === "fill_rate"
                                ? "fill rate"
                                : steps.selected_target_source === "cycle_service_level"
                                  ? "cycle SL"
                                  : "tied"}
                              )
                            </small>
                            <strong>
                              {Number(steps.signed_target_adjustment) >= 0 ? "+" : ""}
                              {formatNum(Number(steps.signed_target_adjustment), 4)}
                            </strong>
                          </div>
                        )}
                        <div className="order-step">
                          <small>3. − Inventory Position</small>
                          <strong>{formatNum(Number(steps.inventory_position ?? 0), 2)}</strong>
                        </div>
                        <div className="order-step">
                          <small>4. Preliminary Order</small>
                          <strong>{formatNum(Number(steps.preliminary_order_qty ?? 0), 2)}</strong>
                        </div>
                        <div className="order-step">
                          <small>5. After MOQ → Pack</small>
                          <strong>
                            {formatNum(Number(steps.after_moq_qty ?? 0), 0)} →{" "}
                            {formatNum(Number(steps.after_case_pack_qty ?? 0), 0)}
                          </strong>
                        </div>
                        <div className="order-step order-step-final">
                          <small>6. Final Recommended Order</small>
                          <strong>
                            {formatNum(Number(steps.recommended_order_qty ?? 0), 0)} units (
                            {formatUsd(Number(steps.estimated_procurement_spend ?? 0))})
                          </strong>
                        </div>
                      </div>
                      {steps.order_up_to_cycle_sl != null && (
                        <small>
                          Target basis:{" "}
                          {steps.selected_target_source === "fill_rate"
                            ? "Fill-rate target"
                            : steps.selected_target_source === "cycle_service_level"
                              ? "Cycle service level target"
                              : "Cycle SL and fill-rate targets tied"}{" "}
                          (cycle SL S={formatNum(Number(steps.order_up_to_cycle_sl), 4)}
                          {steps.order_up_to_fill_rate != null
                            ? `, fill-rate S=${formatNum(Number(steps.order_up_to_fill_rate), 4)}`
                            : ""}
                          , selected S={formatNum(Number(steps.target_order_up_to ?? 0), 4)}).
                        </small>
                      )}
                    </div>
                  );
                })()}
                <EChartBox
                  title="Inventory Position Composition"
                  option={compOption}
                  height={240}
                />
                <div className="row spread wrap">
                  <small>{rec.assumptions_disclosure}</small>
                  <div className="row wrap">
                    <Button
                      disabled={recSnap.isStale || exportMut.isPending}
                      title={recSnap.isStale ? STALE_MSG : undefined}
                      onClick={() =>
                        exportMut.mutate({
                          rid: rec.result_id,
                          fmt: "csv",
                          stale: recSnap.isStale,
                        })
                      }
                    >
                      <Download /> CSV
                    </Button>
                    <Button
                      disabled={recSnap.isStale || exportMut.isPending}
                      title={recSnap.isStale ? STALE_MSG : undefined}
                      onClick={() =>
                        exportMut.mutate({
                          rid: rec.result_id,
                          fmt: "json",
                          stale: recSnap.isStale,
                        })
                      }
                    >
                      JSON
                    </Button>
                  </div>
                </div>
                <details>
                  <summary>Technical Details</summary>
                  <Facts data={rec.plan} />
                </details>
              </Card>
            </div>
          )}
        </div>
      ),
    },
    {
      label: "Policy Simulation",
      content: (
        <div className="stack">
          <Card className="stack">
            <div className="row spread wrap">
              <div>
                <h2>Causal historical replenishment simulation</h2>
                <small>
                  Defaults match training (<code>14d</code>). Compares policies
                  using matched demand, opening stock, lead time, and costs.
                </small>
              </div>
              <Button
                variant="primary"
                disabled={simSnap.isPending || pInvalid}
                onClick={() => void simSnap.execute()}
              >
                <Play />
                {simSnap.isPending ? "Simulating…" : "Run Simulation"}
              </Button>
            </div>
            <div className="form-grid">
              <label htmlFor="sim-eval-days">
                Evaluation window
                <span className="param-unit">Days (7–112)</span>
                <Input
                  id="sim-eval-days"
                  type="number"
                  min={7}
                  max={112}
                  value={evalDays}
                  onChange={(e) =>
                    setEvalDays(Math.min(112, Math.max(7, Number(e.target.value))))
                  }
                />
              </label>
              <label htmlFor="sim-init-dos">
                Initial days of supply
                <span className="param-unit">Opening stock multiplier</span>
                <Input
                  id="sim-init-dos"
                  type="number"
                  min={0}
                  max={90}
                  value={initDos}
                  onChange={(e) =>
                    setInitDos(Math.min(90, Math.max(0, Number(e.target.value))))
                  }
                />
              </label>
            </div>
            {simSnap.error && (
              <ErrorState
                error={simSnap.error}
                retry={() => void simSnap.execute()}
              />
            )}
          </Card>

          {sim && simUsed && (
            <div className={`stack${simSnap.isStale ? " result-stale" : ""}`}>
              {simSnap.isStale && (
                <div className="callout-warn row wrap" role="status">
                  <AlertTriangle size={16} />
                  <strong>{STALE_MSG}</strong>
                  <Badge tone="warning">Outdated</Badge>
                </div>
              )}
              {sim.fallback_used && (
                <div className="callout-warn stack">
                  <div className="row wrap">
                    <AlertTriangle size={16} />
                    <strong>
                      Fallback used: {friendlyModelName(sim.model_used)}
                    </strong>
                    {sim.model_requested && (
                      <Badge tone="warning">
                        Requested: {friendlyModelName(sim.model_requested)}
                      </Badge>
                    )}
                  </div>
                  <small>{sim.fallback_reason}</small>
                </div>
              )}
              {sim.prediction_boundary_padded && sim.prediction_boundary_note && (
                <div className="callout-info">
                  <strong>Boundary disclosure:</strong>{" "}
                  {sim.prediction_boundary_note}
                </div>
              )}
              <small>
                <strong>Simulated snapshot:</strong> {simUsed.eval_days}d window
                · initial DOS {simUsed.initial_days_of_supply} · model{" "}
                {friendlyModelName(sim.model_used)} · L=
                {simUsed.params.lead_time_days}d, R=
                {simUsed.params.review_period_days}d · cap{" "}
                {formatSnapCap(simUsed.params.max_storage_capacity)} · fallback
                price {formatUsd(simUsed.params.default_retail_price)} ·
                lost-margin {simUsed.params.lost_margin_multiplier}×
              </small>
              <div className="metrics-grid-2">
                <Card>
                  <EChartBox
                    title="Total Relevant Cost Breakdown (USD)"
                    option={simCostOption}
                  />
                </Card>
                <Card>
                  <EChartBox
                    title="Service Performance (%)"
                    option={simServiceOption}
                  />
                </Card>
              </div>
              <Card className="stack">
                <div className="row spread wrap">
                  <div>
                    <h2>
                      Policy comparison
                      {simSnap.isStale ? " (Outdated)" : ""}
                    </h2>
                    <small>
                      Window: {sim.eval_start_date} – {sim.eval_end_date} (
                      {plural(sim.eval_days, "day")} ·{" "}
                      {plural(sim.n_skus, "series", "series")}) · Origin:{" "}
                      {sim.prediction_origin}
                    </small>
                  </div>
                  <div className="row wrap">
                    <Button
                      disabled={simSnap.isStale || exportMut.isPending}
                      title={simSnap.isStale ? STALE_MSG : undefined}
                      onClick={() =>
                        exportMut.mutate({
                          rid: sim.result_id,
                          fmt: "csv",
                          stale: simSnap.isStale,
                        })
                      }
                    >
                      <Download /> CSV
                    </Button>
                    <Button
                      disabled={simSnap.isStale || exportMut.isPending}
                      title={simSnap.isStale ? STALE_MSG : undefined}
                      onClick={() =>
                        exportMut.mutate({
                          rid: sim.result_id,
                          fmt: "json",
                          stale: simSnap.isStale,
                        })
                      }
                    >
                      JSON
                    </Button>
                  </div>
                </div>
                <DataTable
                  id="inventory-sim"
                  density={density}
                  exportDisabled={simSnap.isStale}
                  exportDisabledReason={STALE_MSG}
                  data={Object.entries(sim.policies).map(([k, v]) => ({
                    policy: simPolicyDisplayName(k, sim),
                    total_relevant_cost: Number(v.total_relevant_cost ?? 0),
                    holding_cost: Number(v.holding_cost ?? 0),
                    ordering_cost: Number(v.ordering_cost ?? 0),
                    shortage_cost:
                      Number(v.stockout_cost ?? 0) +
                      Number(v.backorder_cost ?? 0),
                    fill_rate: Number(v.fill_rate ?? 0),
                    cycle_service_level: Number(v.cycle_service_level ?? 0),
                    order_count: Number(v.order_count ?? 0),
                    avg_on_hand: Number(v.avg_on_hand_inventory ?? 0),
                    cost_per_unit:
                      Number(v.fulfilled_immediate ?? 0) > 0
                        ? Number(v.total_relevant_cost ?? 0) /
                          Number(v.fulfilled_immediate)
                        : null,
                  }))}
                  columns={[
                    { accessorKey: "policy", header: "Policy", size: 195 },
                    {
                      accessorKey: "total_relevant_cost",
                      header: "Relevant Cost",
                      cell: ({ row }) =>
                        formatUsd(row.original.total_relevant_cost),
                    },
                    {
                      accessorKey: "holding_cost",
                      header: "Holding",
                      cell: ({ row }) => formatUsd(row.original.holding_cost),
                    },
                    {
                      accessorKey: "ordering_cost",
                      header: "Ordering",
                      cell: ({ row }) => formatUsd(row.original.ordering_cost),
                    },
                    {
                      accessorKey: "shortage_cost",
                      header: "Shortage",
                      cell: ({ row }) => formatUsd(row.original.shortage_cost),
                    },
                    {
                      accessorKey: "fill_rate",
                      header: "Fill Rate",
                      cell: ({ row }) =>
                        formatPct(row.original.fill_rate * 100, 1),
                    },
                    {
                      accessorKey: "cycle_service_level",
                      header: "Cycle SL",
                      cell: ({ row }) =>
                        formatPct(row.original.cycle_service_level * 100, 1),
                    },
                    {
                      accessorKey: "order_count",
                      header: "Orders",
                      cell: ({ row }) =>
                        row.original.order_count.toLocaleString("en-US"),
                    },
                    {
                      accessorKey: "avg_on_hand",
                      header: "Avg On-Hand",
                      cell: ({ row }) => formatNum(row.original.avg_on_hand, 1),
                    },
                    {
                      accessorKey: "cost_per_unit",
                      header: "Cost/Fulfilled",
                      cell: ({ row }) =>
                        row.original.cost_per_unit != null
                          ? formatUsd(row.original.cost_per_unit)
                          : "—",
                    },
                  ]}
                />
                <small>{sim.causality_note}</small>
                <small>{sim.assumptions_disclosure}</small>
                {sim.supported_evaluation_windows.length > 0 && (
                  <details>
                    <summary>Supported trained evaluation windows</summary>
                    <Facts
                      data={Object.fromEntries(
                        sim.supported_evaluation_windows.map((w) => [
                          friendlyModelName(w.model_name),
                          `${w.eval_start_date} – ${w.eval_end_date} (${plural(w.eval_days, "day")})`,
                        ]),
                      )}
                    />
                  </details>
                )}
              </Card>
            </div>
          )}
        </div>
      ),
    },
  ];

  return (
    <div className="stack">
      <Card className="stack">
        <div className="row spread wrap">
          <div>
            <h2>Inventory planning assumptions</h2>
            <small>
              M5 and uploaded CSVs contain recorded sales only — lead times,
              wholesale margins, on-hand stock, and fees are configurable
              simulation inputs.
            </small>
          </div>
          <Badge tone={pInvalid ? "negative" : "info"}>
            Protection P = {plural(protectionDays, "day")}
          </Badge>
        </div>
        {pInvalid && (
          <div className="callout-error">
            Protection period P = R + max(L − 1, 0) = {protectionDays} exceeds
            the 28-day supported horizon. Lower lead time or review period.
          </div>
        )}
        <div className="form-grid">
          <label htmlFor="inv-model">
            Forecast model
            <span className="param-unit">Empty = auto/causal baseline</span>
            <Select
              id="inv-model"
              value={modelName}
              onChange={(e) => handleModelChange(e.target.value)}
            >
              <option value="">Default (causal baseline / best saved)</option>
              {MODEL_OPTIONS.filter(Boolean).map((m) => (
                <option key={m} value={m}>
                  {friendlyModelName(m)}
                </option>
              ))}
            </Select>
          </label>
          <label htmlFor="inv-lead-time">
            Lead time (L)
            <span className="param-unit">Days (0–21)</span>
            <Input
              id="inv-lead-time"
              type="number"
              min={0}
              max={21}
              value={leadTime}
              onChange={(e) =>
                setLeadTime(Math.min(21, Math.max(0, Number(e.target.value))))
              }
            />
          </label>
        </div>
        <details className="advanced-params" open={!isMobile}>
          <summary>Review period &amp; service levels</summary>
          <div className="form-grid">
            <label htmlFor="inv-mode">
              Shortage regime
              <span className="param-unit">Accounting mode</span>
              <Select
                id="inv-mode"
                value={mode}
                onChange={(e) =>
                  setMode(e.target.value as "lost_sales" | "backorder")
                }
              >
                <option value="lost_sales">Lost sales</option>
                <option value="backorder">Backorder</option>
              </Select>
            </label>
            <label htmlFor="inv-review-period">
              Review period (R)
              <span className="param-unit">Days (1–14)</span>
              <Input
                id="inv-review-period"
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
            <label htmlFor="inv-target-sl">
              Target cycle SL
              <span className="param-unit">Decimal (0.05–0.999)</span>
              <Input
                id="inv-target-sl"
                type="number"
                step={0.01}
                min={0.06}
                max={0.998}
                value={targetSL}
                onChange={(e) => setTargetSL(Number(e.target.value))}
              />
            </label>
            <label htmlFor="inv-target-fr">
              Target fill rate
              <span className="param-unit">Decimal (0.05–0.999)</span>
              <Input
                id="inv-target-fr"
                type="number"
                step={0.01}
                min={0.06}
                max={0.998}
                value={targetFR}
                onChange={(e) => setTargetFR(Number(e.target.value))}
              />
            </label>
          </div>
        </details>
        <details className="advanced-params" open={!isMobile}>
          <summary>Ordering constraints (MOQ, case pack, capacity)</summary>
          <div className="form-grid">
            <label htmlFor="inv-moq">
              MOQ
              <span className="param-unit">Units (0 = none)</span>
              <Input
                id="inv-moq"
                type="number"
                min={0}
                value={moq}
                onChange={(e) => setMoq(Math.max(0, Number(e.target.value)))}
              />
            </label>
            <label htmlFor="inv-case-pack">
              Case pack
              <span className="param-unit">Multiple (≥ 1)</span>
              <Input
                id="inv-case-pack"
                type="number"
                min={1}
                value={casePack}
                onChange={(e) => setCasePack(Math.max(1, Number(e.target.value)))}
              />
            </label>
            <label htmlFor="inv-max-cap">
              Max storage cap
              <span className="param-unit">Optional units/SKU</span>
              <Input
                id="inv-max-cap"
                type="number"
                min={0}
                placeholder="Unlimited"
                value={maxCap}
                onChange={(e) => setMaxCap(e.target.value)}
              />
            </label>
          </div>
        </details>
        <details className="advanced-params" open={!isMobile}>
          <summary>Cost assumptions</summary>
          <div className="form-grid">
            <label htmlFor="inv-gross-margin">
              Gross margin proxy
              <span className="param-unit">Fraction (0.05–0.89)</span>
              <Input
                id="inv-gross-margin"
                type="number"
                step={0.05}
                min={0.05}
                max={0.89}
                value={grossMargin}
                onChange={(e) => setGrossMargin(Number(e.target.value))}
              />
            </label>
            <label htmlFor="inv-holding-rate">
              Annual holding rate
              <span className="param-unit">Fraction of unit cost</span>
              <Input
                id="inv-holding-rate"
                type="number"
                step={0.05}
                min={0}
                max={2}
                value={holdingRate}
                onChange={(e) => setHoldingRate(Number(e.target.value))}
              />
            </label>
            <label htmlFor="inv-order-cost">
              Fixed order fee
              <span className="param-unit">USD per SKU PO</span>
              <Input
                id="inv-order-cost"
                type="number"
                min={0}
                step={0.5}
                value={orderCost}
                onChange={(e) => setOrderCost(Math.max(0, Number(e.target.value)))}
              />
            </label>
            <label htmlFor="inv-default-price">
              Fallback retail price
              <span className="param-unit">USD (&gt; 0, used if missing)</span>
              <Input
                id="inv-default-price"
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
            <label htmlFor="inv-lost-mult">
              Lost-margin multiplier
              <span className="param-unit">Penalty factor (0–10×)</span>
              <Input
                id="inv-lost-mult"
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
          type="inventory"
          datasetId={dataset}
          datasetVersion={verNum ?? null}
          activeStoreId={skuChoice?.store_id ?? null}
          activeItemId={skuChoice?.item_id ?? null}
          availableModels={availableModelNames}
          currentAssumptions={{
            modelName,
            mode,
            leadTime,
            reviewPeriod,
            targetSL,
            targetFR,
            grossMargin,
            holdingRate,
            orderCost,
            defaultRetailPrice,
            lostMarginMultiplier,
            moq,
            casePack,
            maxCap,
            onHand,
            onOrder,
            evalDays,
            initDos,
          }}
          onLoad={(a) => {
            if (typeof a.modelName === "string") setModelName(a.modelName);
            if (a.mode === "lost_sales" || a.mode === "backorder") setMode(a.mode);
            if (typeof a.leadTime === "number") setLeadTime(a.leadTime);
            if (typeof a.reviewPeriod === "number") setReviewPeriod(a.reviewPeriod);
            if (typeof a.targetSL === "number") setTargetSL(a.targetSL);
            if (typeof a.targetFR === "number") setTargetFR(a.targetFR);
            if (typeof a.grossMargin === "number") setGrossMargin(a.grossMargin);
            if (typeof a.holdingRate === "number") setHoldingRate(a.holdingRate);
            if (typeof a.orderCost === "number") setOrderCost(a.orderCost);
            if (typeof a.defaultRetailPrice === "number") setDefaultRetailPrice(a.defaultRetailPrice);
            if (typeof a.lostMarginMultiplier === "number") setLostMarginMultiplier(a.lostMarginMultiplier);
            if (typeof a.moq === "number") setMoq(a.moq);
            if (typeof a.casePack === "number") setCasePack(a.casePack);
            if (typeof a.maxCap === "string") setMaxCap(a.maxCap);
            if (typeof a.onHand === "number") setOnHand(a.onHand);
            if (typeof a.onOrder === "number") setOnOrder(a.onOrder);
            if (typeof a.evalDays === "number") setEvalDays(a.evalDays);
            if (typeof a.initDos === "number") setInitDos(a.initDos);
          }}
          onResetDefaults={() => {
            setModelName("");
            setMode("lost_sales");
            setLeadTime(7);
            setReviewPeriod(7);
            setTargetSL(0.9);
            setTargetFR(0.95);
            setGrossMargin(0.3);
            setHoldingRate(0.25);
            setOrderCost(2.0);
            setDefaultRetailPrice(10.0);
            setLostMarginMultiplier(1.0);
            setMoq(0);
            setCasePack(1);
            setMaxCap("");
            setOnHand(10);
            setOnOrder(0);
            setEvalDays(14);
            setInitDos(14);
          }}
        />
        <div className="row wrap">
          <label className="check-pill" htmlFor="inv-strict-model">
            <input
              id="inv-strict-model"
              type="checkbox"
              checked={strictModel}
              onChange={(e) => setStrictModel(e.target.checked)}
            />
            <span>
              Strict model (HTTP 422 if requested model or simulation window is
              unavailable)
            </span>
          </label>
          <label className="check-pill" htmlFor="inv-strict-horizon">
            <input
              id="inv-strict-horizon"
              type="checkbox"
              checked={strictHorizon}
              onChange={(e) => setStrictHorizon(e.target.checked)}
            />
            <span>
              Strict horizon (SKU Planner: HTTP 422 if protection P exceeds
              trained horizon)
            </span>
          </label>
        </div>
        {exportMut.error && (
          <p role="alert" className="negative">
            {exportMut.error.message}
          </p>
        )}
      </Card>
      <Tabs items={tabs} value={activeTab} onValueChange={setActiveTab} />
    </div>
  );
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}
