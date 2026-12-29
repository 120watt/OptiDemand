import { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import type { EChartsCoreOption } from "echarts/core";
import { Download, Play, AlertTriangle } from "lucide-react";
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
import { saveFile } from "../../lib/csv";
import {
  formatNum,
  formatPct,
  formatUsd,
  friendlyModelName,
  plural,
} from "../../lib/format";
import type { RecommendResponse, SimulateResponse } from "../../types/phase5b";

const MODEL_OPTIONS = [
  "",
  "lgbm_tweedie",
  "seasonal_naive_7",
  "moving_average_28",
  "seasonal_tsb_7",
  "tsb_intermittent",
  "croston_sba",
  "last_value_naive",
] as const;

export function InventoryPlanner() {
  const { dataset, version, density } = useApp();
  const isMobile = useMedia("(max-width: 639px)");
  const verNum = version ? Number(version) : undefined;
  const [activeTab, setActiveTab] = useState("SKU Planner");

  // Shared inventory params (units match backend schema explicitly)
  const [modelName, setModelName] = useState("");
  const [strictModel, setStrictModel] = useState(false);
  const [mode, setMode] = useState<"lost_sales" | "backorder">("lost_sales");
  const [leadTime, setLeadTime] = useState(7);
  const [reviewPeriod, setReviewPeriod] = useState(7);
  const [targetSL, setTargetSL] = useState(0.9);
  const [targetFR, setTargetFR] = useState(0.95);
  const [grossMargin, setGrossMargin] = useState(0.3);
  const [holdingRate, setHoldingRate] = useState(0.25);
  const [orderCost, setOrderCost] = useState(2.0);
  const [moq, setMoq] = useState(0);
  const [casePack, setCasePack] = useState(1);
  const [maxCap, setMaxCap] = useState("");

  // SKU planner state
  const [skuKey, setSkuKey] = useState("");
  const [onHand, setOnHand] = useState(10);
  const [onOrder, setOnOrder] = useState(0);

  // Simulation state
  const [evalDays, setEvalDays] = useState(14);
  const [initDos, setInitDos] = useState(14);

  const protectionDays = reviewPeriod + Math.max(leadTime - 1, 0);
  const pInvalid = protectionDays > 28;

  const seriesQuery = useQuery({
    queryKey: queryKeys.series(dataset, {
      version: verNum,
      history_days: 30,
      include_val_pred: false,
    }),
    queryFn: ({ signal }) =>
      api.series(
        dataset,
        { version: verNum, history_days: 30, include_val_pred: false },
        signal,
      ),
    enabled: !!dataset,
  });

  const buildParams = () => ({
    mode,
    lead_time_days: leadTime,
    review_period_days: reviewPeriod,
    target_service_level: targetSL,
    target_fill_rate: targetFR,
    assumed_gross_margin: grossMargin,
    annual_holding_rate: holdingRate,
    fixed_ordering_cost: orderCost,
    lost_margin_multiplier: 1.0,
    default_retail_price: 10.0,
    min_order_qty: moq,
    case_pack_size: Math.max(1, casePack),
    max_storage_capacity: maxCap.trim() === "" ? null : Number(maxCap),
  });

  const chosenSku = skuKey ? (JSON.parse(skuKey) as [string, string]) : null;
  const recMut = useMutation({
    mutationFn: () =>
      api.recommend(dataset, {
        version: verNum ?? null,
        store_id: chosenSku?.[0] ?? null,
        item_id: chosenSku?.[1] ?? null,
        model_name: (modelName || null) as never,
        strict_model: strictModel,
        strict_horizon: false,
        current_inventory: onHand,
        outstanding_orders: onOrder,
        params: buildParams(),
      }),
  });

  const simMut = useMutation({
    mutationFn: () =>
      api.simulate(dataset, {
        version: verNum ?? null,
        model_name: (modelName || null) as never,
        eval_days: evalDays,
        initial_days_of_supply: initDos,
        strict_model: strictModel,
        params: buildParams(),
      }),
  });

  const exportMut = useMutation({
    mutationFn: async ({ rid, fmt }: { rid: string; fmt: "csv" | "json" }) =>
      saveFile(`inventory_${rid}.${fmt}`, await api.exportResult(rid, fmt)),
  });

  const rec: RecommendResponse | undefined = recMut.data;
  const sim: SimulateResponse | undefined = simMut.data;

  const compOption: EChartsCoreOption = useMemo(() => {
    if (!rec) return {};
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
          data: [0, round2(onHand)],
          color: "#475569",
        },
        {
          name: "In-Transit",
          type: "bar",
          stack: "pos",
          data: [0, round2(onOrder)],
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
  }, [rec, onHand, onOrder, isMobile]);

  const simCostOption: EChartsCoreOption = useMemo(() => {
    if (!sim) return {};
    const names = Object.keys(sim.policies);
    const labels = names.map((n) => friendlyModelName(n));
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
    const labels = names.map((n) => friendlyModelName(n));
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
                  <strong>P = R + max(L − 1, 0) = {plural(protectionDays, "day")}</strong>{" "}
                  using current inventory position and MOQ / case-pack / capacity
                  constraints.
                </small>
              </div>
              <Button
                variant="primary"
                disabled={recMut.isPending || pInvalid}
                onClick={() => recMut.mutate()}
              >
                <Play />
                {recMut.isPending ? "Calculating…" : "Calculate Order"}
              </Button>
            </div>
            <div className="form-grid">
              <Load query={seriesQuery}>
                {(s) => (
                  <label>
                    Store–SKU series
                    <Select
                      value={skuKey}
                      onChange={(e) => setSkuKey(e.target.value)}
                    >
                      <option value="">Leading SKU by volume</option>
                      {s.catalog_sample.map((c) => {
                        const val = JSON.stringify([c.store_id, c.item_id]);
                        return (
                          <option key={val} value={val}>
                            {c.store_id} · {c.item_id} ({c.category})
                          </option>
                        );
                      })}
                    </Select>
                  </label>
                )}
              </Load>
              <label>
                Opening on-hand
                <span className="param-unit">Physical units</span>
                <Input
                  type="number"
                  min={0}
                  value={onHand}
                  onChange={(e) => setOnHand(Math.max(0, Number(e.target.value)))}
                />
              </label>
              <label>
                Outstanding POs
                <span className="param-unit">In-transit units</span>
                <Input
                  type="number"
                  min={0}
                  value={onOrder}
                  onChange={(e) =>
                    setOnOrder(Math.max(0, Number(e.target.value)))
                  }
                />
              </label>
            </div>
            {recMut.error && (
              <ErrorState
                error={recMut.error}
                retry={() => recMut.mutate()}
              />
            )}
          </Card>

          {rec && (
            <>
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
              <div className="metrics">
                <Card className="tabular-nums">
                  <small>Recommended Order Quantity</small>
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
                    Est. unit cost (margin {Math.round(grossMargin * 100)}%):{" "}
                    {formatUsd(rec.retail_price_used * (1 - grossMargin))}
                  </small>
                </Card>
              </div>
              <Card className="stack">
                <EChartBox
                  title="Inventory Position Composition"
                  option={compOption}
                  height={240}
                />
                <div className="row spread wrap">
                  <small>{rec.assumptions_disclosure}</small>
                  <div className="row wrap">
                    <Button
                      onClick={() =>
                        exportMut.mutate({ rid: rec.result_id, fmt: "csv" })
                      }
                    >
                      <Download /> CSV
                    </Button>
                    <Button
                      onClick={() =>
                        exportMut.mutate({ rid: rec.result_id, fmt: "json" })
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
            </>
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
                disabled={simMut.isPending || pInvalid}
                onClick={() => simMut.mutate()}
              >
                <Play />
                {simMut.isPending ? "Simulating…" : "Run Simulation"}
              </Button>
            </div>
            <div className="form-grid">
              <label>
                Evaluation window
                <span className="param-unit">Days (7–112)</span>
                <Input
                  type="number"
                  min={7}
                  max={112}
                  value={evalDays}
                  onChange={(e) =>
                    setEvalDays(Math.min(112, Math.max(7, Number(e.target.value))))
                  }
                />
              </label>
              <label>
                Initial days of supply
                <span className="param-unit">Opening stock multiplier</span>
                <Input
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
            {simMut.error && (
              <ErrorState
                error={simMut.error}
                retry={() => simMut.mutate()}
              />
            )}
          </Card>

          {sim && (
            <>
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
                    <h2>Policy comparison</h2>
                    <small>
                      Window: {sim.eval_start_date} – {sim.eval_end_date} (
                      {plural(sim.eval_days, "day")} ·{" "}
                      {plural(sim.n_skus, "series", "series")}) · Origin:{" "}
                      {sim.prediction_origin}
                    </small>
                  </div>
                  <div className="row wrap">
                    <Button
                      onClick={() =>
                        exportMut.mutate({ rid: sim.result_id, fmt: "csv" })
                      }
                    >
                      <Download /> CSV
                    </Button>
                    <Button
                      onClick={() =>
                        exportMut.mutate({ rid: sim.result_id, fmt: "json" })
                      }
                    >
                      JSON
                    </Button>
                  </div>
                </div>
                <DataTable
                  id="inventory-sim"
                  density={density}
                  data={Object.entries(sim.policies).map(([k, v]) => ({
                    policy: friendlyModelName(k),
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
                        row.original.order_count.toLocaleString(),
                    },
                    {
                      accessorKey: "avg_on_hand",
                      header: "Avg On-Hand",
                      cell: ({ row }) => formatNum(row.original.avg_on_hand, 1),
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
            </>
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
          <label>
            Forecast model
            <span className="param-unit">Empty = auto/causal baseline</span>
            <Select
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
            >
              <option value="">Default (causal baseline / best saved)</option>
              {MODEL_OPTIONS.filter(Boolean).map((m) => (
                <option key={m} value={m}>
                  {friendlyModelName(m)}
                </option>
              ))}
            </Select>
          </label>
          <label>
            Shortage regime
            <span className="param-unit">Accounting mode</span>
            <Select
              value={mode}
              onChange={(e) =>
                setMode(e.target.value as "lost_sales" | "backorder")
              }
            >
              <option value="lost_sales">Lost sales</option>
              <option value="backorder">Backorder</option>
            </Select>
          </label>
          <label>
            Lead time (L)
            <span className="param-unit">Days (0–21)</span>
            <Input
              type="number"
              min={0}
              max={21}
              value={leadTime}
              onChange={(e) =>
                setLeadTime(Math.min(21, Math.max(0, Number(e.target.value))))
              }
            />
          </label>
          <label>
            Review period (R)
            <span className="param-unit">Days (1–14)</span>
            <Input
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
          <label>
            Target cycle SL
            <span className="param-unit">Decimal (0.05–0.999)</span>
            <Input
              type="number"
              step={0.01}
              min={0.06}
              max={0.998}
              value={targetSL}
              onChange={(e) => setTargetSL(Number(e.target.value))}
            />
          </label>
          <label>
            Target fill rate
            <span className="param-unit">Decimal (0.05–0.999)</span>
            <Input
              type="number"
              step={0.01}
              min={0.06}
              max={0.998}
              value={targetFR}
              onChange={(e) => setTargetFR(Number(e.target.value))}
            />
          </label>
          <label>
            Gross margin proxy
            <span className="param-unit">Fraction (0.05–0.89)</span>
            <Input
              type="number"
              step={0.05}
              min={0.05}
              max={0.89}
              value={grossMargin}
              onChange={(e) => setGrossMargin(Number(e.target.value))}
            />
          </label>
          <label>
            Annual holding rate
            <span className="param-unit">Fraction of unit cost</span>
            <Input
              type="number"
              step={0.05}
              min={0}
              max={2}
              value={holdingRate}
              onChange={(e) => setHoldingRate(Number(e.target.value))}
            />
          </label>
          <label>
            Fixed order fee
            <span className="param-unit">USD per SKU PO</span>
            <Input
              type="number"
              min={0}
              step={0.5}
              value={orderCost}
              onChange={(e) => setOrderCost(Math.max(0, Number(e.target.value)))}
            />
          </label>
          <label>
            MOQ
            <span className="param-unit">Units (0 = none)</span>
            <Input
              type="number"
              min={0}
              value={moq}
              onChange={(e) => setMoq(Math.max(0, Number(e.target.value)))}
            />
          </label>
          <label>
            Case pack
            <span className="param-unit">Multiple (≥ 1)</span>
            <Input
              type="number"
              min={1}
              value={casePack}
              onChange={(e) => setCasePack(Math.max(1, Number(e.target.value)))}
            />
          </label>
          <label>
            Max storage cap
            <span className="param-unit">Optional units/SKU</span>
            <Input
              type="number"
              min={0}
              placeholder="Unlimited"
              value={maxCap}
              onChange={(e) => setMaxCap(e.target.value)}
            />
          </label>
        </div>
        <label className="check-pill">
          <input
            type="checkbox"
            checked={strictModel}
            onChange={(e) => setStrictModel(e.target.checked)}
          />
          <span>
            Strict mode (reject with HTTP 422 instead of falling back if model
            or window is unavailable)
          </span>
        </label>
      </Card>
      <Tabs items={tabs} value={activeTab} onValueChange={setActiveTab} />
    </div>
  );
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}
