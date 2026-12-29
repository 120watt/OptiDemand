import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import type { EChartsCoreOption } from "echarts/core";
import { Download, Play, AlertTriangle, CheckCircle2, XCircle } from "lucide-react";
import { api } from "../../api/endpoints";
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
} from "../../components/ui";
import { Facts } from "../../components/feedback/Records";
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
import type { OptimizeResponse } from "../../types/phase5b";

const PRESETS = [
  { label: "Zero Procurement", budget: 0, fill: "", cap: "", dos: 7, moq: 0, pack: 1 },
  { label: "Restrictive ($25)", budget: 25, fill: "", cap: "", dos: 7, moq: 2, pack: 2 },
  { label: "Moderate ($250)", budget: 250, fill: "", cap: "", dos: 7, moq: 0, pack: 1 },
  { label: "Generous ($1,500)", budget: 1500, fill: "", cap: "", dos: 7, moq: 2, pack: 2 },
  { label: "High Service (95%)", budget: 1500, fill: "95", cap: "", dos: 7, moq: 0, pack: 1 },
  { label: "Infeasible ($25 / 95%)", budget: 25, fill: "95", cap: "", dos: 0, moq: 2, pack: 2 },
  { label: "Zero Capacity", budget: 250, fill: "", cap: "0", dos: 7, moq: 0, pack: 1 },
];

export function BudgetOptimizer() {
  const { dataset, version, density } = useApp();
  const isMobile = useMedia("(max-width: 639px)");
  const verNum = version ? Number(version) : undefined;

  const [modelName, setModelName] = useState("");
  const [budget, setBudget] = useState(250);
  const [minFillPct, setMinFillPct] = useState("");
  const [totalCap, setTotalCap] = useState("");
  const [maxSkus, setMaxSkus] = useState(25);
  const [initDos, setInitDos] = useState(7);
  const [moq, setMoq] = useState(0);
  const [casePack, setCasePack] = useState(1);
  const [lastSig, setLastSig] = useState("");

  const curSig = JSON.stringify({
    dataset,
    verNum,
    modelName,
    budget,
    minFillPct,
    totalCap,
    maxSkus,
    initDos,
    moq,
    casePack,
  });

  const optMut = useMutation({
    mutationFn: () =>
      api.optimize(dataset, {
        version: verNum ?? null,
        model_name: (modelName || null) as never,
        budget,
        min_fill_rate_pct:
          minFillPct.trim() === "" ? null : Number(minFillPct),
        total_capacity: totalCap.trim() === "" ? null : Number(totalCap),
        max_skus: maxSkus,
        initial_days_of_supply: initDos,
        time_limit_sec: 10.0,
        mip_rel_gap: 0.005,
        strict_model: false,
        strict_horizon: false,
        params: {
          mode: "lost_sales" as const,
          lead_time_days: 7,
          review_period_days: 7,
          target_service_level: 0.9,
          target_fill_rate: 0.95,
          assumed_gross_margin: 0.3,
          annual_holding_rate: 0.25,
          fixed_ordering_cost: 2.0,
          lost_margin_multiplier: 1.0,
          default_retail_price: 10.0,
          min_order_qty: moq,
          case_pack_size: Math.max(1, casePack),
        },
      }),
    onSuccess: () => setLastSig(curSig),
  });

  const exportMut = useMutation({
    mutationFn: async ({
      rid,
      fmt,
      mode,
    }: {
      rid: string;
      fmt: "csv" | "json";
      mode: "actionable" | "diagnostic";
    }) =>
      saveFile(
        `${mode === "diagnostic" ? "DIAGNOSTIC_" : ""}optimize_${rid}.${fmt}`,
        await api.exportResult(rid, fmt, mode),
      ),
  });

  const res: OptimizeResponse | undefined = optMut.data;
  const stale = !!res && lastSig !== curSig;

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
        data: constrainedEntries.map(([k]) => friendlyModelName(k)),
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
        data: constrainedEntries.map(([k]) => friendlyModelName(k)),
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
            disabled={optMut.isPending}
            onClick={() => optMut.mutate()}
          >
            <Play />
            {optMut.isPending ? "Solving…" : "Run Optimization"}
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
          <label>
            Budget ($)
            <span className="param-unit">Procurement cap ≥ $0</span>
            <Input
              type="number"
              min={0}
              step={25}
              value={budget}
              onChange={(e) => setBudget(Math.max(0, Number(e.target.value)))}
            />
          </label>
          <label>
            Min fill rate (%)
            <span className="param-unit">Percentage 0–100 (NOT 0.95)</span>
            <Input
              type="number"
              min={0}
              max={100}
              step={1}
              placeholder="None"
              value={minFillPct}
              onChange={(e) => setMinFillPct(e.target.value)}
            />
          </label>
          <label>
            Total capacity
            <span className="param-unit">Optional units cap</span>
            <Input
              type="number"
              min={0}
              placeholder="Unlimited"
              value={totalCap}
              onChange={(e) => setTotalCap(e.target.value)}
            />
          </label>
          <label>
            Max SKUs
            <span className="param-unit">1–1,000 SKUs</span>
            <Input
              type="number"
              min={1}
              max={1000}
              value={maxSkus}
              onChange={(e) =>
                setMaxSkus(Math.min(1000, Math.max(1, Number(e.target.value))))
              }
            />
          </label>
          <label>
            Initial days of supply
            <span className="param-unit">Opening stock days</span>
            <Input
              type="number"
              min={0}
              max={90}
              value={initDos}
              onChange={(e) => setInitDos(Math.max(0, Number(e.target.value)))}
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
            <span className="param-unit">Multiple ≥ 1</span>
            <Input
              type="number"
              min={1}
              value={casePack}
              onChange={(e) => setCasePack(Math.max(1, Number(e.target.value)))}
            />
          </label>
          <label>
            Forecast model
            <span className="param-unit">Optional override</span>
            <Select
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
            >
              <option value="">Default</option>
              <option value="lgbm_tweedie">LightGBM (Tweedie p=1.2)</option>
              <option value="seasonal_naive_7">Seasonal Naive (7d)</option>
              <option value="moving_average_28">Moving Average (28d)</option>
              <option value="seasonal_tsb_7">Seasonal TSB (7d)</option>
            </Select>
          </label>
        </div>

        {optMut.error && (
          <ErrorState error={optMut.error} retry={() => optMut.mutate()} />
        )}
      </Card>

      {res && (
        <div className="stack" style={stale ? { opacity: 0.65 } : undefined}>
          {stale && (
            <div className="callout-warn row wrap">
              <AlertTriangle size={16} />
              <span>
                Inputs changed since the last solve. Re-run optimization to
                refresh recommendations.
              </span>
            </div>
          )}

          {res.solution_available ? (
            <div className="callout-ok row spread wrap">
              <div className="row wrap">
                <CheckCircle2 size={18} />
                <div>
                  <strong>
                    Feasible plan verified ({res.feasibility_status.replaceAll("_", " ")})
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
                  onClick={() =>
                    exportMut.mutate({
                      rid: res.result_id,
                      fmt: "csv",
                      mode: "actionable",
                    })
                  }
                >
                  <Download /> Export Order CSV
                </Button>
                <Button
                  disabled={exportMut.isPending}
                  onClick={() =>
                    exportMut.mutate({
                      rid: res.result_id,
                      fmt: "json",
                      mode: "actionable",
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
                  onClick={() =>
                    exportMut.mutate({
                      rid: res.result_id,
                      fmt: "csv",
                      mode: "diagnostic",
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
                    res.diagnostics.violated_constraints.join(", ") || "None",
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

          {unconstRef && (
            <Card className="stack">
              <div className="row spread wrap">
                <h2>Unconstrained reference (separate from constrained methods)</h2>
                <Badge tone="info">Relaxed budget &amp; capacity</Badge>
              </div>
              <Facts
                data={{
                  "Expected relevant cost": formatUsd(
                    Number((unconstRef as Record<string, unknown>).expected_relevant_cost ?? 0),
                  ),
                  "Procurement spend": formatUsd(
                    Number((unconstRef as Record<string, unknown>).total_spend ?? 0),
                  ),
                  "Expected fill rate":
                    (unconstRef as Record<string, unknown>).expected_fill_rate != null
                      ? formatPct(
                          Number((unconstRef as Record<string, unknown>).expected_fill_rate) * 100,
                          2,
                        )
                      : "—",
                }}
              />
            </Card>
          )}

          <div className="metrics-grid-2">
            <Card>
              <EChartBox
                title="Constrained Method Cost (USD)"
                option={costOption}
                empty={!constrainedEntries.length}
              />
            </Card>
            <Card>
              <EChartBox
                title="Constrained Method Fill Rate (%)"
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

          {res.solution_available && (
            <Card className="stack">
              <div className="row spread wrap">
                <h2>Recommended order allocations</h2>
                <small>
                  {plural(res.recommendations.length, "SKU")} ·{" "}
                  {plural(res.protection_days, "day")} protection period · Model:{" "}
                  {friendlyModelName(res.model_used)}
                </small>
              </div>
              <DataTable
                id="optimizer-recs"
                density={density}
                data={res.recommendations}
                columns={[
                  {
                    id: "sku",
                    header: "Store · SKU",
                    accessorFn: (r) => `${r.store_id} · ${r.item_id}`,
                    size: 195,
                  },
                  { accessorKey: "category", header: "Category", size: 120 },
                  {
                    accessorKey: "opening_inventory",
                    header: "Opening",
                    cell: ({ row }) =>
                      formatNum(row.original.opening_inventory, 0),
                  },
                  {
                    accessorKey: "expected_demand_p",
                    header: "Exp. Demand",
                    cell: ({ row }) =>
                      formatNum(row.original.expected_demand_p, 1),
                  },
                  {
                    accessorKey: "order_qty",
                    header: "Order Qty",
                    cell: ({ row }) => (
                      <strong>{formatNum(row.original.order_qty, 0)}</strong>
                    ),
                  },
                  {
                    accessorKey: "estimated_spend",
                    header: "Est. Spend",
                    cell: ({ row }) =>
                      formatUsd(row.original.estimated_spend),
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
              {exportMut.error && <p role="alert">{exportMut.error.message}</p>}
            </details>
          </Card>
        </div>
      )}
    </div>
  );
}
