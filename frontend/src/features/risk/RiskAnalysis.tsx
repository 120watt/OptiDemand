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
} from "../../components/ui";
import { Facts, Load } from "../../components/feedback/Records";
import { DataTable } from "../../components/tables/DataTable";
import { EChartBox } from "../../components/charts/EChartBox";
import { saveFile } from "../../lib/csv";
import {
  formatPct,
  formatUsd,
  friendlyModelName,
} from "../../lib/format";

export function RiskAnalysis() {
  const { dataset, version, density } = useApp();
  const isMobile = useMedia("(max-width: 639px)");
  const verNum = version ? Number(version) : undefined;

  const [skuKey, setSkuKey] = useState("");
  const [modelName, setModelName] = useState("");
  const [onHand, setOnHand] = useState(10);
  const [demandMult, setDemandMult] = useState(1.0);
  const [ltDelta, setLtDelta] = useState(0);
  const [variableDelay, setVariableDelay] = useState(false);
  const [holdMult, setHoldMult] = useState(1.0);
  const [shortMult, setShortMult] = useState(1.0);
  const [nPaths, setNPaths] = useState(200);
  const [seed, setSeed] = useState(42);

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

  const chosenSku = skuKey ? (JSON.parse(skuKey) as [string, string]) : null;
  const mcMut = useMutation({
    mutationFn: () =>
      api.monteCarlo(dataset, {
        version: verNum ?? null,
        store_id: chosenSku?.[0] ?? null,
        item_id: chosenSku?.[1] ?? null,
        model_name: (modelName || null) as never,
        strict_model: false,
        strict_horizon: false,
        current_inventory: onHand,
        demand_multiplier: demandMult,
        lead_time_delta_days: ltDelta,
        variable_delay: variableDelay,
        holding_cost_multiplier: holdMult,
        shortage_penalty_multiplier: shortMult,
        n_paths: nPaths,
        seed,
      }),
  });

  const exportMut = useMutation({
    mutationFn: async (fmt: "csv" | "json") => {
      if (!mcMut.data?.result_id) return;
      saveFile(
        `risk_mc_${mcMut.data.result_id}.${fmt}`,
        await api.exportResult(mcMut.data.result_id, fmt),
      );
    },
  });

  const mcRaw = mcMut.data?.monte_carlo as Record<string, unknown> | undefined;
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
          <Button
            variant="primary"
            disabled={mcMut.isPending}
            onClick={() => mcMut.mutate()}
          >
            <Play />
            {mcMut.isPending ? "Simulating…" : "Run Monte Carlo"}
          </Button>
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
            }}
          >
            Demand +25%
          </Button>
          <Button
            onClick={() => {
              setDemandMult(1.0);
              setLtDelta(4);
              setVariableDelay(true);
            }}
          >
            Supplier Delay (+4d variable)
          </Button>
          <Button
            onClick={() => {
              setDemandMult(1.2);
              setShortMult(2.5);
              setHoldMult(1.5);
            }}
          >
            Severe Cost Shock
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
                        {c.store_id} · {c.item_id}
                      </option>
                    );
                  })}
                </Select>
              </label>
            )}
          </Load>
          <label>
            Model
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
          <label>
            Opening stock
            <span className="param-unit">Units</span>
            <Input
              type="number"
              min={0}
              value={onHand}
              onChange={(e) => setOnHand(Math.max(0, Number(e.target.value)))}
            />
          </label>
          <label>
            Demand multiplier
            <span className="param-unit">0.2–3.0×</span>
            <Input
              type="number"
              step={0.1}
              min={0.2}
              max={3.0}
              value={demandMult}
              onChange={(e) => setDemandMult(Number(e.target.value))}
            />
          </label>
          <label>
            Lead-time shift
            <span className="param-unit">Days (−5 to +10)</span>
            <Input
              type="number"
              min={-5}
              max={10}
              value={ltDelta}
              onChange={(e) => setLtDelta(Number(e.target.value))}
            />
          </label>
          <label>
            Paths (CRN)
            <span className="param-unit">20–1,000</span>
            <Input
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
          <label>
            Holding mult.
            <span className="param-unit">0.1–5.0×</span>
            <Input
              type="number"
              step={0.1}
              min={0.1}
              max={5.0}
              value={holdMult}
              onChange={(e) => setHoldMult(Number(e.target.value))}
            />
          </label>
          <label>
            Shortage mult.
            <span className="param-unit">0.1–5.0×</span>
            <Input
              type="number"
              step={0.1}
              min={0.1}
              max={5.0}
              value={shortMult}
              onChange={(e) => setShortMult(Number(e.target.value))}
            />
          </label>
          <label>
            Seed
            <span className="param-unit">Reproducible RNG</span>
            <Input
              type="number"
              min={0}
              value={seed}
              onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))}
            />
          </label>
        </div>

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

        {mcMut.error && (
          <ErrorState error={mcMut.error} retry={() => mcMut.mutate()} />
        )}
      </Card>

      {mcMut.data && (
        <>
          {mcMut.data.fallback_used && (
            <div className="callout-warn row wrap">
              <AlertTriangle size={16} />
              <span>
                <strong>Model fallback used:</strong>{" "}
                {friendlyModelName(mcMut.data.model_used)}.
              </span>
            </div>
          )}
          <Card className="stack">
            <div className="row spread wrap">
              <div className="row wrap">
                <h2>
                  Risk distribution · {mcMut.data.store_id} ·{" "}
                  {mcMut.data.item_id}
                </h2>
                <Badge tone="info">{nPaths} paths</Badge>
              </div>
              <div className="row wrap">
                <Button onClick={() => exportMut.mutate("csv")}>
                  <Download /> CSV
                </Button>
                <Button onClick={() => exportMut.mutate("json")}>JSON</Button>
              </div>
            </div>
            {policyStats.length > 0 && (
              <>
                <EChartBox
                  title="P50, Mean, and P95 Simulated Cost (USD)"
                  option={costOption}
                />
                <DataTable
                  id="risk-mc-summary"
                  density={density}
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
                      header: "Exp. Short",
                      cell: ({ row }) => row.original.exp_short.toFixed(1),
                    },
                  ]}
                />
              </>
            )}
            <small>{mcMut.data.assumptions_disclosure}</small>
            <details>
              <summary>Technical Details</summary>
              <Facts data={mcRaw ?? {}} />
              <details>
                <summary>Raw Monte Carlo JSON</summary>
                <pre>{JSON.stringify(mcMut.data.monte_carlo, null, 2)}</pre>
              </details>
            </details>
          </Card>
        </>
      )}
    </div>
  );
}
