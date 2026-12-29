import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { EChartsCoreOption } from "echarts/core";
import { api } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { useApp } from "../../app/AppContext";
import { useMedia } from "../../hooks/useMedia";
import { Badge, Card, Tabs } from "../../components/ui";
import { Facts, Load } from "../../components/feedback/Records";
import { DataTable } from "../../components/tables/DataTable";
import { EChartBox } from "../../components/charts/EChartBox";
import { formatNum, formatPct, formatUsd } from "../../lib/format";

const RESEARCH_NAMES: Record<string, string> = {
  lgbm_store_direct_3bucket: "LightGBM Direct 3-Bucket (p=1.2)",
  snaive7_rs: "Seasonal Naive 7d (R,S)",
  snaive7_rss_eoq: "Seasonal Naive 7d (R,s,S)+EOQ",
  lgbm_rs: "LightGBM (R,S)",
  lgbm_rss_no_eoq: "LightGBM (R,s,S) no EOQ",
  lgbm_rss_eoq: "LightGBM (R,s,S)+EOQ",
  lgbm_ss_policy: "LightGBM (R,s,S)+EOQ",
  stsb7_rss_eoq: "Seasonal TSB 7d (R,s,S)+EOQ",
  lgbm_rs_block: "LightGBM (R,S) Block SS",
  lgbm_rss_eoq_block: "LightGBM (R,s,S)+EOQ Block SS",
  h1_7: "Days 1–7",
  h8_14: "Days 8–14",
  h15_28: "Days 15–28",
  cum_1_14: "Cumulative 1–14d",
  cum_1_28: "Cumulative 1–28d",
  forecast_lgbm_vs_sn7: "Forecast: LightGBM vs SN7",
  policy_rss_eoq_vs_rs: "Policy: (R,s,S)+EOQ vs (R,S)",
  ss_block_vs_normal: "Safety Stock: Block vs Normal",
};
const rLabel = (k: string) =>
  Object.hasOwn(RESEARCH_NAMES, k) ? RESEARCH_NAMES[k] : k.replaceAll("_", " ");
const CHART_SHORT_NAMES: Record<string, string> = {
  lgbm_store_direct_3bucket: "LGBM Direct\n(p=1.2)",
  snaive7_rs: "SN7\n(R,S)",
  snaive7_rss_eoq: "SN7\n(R,s,S)+EOQ",
  lgbm_rs: "LGBM\n(R,S)",
  lgbm_rss_no_eoq: "LGBM\n(R,s,S) no EOQ",
  lgbm_rss_eoq: "LGBM\n(R,s,S)+EOQ",
  lgbm_ss_policy: "LGBM\n(R,s,S)+EOQ",
  stsb7_rss_eoq: "STSB7\n(R,s,S)+EOQ",
  lgbm_rs_block: "LGBM\n(R,S) Block",
  lgbm_rss_eoq_block: "LGBM\n(R,s,S)+EOQ",
};
const rChartLabel = (k: string) =>
  Object.hasOwn(CHART_SHORT_NAMES, k) ? CHART_SHORT_NAMES[k] : rLabel(k);

export const formatEvalWindow = (raw: unknown, days: unknown) => {
  const txt = String(raw ?? "").trim();
  const m = txt.match(/^(\d+)\s*[,–-]\s*(\d+)$/);
  if (m) {
    return `d_${m[1]} – d_${m[2]} (${days} days)`;
  }
  return txt ? `${txt} (${days} days)` : `${days} days`;
};

function HoldoutTab() {
  const { density } = useApp();
  const isMobile = useMedia("(max-width: 639px)");
  const q = useQuery({
    queryKey: queryKeys.m5("summary"),
    queryFn: ({ signal }) => api.m5Summary(signal),
  });
  return (
    <Load query={q}>
      {(env) => {
        const d = env.data;
        const lb = (d.leaderboard_all10_holdout ?? []) as Record<
          string,
          unknown
        >[];
        const top = lb[0] ?? {};
        const horizons = Object.entries(
          (d.lgbm_holdout_horizons ?? {}) as Record<
            string,
            Record<string, unknown>
          >,
        ).map(([h, v]) => ({
          horizon: rLabel(h),
          wmape: Number(v.wmape ?? 0) * 100,
          rmse: Number(v.rmse ?? 0),
          mae: Number(v.mae ?? 0),
          pct_bias: Number(v.pct_bias ?? 0) * 100,
          n: Number(v.n ?? 0),
        }));

        const wrmsseOpt: EChartsCoreOption = {
          grid: {
            left: isMobile ? 46 : 56,
            right: 20,
            top: 24,
            bottom: isMobile ? 64 : 68,
          },
          tooltip: { trigger: "axis", confine: true },
          xAxis: {
            type: "category",
            data: lb.map((r) => rLabel(String(r.model))),
            axisLabel: {
              interval: 0,
              rotate: 22,
              fontSize: isMobile ? 9 : 11,
              width: 110,
              overflow: "truncate",
            },
          },
          yAxis: { type: "value", name: "WRMSSE" },
          series: [
            {
              name: "WRMSSE",
              type: "bar",
              color: "#0F766E",
              data: lb.map((r) =>
                r.wrmsse != null ? +Number(r.wrmsse).toFixed(5) : null,
              ),
            },
          ],
        };

        const rmseOpt: EChartsCoreOption = {
          grid: {
            left: isMobile ? 46 : 56,
            right: 20,
            top: 24,
            bottom: isMobile ? 64 : 68,
          },
          tooltip: { trigger: "axis", confine: true },
          xAxis: {
            type: "category",
            data: lb.map((r) => rLabel(String(r.model))),
            axisLabel: {
              interval: 0,
              rotate: 22,
              fontSize: isMobile ? 9 : 11,
              width: 110,
              overflow: "truncate",
            },
          },
          yAxis: { type: "value", name: "RMSE (units)" },
          series: [
            {
              name: "RMSE (units)",
              type: "bar",
              color: "#1D4ED8",
              data: lb.map((r) =>
                r.rmse != null ? +Number(r.rmse).toFixed(5) : null,
              ),
            },
          ],
        };

        return (
          <div className="stack">
            <div className="metrics">
              <Card className="tabular-nums">
                <small>Champion WRMSSE</small>
                <div className="kpi">{formatNum(Number(top.wrmsse), 5)}</div>
                <small>Lower is better · 12 hierarchy levels</small>
              </Card>
              <Card className="tabular-nums">
                <small>Champion WMAPE</small>
                <div className="kpi">
                  {formatPct(Number(top.wmape) * 100, 2)}
                </div>
                <small>Frozen commit {String(d.frozen_manifest_commit)}</small>
              </Card>
              <Card className="tabular-nums">
                <small>Champion RMSE</small>
                <div className="kpi">{formatNum(Number(top.rmse), 5)}</div>
                <small>Units · 30,490 × 28d holdout</small>
              </Card>
              <Card className="tabular-nums">
                <small>Relative Bias</small>
                <div className="kpi">
                  {formatPct(Number(top.pct_bias) * 100, 2)}
                </div>
                <small>Systematic slight underforecast</small>
              </Card>
            </div>
            <div className="callout-info">
              <strong>Holdout period:</strong> {String(d.holdout_period)} ·
              Read-only official M5 benchmark artifact (commit{" "}
              <code>{String(d.frozen_manifest_commit)}</code>).
            </div>
            <div className="metrics-grid-2">
              <Card>
                <EChartBox title="WRMSSE (Lower is better)" option={wrmsseOpt} />
              </Card>
              <Card>
                <EChartBox
                  title="RMSE in Units (Independent axis)"
                  option={rmseOpt}
                />
              </Card>
            </div>
            <Card className="stack">
              <h2>All-10-Store Holdout Leaderboard (30,490 Series)</h2>
              <DataTable
                id="m5-holdout"
                density={density}
                data={lb.map((r) => ({
                  model: rLabel(String(r.model)),
                  wrmsse: r.wrmsse != null ? Number(r.wrmsse) : null,
                  wmape: Number(r.wmape ?? 0) * 100,
                  rmse: Number(r.rmse ?? 0),
                  mae: Number(r.mae ?? 0),
                  pct_bias: Number(r.pct_bias ?? 0) * 100,
                  n: Number(r.n ?? 0),
                }))}
                columns={[
                  { accessorKey: "model", header: "Model", size: 190 },
                  {
                    accessorKey: "wrmsse",
                    header: "WRMSSE",
                    size: 86,
                    cell: ({ row }) => formatNum(row.original.wrmsse, 5),
                  },
                  {
                    accessorKey: "wmape",
                    header: "WMAPE %",
                    size: 86,
                    cell: ({ row }) => formatPct(row.original.wmape, 2),
                  },
                  {
                    accessorKey: "rmse",
                    header: "RMSE",
                    size: 84,
                    cell: ({ row }) => formatNum(row.original.rmse, 5),
                  },
                  {
                    accessorKey: "mae",
                    header: "MAE",
                    size: 84,
                    cell: ({ row }) => formatNum(row.original.mae, 5),
                  },
                  {
                    accessorKey: "pct_bias",
                    header: "Rel. Bias %",
                    size: 92,
                    cell: ({ row }) => formatPct(row.original.pct_bias, 2),
                  },
                  {
                    accessorKey: "n",
                    header: "Obs.",
                    size: 88,
                    cell: ({ row }) => row.original.n.toLocaleString(),
                  },
                ]}
              />
            </Card>
            <Card className="stack">
              <h2>LightGBM Holdout Horizon Breakdown</h2>
              <DataTable
                id="m5-horizons"
                density={density}
                data={horizons}
                columns={[
                  { accessorKey: "horizon", header: "Horizon" },
                  {
                    accessorKey: "wmape",
                    header: "WMAPE %",
                    cell: ({ row }) => formatPct(row.original.wmape, 2),
                  },
                  {
                    accessorKey: "rmse",
                    header: "RMSE",
                    cell: ({ row }) => formatNum(row.original.rmse, 5),
                  },
                  {
                    accessorKey: "mae",
                    header: "MAE",
                    cell: ({ row }) => formatNum(row.original.mae, 5),
                  },
                  {
                    accessorKey: "pct_bias",
                    header: "Rel. Bias %",
                    cell: ({ row }) => formatPct(row.original.pct_bias, 2),
                  },
                  {
                    accessorKey: "n",
                    header: "Obs.",
                    cell: ({ row }) => row.original.n.toLocaleString(),
                  },
                ]}
              />
            </Card>
          </div>
        );
      }}
    </Load>
  );
}

function AttributionTab() {
  const isMobile = useMedia("(max-width: 639px)");
  const q = useQuery({
    queryKey: queryKeys.m5("attribution"),
    queryFn: ({ signal }) => api.m5Attribution(signal),
  });
  return (
    <Load query={q}>
      {(env) => {
        const d = env.data;
        const rec = (d.baseline_reconciliation ?? {}) as Record<
          string,
          unknown
        >;
        const hist = (d.historical_superseded ?? {}) as Record<string, unknown>;
        const ci = (d.headline_ci95 ?? {}) as Record<string, unknown>;
        const shap = (
          (d.shapley_attribution as Record<string, unknown> | undefined)
            ?.headline_cube ??
          d.headline_cube_shapley ??
          {}
        ) as Record<string, unknown>;
        const vals = (shap.shapley_values_dollars ?? {}) as Record<
          string,
          number
        >;
        const shares = (shap.shapley_share_of_abs_sum_pct ?? {}) as Record<
          string,
          number
        >;
        const players = Object.keys(vals);
        const opt: EChartsCoreOption = {
          grid: {
            left: isMobile ? 130 : 210,
            right: 28,
            top: 24,
            bottom: 40,
          },
          tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, confine: true },
          xAxis: { type: "value", name: "Signed Cost Impact ($)" },
          yAxis: {
            type: "category",
            data: players.map(rLabel),
            axisLabel: { width: isMobile ? 120 : 196, overflow: "truncate" },
          },
          series: [
            {
              name: "Shapley ($)",
              type: "bar",
              data: players.map((p) => ({
                value: +vals[p].toFixed(2),
                itemStyle: { color: vals[p] < 0 ? "#15803D" : "#B45309" },
              })),
            },
          ],
        };

        const srcLabel =
          env.artifact_source === "bundled_aggregate_summary"
            ? "Bundled aggregate summary (not computed this session)"
            : "Local full artifact (read-only)";

        return (
          <div className="stack">
            <div className="callout-info stack">
              <div className="row spread wrap">
                <strong>Primary Result — RC2-C34 Timing-Corrected 3-Store Shapley (9,147 SKUs)</strong>
                <Badge tone="positive">RC2-C34 Primary · {srcLabel}</Badge>
              </div>
              <div>
                Exact EOD <code>(t+1)//7</code> slicing across <code>CA_1</code>,{" "}
                <code>TX_2</code>, <code>WI_2</code> (112 days, conserved): headline
                reduction{" "}
                <strong>
                  {formatPct(Number(d.headline_reduction_pct ?? -41.8), 2)}
                </strong>{" "}
                ({formatUsd(Number(shap.total_delta_dollars ?? -109135.99))}, 95%
                7-day MBB CI [{formatUsd(Number(ci.ci95_low_dollars ?? -125733.56))},{" "}
                {formatUsd(Number(ci.ci95_high_dollars ?? -89919.98))}]).
              </div>
              <small>
                <strong>Key methodological disclosure:</strong> Under the $2.00 fixed
                ordering fee, <strong>(R,s,S)+EOQ batching drives 79.26%</strong> of
                |Shapley| sum (−$147,815.84). A more accurate point forecast can
                still yield higher simulated inventory cost under a given policy
                (Forecast: +$37,090.37 / 19.89%; Safety Stock: +$1,589.48 / 0.85%).
              </small>
            </div>
            <Card className="stack">
              <EChartBox
                title="Exact 3-Player Shapley Attribution — RC2-C34 Corrected ($ Impact)"
                option={opt}
                height={280}
              />
              <small>
                Negative values reduce total simulated cost; positive values raise
                cost. Outcomes are simulated under documented assumptions (not
                observed commercial P&amp;L).
              </small>
              <Facts
                data={Object.fromEntries(
                  players.map((p) => [
                    rLabel(p),
                    `${formatUsd(vals[p])} (${formatPct(shares[p], 2)} of |Shapley| sum)`,
                  ]),
                )}
              />
            </Card>
            <Card className="stack">
              <h2>Methodology notes</h2>
              <Facts
                data={{
                  "Source commit": String(d.git_commit ?? "03ae1a4"),
                  "Artifact provenance": srcLabel,
                  "Total cube delta": formatUsd(
                    Number(shap.total_delta_dollars ?? 0),
                  ),
                  "Efficiency verified": shap.efficiency_verified ? "Yes" : "No",
                  "Reconciliation note": String(rec.primary_c34_note ?? ""),
                }}
              />
              <details className="advanced-params">
                <summary>
                  Historical / Superseded Results (Phase 6 7-day-early timing defect)
                </summary>
                <div className="stack" style={{ marginTop: 8 }}>
                  <small>{String(hist.superseded_reason ?? "")}</small>
                  <Facts
                    data={{
                      "Phase 6A initial (superseded)": `${String(hist.phase6a_initial_reduction_pct ?? -47.15)}% (${formatUsd(Number(hist.phase6a_sn7_cost ?? 307531.87))} → ${formatUsd(Number(hist.phase6a_ss_policy_cost ?? 162542.5))})`,
                      "Phase 6D matched (superseded)": `${String(hist.phase6d_frozen_reduction_pct ?? -44.52)}% (${formatUsd(Number(hist.phase6d_frozen_matched_sn7_cost ?? 292992.98))} → ${formatUsd(Number(hist.phase6d_frozen_ss_policy_cost ?? 162542.5))})`,
                    }}
                  />
                </div>
              </details>
            </Card>
          </div>
        );
      }}
    </Load>
  );
}

function CalibrationTab() {
  const { density } = useApp();
  const isMobile = useMedia("(max-width: 639px)");
  const q = useQuery({
    queryKey: queryKeys.m5("calibration"),
    queryFn: ({ signal }) => api.m5Calibration(signal),
  });
  return (
    <Load query={q}>
      {(env) => {
        const d = env.data;
        const methods = (d.method_comparison ?? []) as Record<
          string,
          unknown
        >[];
        const covOpt: EChartsCoreOption = {
          legend: { top: 0, type: "scroll" },
          grid: {
            left: isMobile ? 46 : 56,
            right: 20,
            top: 40,
            bottom: 66,
          },
          tooltip: { trigger: "axis", confine: true },
          xAxis: {
            type: "category",
            data: methods.map((m) => String(m.method)),
            axisLabel: {
              interval: 0,
              rotate: 18,
              fontSize: isMobile ? 9 : 11,
              width: 120,
              overflow: "truncate",
            },
          },
          yAxis: { type: "value", max: 100, name: "%" },
          series: [
            {
              name: "P10–P90 (Nominal 80%)",
              type: "bar",
              color: "#1D4ED8",
              data: methods.map((m) =>
                m.p10_p90_coverage != null
                  ? +(Number(m.p10_p90_coverage) * 100).toFixed(2)
                  : null,
              ),
            },
            {
              name: "P90 (Nominal 90%)",
              type: "bar",
              color: "#0F766E",
              data: methods.map((m) =>
                m.p90_coverage != null
                  ? +(Number(m.p90_coverage) * 100).toFixed(2)
                  : null,
              ),
            },
            {
              name: "P95 (Nominal 95%)",
              type: "bar",
              color: "#7C3AED",
              data: methods.map((m) =>
                m.p95_coverage != null
                  ? +(Number(m.p95_coverage) * 100).toFixed(2)
                  : null,
              ),
            },
          ],
        };

        return (
          <div className="stack">
            <div className="callout-warn">
              <strong>Retrospective disclosure:</strong> {String(d.disclosure)}
            </div>
            <Card>
              <EChartBox
                title="Empirical vs Nominal Coverage (Fold 4, 9,147 Series)"
                option={covOpt}
              />
            </Card>
            <Card className="stack">
              <h2>Pre-Fold-4 Calibration Comparison</h2>
              <p>{String(d.conclusion)}</p>
              <small>
                Entries showing <code>—</code> are reference rows where the
                underlying artifact did not record interval width, Winkler
                score, or downstream Fold 4 (R,s,S)+EOQ cost.
              </small>
              <DataTable
                id="m5-calibration"
                density={density}
                data={methods.map((m) => {
                  const down =
                    m.downstream_fold4_rss_eoq &&
                    typeof m.downstream_fold4_rss_eoq === "object"
                      ? (m.downstream_fold4_rss_eoq as Record<string, unknown>)
                      : null;
                  return {
                    method: String(m.method),
                    cov80:
                      m.p10_p90_coverage != null
                        ? Number(m.p10_p90_coverage) * 100
                        : null,
                    gap80:
                      m.p10_p90_gap_pp != null ? Number(m.p10_p90_gap_pp) : null,
                    width:
                      m.mean_p10_p90_width != null
                        ? Number(m.mean_p10_p90_width)
                        : null,
                    winkler:
                      m.winkler_score_80 != null
                        ? Number(m.winkler_score_80)
                        : null,
                    rss_cost:
                      down && down.total_relevant_cost != null
                        ? Number(down.total_relevant_cost)
                        : null,
                  };
                })}
                columns={[
                  { accessorKey: "method", header: "Method", size: 225 },
                  {
                    accessorKey: "cov80",
                    header: "P10–P90 %",
                    size: 98,
                    cell: ({ row }) =>
                      row.original.cov80 != null
                        ? formatPct(row.original.cov80, 2)
                        : "—",
                  },
                  {
                    accessorKey: "gap80",
                    header: "Gap (pp)",
                    size: 86,
                    cell: ({ row }) =>
                      row.original.gap80 != null
                        ? formatNum(row.original.gap80, 2)
                        : "—",
                  },
                  {
                    accessorKey: "width",
                    header: "Width",
                    size: 80,
                    cell: ({ row }) =>
                      row.original.width != null
                        ? formatNum(row.original.width, 2)
                        : "—",
                  },
                  {
                    accessorKey: "winkler",
                    header: "Winkler 80",
                    size: 96,
                    cell: ({ row }) =>
                      row.original.winkler != null
                        ? formatNum(row.original.winkler, 2)
                        : "—",
                  },
                  {
                    accessorKey: "rss_cost",
                    header: "Fold 4 Cost",
                    size: 118,
                    cell: ({ row }) =>
                      row.original.rss_cost != null
                        ? formatUsd(row.original.rss_cost)
                        : "—",
                  },
                ]}
              />
            </Card>
          </div>
        );
      }}
    </Load>
  );
}

function FullScaleTab() {
  const { density } = useApp();
  const isMobile = useMedia("(max-width: 639px)");
  const [viewMode, setViewMode] = useState<"Cost" | "Service & Ops">("Cost");
  const q = useQuery({
    queryKey: queryKeys.m5("full-scale"),
    queryFn: ({ signal }) => api.m5FullScale(signal),
  });
  return (
    <Load query={q}>
      {(env) => {
        const d = env.data;
        const agg = (d.aggregated_lost_sales_112d ?? {}) as Record<
          string,
          Record<string, unknown>
        >;
        const names = Object.keys(agg);
        const costOpt: EChartsCoreOption = {
          legend: { top: 0, type: "scroll" },
          grid: {
            left: isMobile ? 54 : 74,
            right: 20,
            top: 40,
            bottom: 62,
          },
          tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, confine: true },
          xAxis: {
            type: "category",
            data: names.map(rChartLabel),
            axisLabel: {
              interval: 0,
              rotate: isMobile ? 22 : 0,
              fontSize: isMobile ? 9 : 11,
              lineHeight: 14,
            },
          },
          yAxis: { type: "value", name: "USD ($)" },
          series: [
            {
              name: "Holding",
              type: "bar",
              stack: "c",
              color: "#1D4ED8",
              data: names.map((n) => Number(agg[n].holding_cost ?? 0)),
            },
            {
              name: "Ordering",
              type: "bar",
              stack: "c",
              color: "#7C3AED",
              data: names.map((n) => Number(agg[n].ordering_cost ?? 0)),
            },
            {
              name: "Shortage",
              type: "bar",
              stack: "c",
              color: "#B91C1C",
              data: names.map((n) => Number(agg[n].stockout_cost ?? 0)),
            },
          ],
        };
        const rows = names.map((k) => ({
          policy: rLabel(k),
          total_cost: Number(agg[k].total_relevant_cost ?? 0),
          holding: Number(agg[k].holding_cost ?? 0),
          ordering: Number(agg[k].ordering_cost ?? 0),
          shortage: Number(agg[k].stockout_cost ?? 0),
          fill_rate: Number(agg[k].fill_rate ?? 0) * 100,
          csl: Number(agg[k].cycle_service_level ?? 0) * 100,
          orders: Number(agg[k].order_count ?? 0),
        }));
        return (
          <div className="stack">
            <div className="metrics">
              <Card className="tabular-nums">
                <small>Total Store–SKUs</small>
                <div className="kpi">{Number(d.n_skus).toLocaleString()}</div>
                <small>All 10 M5 stores</small>
              </Card>
              <Card className="tabular-nums">
                <small>Evaluation Window</small>
                <div className="kpi">{String(d.eval_days)} days</div>
                <small>{formatEvalWindow(d.eval_window_d, d.eval_days)}</small>
              </Card>
              <Card className="tabular-nums">
                <small>Evaluated SKU-Days</small>
                <div className="kpi">
                  {Number(d.eval_sku_days).toLocaleString()}
                </div>
                <small>Conserved 4,628,919 demand units</small>
              </Card>
              <Card className="tabular-nums">
                <small>Artifact Status</small>
                <div className="kpi">{String(d.status)}</div>
                <small>Commit {String(d.git_commit)}</small>
              </Card>
            </div>
            <Card>
              <EChartBox
                title="10-Store, 112-Day Relevant Cost Breakdown (USD)"
                option={costOpt}
              />
            </Card>
            <Card className="stack">
              <div className="row spread wrap">
                <h2>Full-Scale Policy Comparison</h2>
                <div className="row" style={{ gap: 6 }}>
                  <button
                    type="button"
                    aria-pressed={viewMode === "Cost"}
                    className={`btn ${viewMode === "Cost" ? "primary" : "secondary"}`}
                    onClick={() => setViewMode("Cost")}
                  >
                    Cost Breakdown
                  </button>
                  <button
                    type="button"
                    aria-pressed={viewMode === "Service & Ops"}
                    className={`btn ${viewMode === "Service & Ops" ? "primary" : "secondary"}`}
                    onClick={() => setViewMode("Service & Ops")}
                  >
                    Service &amp; Ops
                  </button>
                </div>
              </div>
              <small>
                <strong>Primary result — RC2-C34 timing-corrected 10-store rerun</strong>{" "}
                (exact EOD <code>(t+1)//7</code> slicing, conserved{" "}
                <code>4,628,919</code> demand units across{" "}
                <code>3,414,880</code> SKU-days; provenance:{" "}
                {env.artifact_source === "bundled_aggregate_summary"
                  ? "bundled aggregate summary"
                  : "local full artifact"}
                ). Matched-policy LightGBM (R,s,S)+EOQ vs Seasonal Naive 7
                (R,s,S)+EOQ:{" "}
                <strong>+$26,993.02 (+5.90% from unrounded daily totals; $0.01 rounding vs totals)</strong>
                , 95% 7-day MBB CI [+$13,587.69, +$35,607.35] — a more accurate
                point forecast can still yield higher simulated cost under a given
                policy.
              </small>
              <details className="advanced-params">
                <summary>
                  Historical / Superseded Results (Frozen Phase 6D.6 — 7-day-early timing)
                </summary>
                <small style={{ display: "block", marginTop: 6 }}>
                  Preserved for auditability only (not primary). In frozen Phase
                  6D.6 (<code>weekly[t//7]</code>, 7 days early, zero future-target
                  leakage): SN7 (R,S) $959,522.85, SN7 (R,s,S)+EOQ $499,488.86,
                  STSB7 (R,s,S)+EOQ $514,100.59, LGBM (R,S) $1,118,631.14, LGBM
                  (R,s,S)+EOQ $512,196.25 (−46.62% vs SN7 (R,S); +$12,707.39 /
                  +2.54% vs SN7 (R,s,S)+EOQ).
                </small>
              </details>
              <DataTable
                id={`m5-fullscale-${viewMode === "Cost" ? "cost" : "ops"}`}
                density={density}
                data={rows}
                columns={
                  viewMode === "Cost"
                    ? [
                        { accessorKey: "policy", header: "Policy", size: 225 },
                        {
                          accessorKey: "total_cost",
                          header: "Total Cost",
                          size: 115,
                          cell: ({ row }) => formatUsd(row.original.total_cost),
                        },
                        {
                          accessorKey: "holding",
                          header: "Holding",
                          size: 105,
                          cell: ({ row }) => formatUsd(row.original.holding),
                        },
                        {
                          accessorKey: "ordering",
                          header: "Ordering",
                          size: 105,
                          cell: ({ row }) => formatUsd(row.original.ordering),
                        },
                        {
                          accessorKey: "shortage",
                          header: "Shortage",
                          size: 105,
                          cell: ({ row }) => formatUsd(row.original.shortage),
                        },
                      ]
                    : [
                        { accessorKey: "policy", header: "Policy", size: 235 },
                        {
                          accessorKey: "total_cost",
                          header: "Total Cost",
                          size: 115,
                          cell: ({ row }) => formatUsd(row.original.total_cost),
                        },
                        {
                          accessorKey: "fill_rate",
                          header: "Fill Rate",
                          size: 100,
                          cell: ({ row }) => formatPct(row.original.fill_rate, 2),
                        },
                        {
                          accessorKey: "csl",
                          header: "Cycle SL",
                          size: 100,
                          cell: ({ row }) => formatPct(row.original.csl, 2),
                        },
                        {
                          accessorKey: "orders",
                          header: "Orders",
                          size: 105,
                          cell: ({ row }) =>
                            row.original.orders.toLocaleString("en-US"),
                        },
                      ]
                }
              />
            </Card>
          </div>
        );
      }}
    </Load>
  );
}

export function Benchmarks() {
  const [tab, setTab] = useState("Holdout Leaderboard");
  return (
    <div className="stack">
      <div className="callout-info row spread wrap">
        <div>
          <strong>Official M5 Research Benchmarks (Read-Only)</strong>
          <small style={{ display: "block" }}>
            Strictly isolated from customer uploaded datasets. These historical
            research metrics do not describe or predict your uploaded files.
          </small>
        </div>
        <Badge tone="info">M5 Official · Read-Only</Badge>
      </div>
      <Tabs
        value={tab}
        onValueChange={setTab}
        items={[
          { label: "Holdout Leaderboard", content: <HoldoutTab /> },
          { label: "Policy Attribution", content: <AttributionTab /> },
          { label: "Fold 4 Calibration", content: <CalibrationTab /> },
          { label: "Full-Scale 30k × 112d", content: <FullScaleTab /> },
        ]}
      />
    </div>
  );
}
