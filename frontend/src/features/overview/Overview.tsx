import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Link, useLocation } from "react-router-dom";
import { ArrowRight, Database, Upload, ChartSpline, Boxes } from "lucide-react";
import { api } from "../../api/endpoints";
import { useApp } from "../../app/AppContext";
import { useDatasets, useVersions } from "../../hooks/useWorkspace";
import {
  Badge,
  Button,
  Card,
  EmptyState,
  ErrorState,
} from "../../components/ui";
import { Load, Facts } from "../../components/feedback/Records";
import { ForecastComparisonChart } from "../../components/charts/ForecastComparisonChart";
import { FilterBar, useAnalysis, useSeries } from "../datasets/Filters";
import { Stores, TopProducts, Weekly } from "../datasets/Patterns";
import { RecentJobs } from "../jobs/Jobs";
import { useHistory } from "../jobs/jobQueries";
import type { Eda } from "../../types/responses";
import { Trend } from "./Trend";
import { plural } from "../../lib/format";

const sampleName = "Sample Retail Dataset";
function Welcome() {
  const { select, setPanel } = useApp();
  const datasets = useDatasets();
  const client = useQueryClient();
  const sample = useMutation({
    mutationFn: async () => {
      const { data } = await datasets.refetch({ throwOnError: true });
      const existing = data?.items.find((d) => d.name === sampleName);
      if (existing) return existing;
      const file = new File([await api.sample()], "sample.csv", {
        type: "text/csv",
      });
      return api.upload({ file, name: sampleName });
    },
    onSuccess: (d) => {
      select(d.id, String(d.current_version));
      void client.invalidateQueries({ queryKey: ["datasets"] });
    },
  });
  return (
    <Card className="welcome stack">
      <div className="welcome-icon">
        <Database />
      </div>
      <h2>Plan demand and inventory</h2>
      <p>
        {datasets.data?.items.length
          ? "Choose a dataset above or import a new sales history."
          : "Start with your sales history or explore the workflow with sample retail data."}
      </p>
      <div className="flow">
        <span>
          <Upload />
          1. Import Data
        </span>
        <ArrowRight />
        <span>
          <ChartSpline />
          2. Forecast Demand
        </span>
        <ArrowRight />
        <span>
          <Boxes />
          3. Plan Inventory
        </span>
      </div>
      <div className="row wrap">
        <Link className="btn primary" to="/datasets?import=1">
          Upload Dataset
        </Link>
        <Button disabled={sample.isPending} onClick={() => sample.mutate()}>
          {sample.isPending ? "Opening sample…" : "Try Sample Data"}
        </Button>
      </div>
      <Link to="/benchmarks">Explore M5 Benchmarks</Link>
      {sample.error && <p role="alert">{sample.error.message}</p>}
      {datasets.error && (
        <>
          <ErrorState
            error={datasets.error}
            retry={() => void datasets.refetch()}
          />
          <Button onClick={() => setPanel("settings")}>
            Connection settings
          </Button>
        </>
      )}
    </Card>
  );
}
const number = new Intl.NumberFormat(undefined, { maximumFractionDigits: 4 });
function KPIs({ data: d }: { data: Eda }) {
  const prior = d.previous_period_comparison;
  const tiles = [
    {
      title: "Total Demand",
      value: d.total_quantity,
      suffix: " units",
      delta: prior?.total_quantity_delta_pct,
      note: "No prior period",
    },
    {
      title: "Average Daily Demand",
      value: d.avg_daily_total_quantity,
      suffix: "",
      delta: prior?.avg_daily_delta_pct,
      note: "No prior period",
    },
    {
      title: "Zero-Sales Share",
      value: d.zero_sales_pct,
      suffix: "%",
      note: "Recorded zeros (not stockouts)",
    },
    {
      title: "Data Coverage",
      value: d.data_coverage_pct,
      suffix: "%",
      note: "Observed vs calendar span",
    },
  ];
  return (
    <div className="metrics">
      {tiles.map((t) => (
        <Card className="tabular-nums" key={t.title}>
          <small>{t.title}</small>
          <div className="kpi">
            {number.format(t.value)}
            {t.suffix}
          </div>
          {prior && t.delta != null ? (
            <div className="row wrap">
              <Badge tone="info">
                {t.delta > 0 ? "+" : ""}
                {t.delta}%
              </Badge>
              <small>vs. prior {plural(prior.period_days, "day")}</small>
            </div>
          ) : (
            <small>
              {prior && "delta" in t
                ? "Prior demand was 0"
                : t.note}
            </small>
          )}
        </Card>
      ))}
    </div>
  );
}
function Dashboard({ data: d }: { data: Eda }) {
  const { dataset } = useApp();
  const { search } = useLocation();
  const series = useSeries(d.dataset_version, d.top_series[0]);
  const versions = useVersions(dataset);
  const report = versions.data?.find(
    (v) => v.version === d.dataset_version,
  )?.validation_report;
  const history = useHistory();
  const details = new URLSearchParams(search);
  details.set("version", String(d.dataset_version));
  details.set("tab", "quality");
  const quality = "/datasets?" + details;
  const jobs = "/jobs" + search;
  const exceptions: {
    label: string;
    detail: string;
    to: string;
    tone: "info" | "warning" | "negative";
  }[] = [];
  if (
    d.previous_period_comparison?.total_quantity_delta_pct != null &&
    Math.abs(d.previous_period_comparison.total_quantity_delta_pct) >= 15
  ) {
    const pc = d.previous_period_comparison;
    const pct = pc.total_quantity_delta_pct!;
    exceptions.push({
      label: `Material demand ${pct > 0 ? "increase" : "decrease"} (${pct > 0 ? "+" : ""}${pct}%)`,
      detail: `Measured vs prior ${pc.period_days}d (${pc.previous_start}..${pc.previous_end}), threshold ±15%. Inspect promotions, assortment, or seasonal shift.`,
      tone: Math.abs(pct) >= 30 ? "warning" : "info",
      to: "/forecasting" + search,
    });
  }
  if (d.missing_calendar_dates_in_span > 0)
    exceptions.push({
      label: plural(d.missing_calendar_dates_in_span, "missing calendar date"),
      detail: "Observed gap inside series date spans (separate from recorded zero sales; on-hand stockout labels are unavailable). Review upstream feed completeness.",
      tone: "warning",
      to: quality,
    });
  if (d.price_summary && d.price_summary.available === false)
    exceptions.push({
      label: "No valid price column detected",
      detail: "Inventory simulations will use the configurable fallback retail price proxy until prices are provided.",
      tone: "warning",
      to: quality,
    });
  for (const [key, sing, plur] of [
    ["null_price_rows", "null price", "null prices"],
    [
      "invalid_or_nonpositive_price_rows",
      "invalid or nonpositive price",
      "invalid or nonpositive prices",
    ],
  ]) {
    const count = Number(report?.[key]);
    if (count > 0)
      exceptions.push({
        label: plural(count, sing, plur) + " across this version",
        detail: "Non-positive or blank prices fall back to median valid price or default_retail_price during cost calculations.",
        tone: "warning",
        to: quality,
      });
  }
  const share = Number(d.intermittency_summary.intermittent_series_share_pct);
  if (share > 0)
    exceptions.push({
      label: share + "% intermittent series",
      detail: "Threshold: ≥30% recorded zero-sales days (on-hand stockout labels are unavailable). Consider Seasonal TSB or Croston SBA baselines.",
      tone: "info",
      to: quality,
    });
  const shortHistCount = d.top_series.filter(
    (t) =>
      typeof (t as { obs_days?: number }).obs_days === "number" &&
      (t as { obs_days?: number }).obs_days! < 28,
  ).length;
  if (shortHistCount > 0)
    exceptions.push({
      label: `${plural(shortHistCount, "top series")} under 28 observed days`,
      detail: "LightGBM Tweedie requires ≥28 pre-validation days; short-history items fall back to simpler baselines.",
      tone: "info",
      to: "/forecasting" + search,
    });
  for (const j of history.data?.items ?? [])
    if (["paused", "failed", "waiting_resources"].includes(j.status))
      exceptions.push({
        label: j.job_type.replaceAll("_", " ") + " · " + j.status,
        detail: "Open Jobs & Experiments to inspect stage logs, resource telemetry, or retry.",
        tone: j.status === "failed" ? "negative" : "warning",
        to: jobs,
      });
  if (
    Object.values(series.data?.future_predictions ?? {}).some(
      (p) => (p.truncated_days ?? 0) > 0,
    )
  )
    exceptions.push({
      label: "Forecast stops at trained horizon",
      detail: "Requested horizon exceeded saved trained_horizon_days; tail days were omitted rather than extrapolated.",
      tone: "info",
      to: "/forecasting" + search,
    });
  else if (
    Object.values(series.data?.future_predictions ?? {}).some(
      (p) => p.extrapolated_days > 0,
    )
  )
    exceptions.push({
      label: "Forecast includes extrapolated days",
      detail: "Tail days repeat recent predictions without calibrated uncertainty intervals.",
      tone: "info",
      to: "/forecasting" + search,
    });
  return (
    <>
      <KPIs data={d} />
      <Trend points={d.daily_total_series} />
      <div className="tiles">
        <Card className="stack">
          <div className="row wrap spread">
            <h2>Data Quality</h2>
            <Link to={quality}>Inspect version</Link>
          </div>
          <Facts
            data={{
              Rows: d.row_count,
              Series: d.unique_series_count,
              "Missing calendar dates": d.missing_calendar_dates_in_span,
              "Zero-sales share": d.zero_sales_pct + "%",
            }}
          />
          <p>Missing days stay separate from recorded zero sales.</p>
        </Card>
        <Card className="stack">
          <h2>Items Requiring Attention</h2>
          {exceptions.map((item, i) => (
            <div key={i} className="stack" style={{ gap: 2 }}>
              <div className="row">
                <Badge tone={item.tone}>
                  {item.tone === "negative"
                    ? "Error"
                    : item.tone === "warning"
                      ? "Review"
                      : "Info"}
                </Badge>
                <Link to={item.to}>{item.label}</Link>
              </div>
              <small style={{ color: "var(--text-muted)" }}>{item.detail}</small>
            </div>
          ))}
          {!exceptions.length && (
            <small>No exceptions in the available results.</small>
          )}
          {versions.error && (
            <ErrorState
              error={versions.error}
              retry={() => void versions.refetch()}
            />
          )}
        </Card>
      </div>
      <Load query={series}>
        {(s) =>
          s.available_models.length ? (
            <div className="stack">
              <h2>SKU Forecast Comparison</h2>
              <p>
                Latest history and saved predictions for the leading matching
                SKU.
              </p>
              <ForecastComparisonChart
                data={s}
                buildCrossLinks={(activeModel) => {
                  const qs = `dataset=${encodeURIComponent(dataset)}&version=${d.dataset_version}&store=${encodeURIComponent(s.sku_meta.store_id)}&item=${encodeURIComponent(s.sku_meta.item_id)}${activeModel ? `&model=${encodeURIComponent(activeModel)}` : ""}`;
                  return {
                    inventoryHref: `/inventory?${qs}`,
                    riskHref: `/risk?${qs}`,
                  };
                }}
              />
            </div>
          ) : (
            <Card className="stack">
              <h2>No trained models for this dataset yet</h2>
              <p>
                Train statistical baselines or LightGBM Tweedie in Forecasting,
                or inspect the dataset and build historical features now.
              </p>
              <div className="row wrap">
                <Link className="btn primary" to={"/forecasting" + search}>
                  Open Forecasting
                </Link>
                <Link to={"/datasets" + search}>View Datasets</Link>
                <Link className="btn" to={jobs}>
                  Open Jobs
                </Link>
              </div>
            </Card>
          )
        }
      </Load>
      <div className="tiles tiles-start">
        <TopProducts data={d} />
        <Card className="stack">
          <div className="row wrap spread">
            <h2>Recent Jobs &amp; Experiments</h2>
            <Link to={jobs}>View all</Link>
          </div>
          <Load query={history}>
            {(h) => <RecentJobs items={h.items.slice(0, 5)} />}
          </Load>
        </Card>
        <Weekly data={d} />
        <Stores data={d} title="Store Comparison" />
      </div>
    </>
  );
}
export function Overview() {
  const { dataset } = useApp();
  const { eda } = useAnalysis();
  if (!dataset) return <Welcome />;
  return (
    <>
      <FilterBar options={eda.data?.available_filters} />
      <Load query={eda}>
        {(d) =>
          d.row_count ? (
            <Dashboard data={d} />
          ) : (
            <EmptyState title="No matching records">
              <p>Adjust or clear your filters.</p>
            </EmptyState>
          )
        }
      </Load>
    </>
  );
}
