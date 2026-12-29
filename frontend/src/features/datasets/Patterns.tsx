import { memo, useState, type ReactNode } from "react";
import type { EChartsCoreOption } from "echarts/core";
import { useMedia } from "../../hooks/useMedia";
import { EChartBox } from "../../components/charts/EChartBox";
import { Card, Button } from "../../components/ui";
import { Facts } from "../../components/feedback/Records";
import type { Eda } from "../../types/responses";

type Props = { data: Eda };
function Plot({
  title,
  points,
  horizontal = false,
  line = false,
  unit = "Units",
  headerAction,
}: {
  title: string;
  points: [string, number | null][];
  horizontal?: boolean;
  line?: boolean;
  unit?: string;
  headerAction?: ReactNode;
}) {
  const isMobile = useMedia("(max-width: 639px)");
  const isNarrow = useMedia("(max-width: 860px)");
  const labelW = horizontal ? (isNarrow ? 112 : 168) : undefined;
  const categories = {
    type: "category" as const,
    data: points.map(([label]) => label),
    inverse: horizontal,
    axisLabel: {
      ...(horizontal
        ? { width: labelW, overflow: "truncate" as const, hideOverlap: false }
        : {
            interval: points.length <= 4 ? 0 : ("auto" as const),
            width: points.length <= 4 ? 86 : undefined,
            overflow: "truncate" as const,
            hideOverlap: points.length > 4,
          }),
      fontSize: isMobile ? 10 : 12,
    },
  };
  const values = {
    type: "value" as const,
    splitNumber: horizontal ? (isNarrow ? 3 : 4) : undefined,
    axisLabel: {
      hideOverlap: true,
      fontSize: isMobile ? 10 : 12,
    },
  };
  const option: EChartsCoreOption = {
    grid: {
      left: horizontal ? (isNarrow ? 120 : 178) : isMobile ? 42 : 55,
      right: isMobile ? 14 : 24,
      top: 22,
      bottom: isMobile ? 36 : 44,
    },
    tooltip: { trigger: "axis", renderMode: "richText" },
    xAxis: horizontal ? values : categories,
    yAxis: horizontal ? categories : values,
    series: [
      {
        name: unit,
        type: line ? "line" : "bar",
        data: points.map(([, v]) => v),
        color: "#0d9488",
        showSymbol: false,
        barMaxWidth: 36,
      },
    ],
  };
  return (
    <Card className="stack">
      {headerAction && <div className="row wrap spread">{headerAction}</div>}
      <EChartBox title={title} option={option} empty={!points.length} />
      <small>
        {title} · {unit}
      </small>
    </Card>
  );
}
export function Weekly({ data }: Props) {
  return (
    <Plot
      title="Weekly Seasonality"
      points={data.weekly_seasonality.map((p) => [
        p.day_of_week,
        p.mean_quantity,
      ])}
      unit="Mean units per observation"
    />
  );
}
export function Stores({
  data,
  title = "Store Breakdown",
}: Props & { title?: string }) {
  return (
    <Plot
      title={title}
      points={data.store_breakdown.map((p) => [p.store_id, p.total_quantity])}
    />
  );
}
export function TopProducts({ data }: Props) {
  const [categories, set] = useState(false);
  return (
    <Plot
      horizontal
      title={categories ? "Top Categories" : "Top Store–SKU Series"}
      headerAction={
        <div className="row">
          <Button aria-pressed={!categories} onClick={() => set(false)}>
            Store–SKUs
          </Button>
          <Button aria-pressed={categories} onClick={() => set(true)}>
            Categories
          </Button>
        </div>
      }
      points={
        categories
          ? [...data.category_breakdown]
              .sort((a, b) => b.total_quantity - a.total_quantity)
              .slice(0, 10)
              .map((p) => [p.category, p.total_quantity])
          : data.top_series
              .slice(0, 10)
              .map((p) => [p.item_id + " · " + p.store_id, p.total_quantity])
      }
    />
  );
}
export const Patterns = memo(function Patterns({ data }: Props) {
  const scatter: EChartsCoreOption = {
    tooltip: { renderMode: "richText" },
    grid: { left: 60, right: 55, bottom: 48, top: 36 },
    xAxis: {
      name: "ADI",
      min: 0,
      max: ({ max }: { max: number }) => Math.max(1.6, max * 1.05),
    },
    yAxis: {
      name: "CV²",
      min: 0,
      max: ({ max }: { max: number }) => Math.max(0.65, max * 1.05),
    },
    series: [
      {
        type: "scatter",
        color: "#0d9488",
        symbolSize: 8,
        data: data.intermittency_matrix.map((p) => ({
          name: p.item_id + " · " + p.store_id,
          value: [p.adi, p.cv2],
        })),
        markLine: {
          symbol: "none",
          lineStyle: { type: "dashed" },
          data: [{ xAxis: 1.32 }, { yAxis: 0.49 }],
        },
      },
    ],
  };
  return (
    <div className="tiles">
      <Weekly data={data} />
      <Plot
        title="Monthly Seasonality"
        points={data.monthly_seasonality.map((p) => [p.month, p.mean_quantity])}
        unit="Mean units per observation"
      />
      <Plot
        title="Active Assortment Over Time"
        points={data.active_assortment_series.map((p) => [
          p.date,
          p.active_series,
        ])}
        line
        unit="Active series"
      />
      <Plot
        title="Zero-Streak Distribution"
        points={data.zero_streak_distribution.map((p) => [
          p.bucket,
          p.streak_count,
        ])}
        unit="Streaks of observed zeros"
      />
      <Plot
        title="Category Breakdown"
        points={data.category_breakdown.map((p) => [
          p.category,
          p.total_quantity,
        ])}
      />
      <Stores data={data} />
      <Card className="stack">
        <EChartBox
          title="Intermittency Matrix"
          option={scatter}
          empty={!data.intermittency_matrix.length}
        />
        <small>
          Up to 250 leading series by demand. Lines mark ADI 1.32 and CV² 0.49.
        </small>
      </Card>
      {data.price_summary.available === true && (
        <Plot
          title="Price-Quantity Bands"
          points={data.price_quantity_bins.map((p) => [
            p.price_band,
            p.mean_quantity,
          ])}
          unit="Mean units per observation"
        />
      )}
      {Object.entries({
        Promo: data.promo_summary,
        Holiday: data.holiday_summary,
      }).map(([title, summary]) => (
        <Card className="stack" key={title}>
          <h2>{title}</h2>
          <p>
            Observational averages only. Differences do not establish causal
            lift.
          </p>
          {summary.available ? (
            <Facts
              data={Object.fromEntries(
                Object.entries(summary).filter(
                  ([k]) => k !== "observational_note" && k !== "available",
                ),
              )}
            />
          ) : (
            <small>No flagged observations available</small>
          )}
        </Card>
      ))}
    </div>
  );
});
