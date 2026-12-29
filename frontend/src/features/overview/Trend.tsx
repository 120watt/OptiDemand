import { memo, useState, useMemo } from "react";
import type { EChartsOption } from "echarts";
import { Expand } from "lucide-react";
import type { Eda } from "../../types/responses";
import { EChartBox } from "../../components/charts/EChartBox";
import { Records } from "../../components/feedback/Records";
import { Card, Button, Dialog } from "../../components/ui";
type Daily = Eda["daily_total_series"];
const day = 86400000;
function aggregate(points: Daily, by: string) {
  const buckets = new Map<string, number>();
  for (const { date, total_quantity } of points) {
    const d = new Date(date);
    if (by === "Weekly")
      d.setUTCDate(d.getUTCDate() - ((d.getUTCDay() + 6) % 7));
    if (by === "Monthly") d.setUTCDate(1);
    const key = d.toISOString().slice(0, 10);
    buckets.set(key, (buckets.get(key) ?? 0) + total_quantity);
  }
  // Break the line across unobserved periods without imputing zero demand.
  const rows: { date: string; units: number | null }[] = [];
  let previous: string | undefined;
  for (const [date, units] of buckets) {
    if (previous) {
      const next = new Date(previous);
      if (by === "Monthly") next.setUTCMonth(next.getUTCMonth() + 1);
      else next.setTime(+next + day * (by === "Daily" ? 1 : 7));
      if (+next < Date.parse(date))
        rows.push({ date: next.toISOString().slice(0, 10), units: null });
    }
    rows.push({ date, units: +units.toFixed(2) });
    previous = date;
  }
  return rows;
}
export const Trend = memo(function Trend({ points }: { points: Daily }) {
  const [by, setBy] = useState("Daily"),
    [averages, setAverages] = useState<number[]>([]),
    [expanded, setExpanded] = useState(false);
  const { option, rows } = useMemo(() => {
    const data = aggregate(points, by);
    const rows = data.map(({ date, units }, i) => {
      const row: Record<string, string | number | null> = { date, units };
      for (const n of averages) {
        const slice = data.slice(Math.max(0, i - n + 1), i + 1);
        row["MA" + n] =
          slice.length === n && slice.every((p) => p.units !== null)
            ? +(slice.reduce((sum, p) => sum + p.units!, 0) / n).toFixed(2)
            : null;
      }
      return row;
    });
    const option: EChartsOption = {
      color: ["#0d9488", "#5686ed", "#d97706"],
      legend: { top: 0 },
      grid: { left: 65, right: 24, bottom: 80, top: 45 },
      tooltip: { trigger: "axis", renderMode: "richText" },
      xAxis: { type: "category", data: data.map((p) => p.date) },
      yAxis: { type: "value" },
      dataZoom: [{ type: "inside" }, { type: "slider", height: 22 }],
      series: ["units", ...averages.map((n) => "MA" + n)].map((name) => ({
        name: name === "units" ? "Total Demand (units)" : name,
        type: "line",
        showSymbol: false,
        data: rows.map((r) => r[name] as number | null),
      })),
    };
    return { option, rows };
  }, [points, by, averages]);
  const content = (
    <div className="stack trend">
      <div className="row wrap spread trend-head">
        <div className="row wrap">
          {["Daily", "Weekly", "Monthly"].map((v) => (
            <Button key={v} aria-pressed={v === by} onClick={() => setBy(v)}>
              {v}
            </Button>
          ))}
        </div>
        <div className="row wrap">
          {[7, 28].map((n) => (
            <label key={n} className="check-pill">
              <input
                type="checkbox"
                checked={averages.includes(n)}
                onChange={(e) =>
                  setAverages(
                    e.target.checked
                      ? [...averages, n]
                      : averages.filter((m) => m !== n),
                  )
                }
              />
              MA{n}
            </label>
          ))}
          {!expanded && (
            <Button onClick={() => setExpanded(true)}>
              <Expand />
              Expand
            </Button>
          )}
        </div>
      </div>
      <EChartBox
        title="Historical Demand Trend"
        option={option}
        table={<Records rows={rows} />}
      />
      <small>
        Units per{" "}
        {by === "Daily"
          ? "day"
          : by === "Weekly"
            ? "week starting Monday"
            : "month"}
        . Moving averages use consecutive periods at this scale. Gaps mark
        missing periods.
      </small>
    </div>
  );
  return (
    <Card>
      {expanded ? (
        <Dialog open title="Demand history" onClose={() => setExpanded(false)}>
          {content}
        </Dialog>
      ) : (
        content
      )}
    </Card>
  );
});
