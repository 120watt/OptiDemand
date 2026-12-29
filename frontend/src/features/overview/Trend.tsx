import { memo, useState, useMemo } from "react";
import type { EChartsCoreOption } from "echarts/core";
import { Expand } from "lucide-react";
import type { Eda } from "../../types/responses";
import { useMedia } from "../../hooks/useMedia";
import { EChartBox } from "../../components/charts/EChartBox";
import { Records } from "../../components/feedback/Records";
import { Card, Button, Dialog } from "../../components/ui";
import { plural } from "../../lib/format";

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

function maxConsecutiveObserved(rows: { units: number | null }[]): number {
  let best = 0;
  let cur = 0;
  for (const r of rows) {
    if (r.units !== null) {
      cur += 1;
      if (cur > best) best = cur;
    } else {
      cur = 0;
    }
  }
  return best;
}

export const Trend = memo(function Trend({ points }: { points: Daily }) {
  const isMobile = useMedia("(max-width: 639px)");
  const [by, setBy] = useState("Daily");
  const [averages, setAverages] = useState<number[]>([]);
  const [expanded, setExpanded] = useState(false);

  const data = useMemo(() => aggregate(points, by), [points, by]);
  const maxRun = useMemo(() => maxConsecutiveObserved(data), [data]);
  const activeAverages = useMemo(
    () => averages.filter((n) => maxRun >= n),
    [averages, maxRun],
  );
  const unitWord = by === "Daily" ? "day" : by === "Weekly" ? "week" : "month";

  const { option, rows } = useMemo(() => {
    const rows = data.map(({ date, units }, i) => {
      const row: Record<string, string | number | null> = { date, units };
      for (const n of activeAverages) {
        const slice = data.slice(Math.max(0, i - n + 1), i + 1);
        row["MA" + n] =
          slice.length === n && slice.every((p) => p.units !== null)
            ? +(slice.reduce((sum, p) => sum + p.units!, 0) / n).toFixed(2)
            : null;
      }
      return row;
    });
    const option: EChartsCoreOption = {
      color: ["#0d9488", "#5686ed", "#d97706"],
      legend: { top: 0, type: "scroll" },
      grid: {
        left: isMobile ? 46 : 62,
        right: isMobile ? 12 : 24,
        bottom: isMobile ? 42 : 76,
        top: 40,
      },
      tooltip: { trigger: "axis", renderMode: "richText", confine: true },
      xAxis: {
        type: "category",
        data: data.map((p) => p.date),
        axisLabel: {
          hideOverlap: true,
          fontSize: isMobile ? 10 : 12,
        },
      },
      yAxis: {
        type: "value",
        axisLabel: { fontSize: isMobile ? 10 : 12 },
      },
      dataZoom: isMobile
        ? [{ type: "inside", zoomOnMouseWheel: false, moveOnTouchMove: false }]
        : [{ type: "inside" }, { type: "slider", height: 22 }],
      series: ["units", ...activeAverages.map((n) => "MA" + n)].map((name) => ({
        name: name === "units" ? "Total Demand (units)" : name,
        type: "line",
        showSymbol: data.length <= 24,
        symbolSize: isMobile ? 5 : 6,
        data: rows.map((r) => r[name] as number | null),
      })),
    };
    return { option, rows };
  }, [data, activeAverages, isMobile]);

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
          {[7, 28].map((n) => {
            const eligible = maxRun >= n;
            const reason = eligible
              ? `${n}-${unitWord} rolling moving average`
              : `Requires at least ${n} consecutive observed ${unitWord}s (longest run here is ${plural(maxRun, unitWord)}).`;
            return (
              <label
                key={n}
                className={`check-pill${eligible ? "" : " check-pill-disabled"}`}
                title={reason}
              >
                <input
                  type="checkbox"
                  disabled={!eligible}
                  checked={eligible && averages.includes(n)}
                  aria-label={`MA${n}`}
                  onChange={(e) =>
                    setAverages(
                      e.target.checked
                        ? [...new Set([...averages, n])]
                        : averages.filter((m) => m !== n),
                    )
                  }
                />
                <span>MA{n}</span>
                {!eligible && (
                  <span className="sr-only"> — {reason}</span>
                )}
              </label>
            );
          })}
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
