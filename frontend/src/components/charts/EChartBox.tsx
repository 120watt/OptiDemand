import { useEffect, useRef, useState, type ReactNode } from "react";
import type { EChartsCoreOption, EChartsType } from "echarts/core";
import { Download } from "lucide-react";
import { useApp } from "../../app/AppContext";
import { useMedia } from "../../hooks/useMedia";
import { Button, EmptyState, ErrorState, Skeleton } from "../ui";
import { saveFile } from "../../lib/csv";

interface Props {
  title: string;
  option: EChartsCoreOption;
  loading?: boolean;
  empty?: boolean;
  error?: Error | null;
  retry?: () => void;
  table?: ReactNode;
  csv?: ReactNode;
  height?: number;
}

let chartLibPromise: Promise<typeof import("echarts/core")> | null = null;
function loadECharts() {
  if (!chartLibPromise) {
    chartLibPromise = (async () => {
      const [core, charts, components, renderers] = await Promise.all([
        import("echarts/core"),
        import("echarts/charts"),
        import("echarts/components"),
        import("echarts/renderers"),
      ]);
      core.use([
        charts.LineChart,
        charts.BarChart,
        charts.ScatterChart,
        components.GridComponent,
        components.TooltipComponent,
        components.LegendComponent,
        components.DataZoomComponent,
        components.MarkLineComponent,
        components.MarkAreaComponent,
        components.TitleComponent,
        renderers.CanvasRenderer,
      ]);
      return core;
    })().catch((err) => {
      // Allow clean retry on transient dynamic-import failure.
      chartLibPromise = null;
      throw err;
    });
  }
  return chartLibPromise;
}

export function EChartBox({
  title,
  option,
  loading,
  empty,
  error,
  retry,
  table,
  csv,
  height,
}: Props) {
  const { theme } = useApp();
  const isMobile = useMedia("(max-width: 639px)");
  const host = useRef<HTMLDivElement>(null);
  const instance = useRef<EChartsType>();
  const [showTable, setShowTable] = useState(false);
  const [failure, setFailure] = useState<Error | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [ready, setReady] = useState(false);
  const visible = !(loading || empty || error || failure || showTable);

  useEffect(() => {
    const node = host.current;
    if (!visible || !node) return;
    let disposed = false;
    let observer: ResizeObserver | undefined;
    loadECharts()
      .then((lib) => {
        if (disposed) return;
        const chart = lib.init(node, theme === "dark" ? "dark" : undefined, {
          renderer: "canvas",
        });
        instance.current = chart;
        const styles = getComputedStyle(node);
        const rawTooltip = option.tooltip;
        const tooltipBase =
          rawTooltip && !Array.isArray(rawTooltip) && typeof rawTooltip === "object"
            ? rawTooltip
            : {};
        chart.setOption({
          animation: !window.matchMedia("(prefers-reduced-motion: reduce)")
            .matches,
          backgroundColor: styles.getPropertyValue("--surface").trim(),
          textStyle: {
            fontFamily: "Inter, sans-serif",
            color: styles.getPropertyValue("--text").trim(),
            fontSize: isMobile ? 11 : 12,
          },
          ...option,
          tooltip: {
            confine: true,
            triggerOn: "mousemove|click",
            renderMode: "richText",
            ...tooltipBase,
          },
        });
        observer = new ResizeObserver(() => chart.resize());
        observer.observe(node);
        setReady(true);
      })
      .catch((e) => {
        if (!disposed) setFailure(e as Error);
      });
    return () => {
      disposed = true;
      observer?.disconnect();
      instance.current?.dispose();
      instance.current = undefined;
      setReady(false);
    };
  }, [visible, theme, option, attempt, isMobile]);

  if (loading) return <Skeleton />;
  if (error && !retry) return <div role="alert">{error.message}</div>;
  if (error || failure)
    return (
      <ErrorState
        error={(error ?? failure)!}
        retry={() => {
          if (error) retry?.();
          else {
            setFailure(null);
            setAttempt((a) => a + 1);
          }
        }}
      />
    );
  if (empty) return <EmptyState title="No points to display" />;

  const chartHeight = height ?? (isMobile ? 280 : 340);

  return (
    <div className="stack">
      <div className="row wrap spread">
        <h2>{title}</h2>
        <div className="row wrap">
          {csv}
          {table && (
            <Button
              aria-pressed={showTable}
              onClick={() => setShowTable((prev) => !prev)}
            >
              {showTable ? "View chart" : "View as table"}
            </Button>
          )}
          {!showTable && (
            <Button
              disabled={!ready}
              onClick={() => {
                if (instance.current)
                  saveFile(
                    title + ".png",
                    instance.current.getDataURL({ type: "png", pixelRatio: 2 }),
                  );
              }}
            >
              <Download />
              PNG
            </Button>
          )}
        </div>
      </div>
      {/* Distinct keys prevent React from reusing the ECharts-mutated host div as the table container (which allowed dispose() to wipe the table). */}
      {showTable ? (
        <div key="table-view" className="chart-table-wrap">
          {table}
        </div>
      ) : (
        <div
          key="chart-view"
          ref={host}
          role="img"
          aria-label={title}
          className="chart chart-touch"
          style={{ height: chartHeight }}
        />
      )}
    </div>
  );
}
