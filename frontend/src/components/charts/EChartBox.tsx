import { useEffect, useRef, useState, type ReactNode } from "react";
import type { ECharts, EChartsOption } from "echarts";
import { Download } from "lucide-react";
import { useApp } from "../../app/AppContext";
import { Button, EmptyState, ErrorState, Skeleton } from "../ui";
import { saveFile } from "../../lib/csv";
interface Props {
  title: string;
  option: EChartsOption;
  loading?: boolean;
  empty?: boolean;
  error?: Error | null;
  retry?: () => void;
  table?: ReactNode;
  csv?: ReactNode;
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
}: Props) {
  const { theme } = useApp();
  const host = useRef<HTMLDivElement>(null),
    instance = useRef<ECharts>();
  const [showTable, setShowTable] = useState(false);
  const [failure, setFailure] = useState<Error | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [ready, setReady] = useState(false);
  const visible = !(loading || empty || error || failure || showTable);
  useEffect(() => {
    const node = host.current;
    if (!visible || !node) return;
    let disposed = false,
      observer: ResizeObserver | undefined;
    import("echarts")
      .then((lib) => {
        if (disposed) return;
        const chart = lib.init(node, theme === "dark" ? "dark" : undefined);
        instance.current = chart;
        const styles = getComputedStyle(node);
        chart.setOption({
          animation: !window.matchMedia("(prefers-reduced-motion: reduce)")
            .matches,
          backgroundColor: styles.getPropertyValue("--surface").trim(),
          textStyle: {
            fontFamily: "Inter, sans-serif",
            color: styles.getPropertyValue("--text").trim(),
          },
          ...option,
        });
        observer = new ResizeObserver(() => chart.resize());
        observer.observe(node);
        setReady(true);
      })
      .catch((e) => {
        if (!disposed) setFailure(e);
      });
    return () => {
      disposed = true;
      observer?.disconnect();
      instance.current?.dispose();
      instance.current = undefined;
      setReady(false);
    };
  }, [visible, theme, option, attempt]);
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
  return (
    <div className="stack">
      <div className="row wrap spread">
        <h2>{title}</h2>
        <div className="row">
          {csv}
          {table && (
            <Button onClick={() => setShowTable(!showTable)}>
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
      {showTable ? (
        table
      ) : (
        <div ref={host} role="img" aria-label={title} className="chart" />
      )}
    </div>
  );
}
