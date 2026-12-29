import { useMemo, useState } from "react";
import { useApp } from "../../app/AppContext";
import type { SkuSeries } from "../../types/series";
import { csv, saveFile } from "../../lib/csv";
import { Button, Select, Card, Badge } from "../ui";
import { EChartBox } from "./EChartBox";
import { forecastView, modelName, type Intervals } from "./forecast";
import { plural } from "../../lib/format";
function fmt(v: number | null, unit = "") {
  return v === null ? "—" : v.toFixed(2) + unit;
}
export function ForecastComparisonChart({
  data,
  intervals,
}: {
  data: SkuSeries;
  intervals?: Intervals;
}) {
  const { theme } = useApp();
  const [selected, setSelected] = useState("lgbm_tweedie"),
    [compare, setCompare] = useState(""),
    [all, setAll] = useState(false);
  const [history, setHistory] = useState(56),
    [horizon, setHorizon] = useState(14),
    [band, setBand] = useState(false);
  const models = useMemo(
    () => [
      ...new Set([
        ...Object.keys(data.val_predictions),
        ...Object.keys(data.future_predictions),
      ]),
    ],
    [data],
  );
  const primary = models.includes(selected) ? selected : models[0];
  const shown = useMemo(
    () =>
      primary
        ? [
            primary,
            ...models.filter((m) => m !== primary && (all || m === compare)),
          ]
        : [],
    [models, primary, all, compare],
  );
  const { option, metrics, rows, canBand, legend } = useMemo(
    () =>
      forecastView(
        data,
        shown,
        history,
        horizon,
        theme === "dark",
        band,
        intervals,
      ),
    [data, shown, history, horizon, theme, band, intervals],
  );
  return (
    <Card className="stack">
      <div className="row wrap">
        <label>
          Primary model
          <Select
            disabled={!models.length}
            value={primary ?? ""}
            onChange={(e) => {
              setSelected(e.target.value);
              setCompare("");
              setBand(false);
            }}
          >
            {!models.length && <option value="">No predictions</option>}
            {models.map((m) => (
              <option value={m} key={m}>
                {modelName(m)}
              </option>
            ))}
          </Select>
        </label>
        <label>
          Compare with
          <Select
            disabled={all || models.length < 2}
            value={compare}
            onChange={(e) => setCompare(e.target.value)}
          >
            <option value="">None</option>
            {models
              .filter((m) => m !== primary)
              .map((m) => (
                <option value={m} key={m}>
                  {modelName(m)}
                </option>
              ))}
          </Select>
        </label>
        <Button
          aria-pressed={all}
          disabled={models.length < 2}
          onClick={() => setAll(!all)}
        >
          Compare all
        </Button>
        <label>
          History
          <Select
            value={history}
            onChange={(e) => setHistory(Number(e.target.value))}
          >
            {[14, 28, 56, 90].map((n) => (
              <option key={n} value={n}>
                {n}d
              </option>
            ))}
          </Select>
        </label>
        <label>
          Horizon
          <Select
            value={horizon}
            onChange={(e) => setHorizon(Number(e.target.value))}
          >
            {[7, 14, 28].map((n) => (
              <option key={n} value={n}>
                {n}d
              </option>
            ))}
          </Select>
        </label>
        <label
          title={
            canBand
              ? "Direct predictions only"
              : "No valid intervals for this model"
          }
        >
          <input
            type="checkbox"
            disabled={!canBand}
            checked={canBand && band}
            onChange={(e) => setBand(e.target.checked)}
          />
          P10–P90
        </label>
      </div>
      <EChartBox
        title={data.sku_meta.store_id + " · " + data.sku_meta.item_id}
        option={option}
        empty={!data.dates.length}
        csv={
          <Button
            onClick={() =>
              saveFile(
                "series.csv",
                new Blob([csv(rows)], { type: "text/csv" }),
              )
            }
          >
            CSV
          </Button>
        }
        table={
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  {rows[0].map((v, i) => (
                    <th key={i}>{v}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.slice(1).map((row, i) => (
                  <tr key={i}>
                    {row.map((v, j) => (
                      <td key={j}>{v ?? "—"}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        }
      />
      <div className="row wrap">
        {legend.map((l) => (
          <span className="row" key={l.name}>
            <svg width="28" height="10" aria-hidden="true">
              <path
                d="M0 5H28"
                stroke={l.color}
                strokeWidth="2.5"
                strokeDasharray={
                  Array.isArray(l.dash)
                    ? l.dash.join(" ")
                    : l.dash === "dashed"
                      ? "7 4"
                      : l.dash === "dotted"
                        ? "2 3"
                        : undefined
                }
              />
            </svg>
            {l.name}
          </span>
        ))}
      </div>
      <small>
        Shading marks future dates. Gaps indicate missing values. Scores use
        visible validation dates with both observations and predictions. Bias is
        mean prediction minus actual.
      </small>
      {metrics.map((m) => (
        <div className="row wrap tabular-nums" key={m.model}>
          <strong>{modelName(m.model)}</strong>
          <span>{plural(m.count, "pair")}</span>
          <span>MAE {fmt(m.mae)}</span>
          <span>RMSE {fmt(m.rmse)}</span>
          <span>WMAPE {fmt(m.wmape, "%")}</span>
          <span>Bias {fmt(m.bias)}</span>
          {m.available < horizon && (
            <Badge tone="warning">
              {m.available} of {plural(horizon, "future day")} available
            </Badge>
          )}
          {m.available >
            data.future_predictions[m.model]?.trained_horizon_days && (
            <Badge tone="warning">Dashed tail is extrapolated</Badge>
          )}
        </div>
      ))}
    </Card>
  );
}
