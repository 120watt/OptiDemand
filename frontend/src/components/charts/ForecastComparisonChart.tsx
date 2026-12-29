import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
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

export type IntervalStatusInfo = {
  state: "idle" | "loading" | "ready" | "missing" | "fallback" | "error";
  message: string;
};

export function ForecastComparisonChart({
  initialModel,
  onModelChange,
  data,
  intervals,
  horizon: controlledHorizon,
  onHorizonChange,
  includeExtension = false,
  onIncludeExtensionChange,
  intervalStatusByModel,
  crossLinks,
  buildCrossLinks,
}: {
  initialModel?: string | null;
  onModelChange?: (model: string) => void;
  data: SkuSeries;
  intervals?: Intervals;
  horizon?: number;
  onHorizonChange?: (h: number) => void;
  includeExtension?: boolean;
  onIncludeExtensionChange?: (v: boolean) => void;
  intervalStatusByModel?: Record<string, IntervalStatusInfo>;
  crossLinks?: { inventoryHref: string; riskHref: string };
  buildCrossLinks?: (activeModel: string | null) => {
    inventoryHref: string;
    riskHref: string;
  };
}) {
  const { theme } = useApp();
  const [selected, setSelected] = useState(initialModel || "xgb_tweedie");
  const [compare, setCompare] = useState("");
  const [all, setAll] = useState(false);
  const [history, setHistory] = useState(56);
  const [localHorizon, setLocalHorizon] = useState(14);
  const [band, setBand] = useState(false);

  const horizon = controlledHorizon ?? localHorizon;
  const setHorizon = (next: number) => {
    setLocalHorizon(next);
    onHorizonChange?.(next);
  };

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

  const pStatus = primary ? intervalStatusByModel?.[primary] : undefined;
  const bandHint = canBand
    ? pStatus?.message ||
      "Direct-horizon P10–P90 residual intervals enabled (extrapolated tail excluded)."
    : pStatus?.message ||
      "No valid calibrated direct-horizon intervals for the selected model.";

  const resolvedLinks = buildCrossLinks
    ? buildCrossLinks(primary ?? null)
    : crossLinks;

  const idBase = `fc-${data.sku_meta.store_id}-${data.sku_meta.item_id}`.replace(
    /[^A-Za-z0-9_-]/g,
    "_",
  );

  return (
    <Card className="stack">
      <div className="row wrap">
        <label htmlFor={`${idBase}-primary`}>
          Primary model
          <Select
            id={`${idBase}-primary`}
            aria-label="Primary model"
            disabled={!models.length}
            value={primary ?? ""}
            onChange={(e) => {
              setSelected(e.target.value);
              onModelChange?.(e.target.value);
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
        <label htmlFor={`${idBase}-compare`}>
          Compare with
          <Select
            id={`${idBase}-compare`}
            aria-label="Compare with"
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
        <label htmlFor={`${idBase}-history`}>
          History
          <Select
            id={`${idBase}-history`}
            aria-label="History window"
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
        <label htmlFor={`${idBase}-horizon`}>
          Horizon
          <Select
            id={`${idBase}-horizon`}
            aria-label="Forecast horizon"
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
          htmlFor={`${idBase}-band`}
          className={`check-pill${canBand ? "" : " check-pill-disabled"}`}
          title={bandHint}
        >
          <input
            id={`${idBase}-band`}
            type="checkbox"
            aria-label="Show P10–P90 prediction interval"
            disabled={!canBand}
            checked={canBand && band}
            onChange={(e) => setBand(e.target.checked)}
          />
          <span>P10–P90</span>
        </label>
        {onIncludeExtensionChange && (
          <label
            htmlFor={`${idBase}-ext`}
            className="check-pill"
            title="Optionally plot uncalibrated periodic tail extensions beyond trained_horizon_days as a dashed line"
          >
            <input
              id={`${idBase}-ext`}
              type="checkbox"
              aria-label="Show extended tail (uncalibrated)"
              checked={includeExtension}
              onChange={(e) => onIncludeExtensionChange(e.target.checked)}
            />
            <span>Extended tail</span>
          </label>
        )}
      </div>
      {((primary && pStatus) || resolvedLinks) && (
        <div className="row spread wrap">
          {primary && pStatus ? (
            <small
              role={pStatus.state === "error" ? "alert" : undefined}
              className={pStatus.state === "error" ? "negative" : undefined}
            >
              {data.future_predictions[primary]?.origin_date
                ? bandHint.replace(/\.$/, "")
                : bandHint}
              {data.future_predictions[primary]?.origin_date
                ? ` · Forecast origin: ${data.future_predictions[primary].origin_date}`
                : ""}
            </small>
          ) : (
            <small>
              {primary && data.future_predictions[primary]?.origin_date
                ? `Forecast origin: ${data.future_predictions[primary].origin_date}`
                : ""}
            </small>
          )}
          {resolvedLinks && (
            <div className="row wrap" style={{ gap: 8 }}>
              <Link className="link" to={resolvedLinks.inventoryHref}>
                Plan this SKU →
              </Link>
              <Link className="link" to={resolvedLinks.riskHref}>
                Stress-test →
              </Link>
            </div>
          )}
        </div>
      )}
      <EChartBox
        title={data.sku_meta.store_id + " · " + data.sku_meta.item_id}
        option={option}
        empty={!data.dates.length}
        csv={
          <Button
            onClick={() =>
              saveFile(
                `series_${data.sku_meta.store_id}_${data.sku_meta.item_id}.csv`,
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
                      <td key={j}>{v === null || v === undefined ? "—" : v}</td>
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
        {canBand && band && primary && (
          <span className="row">
            <svg width="28" height="12" aria-hidden="true">
              <rect
                x="0"
                y="1"
                width="28"
                height="10"
                rx="2"
                fill={legend.find((x) => x.name === modelName(primary))?.color ?? "#0F766E"}
                opacity="0.22"
              />
            </svg>
            {modelName(primary)} P10–P90 band
          </span>
        )}
        {includeExtension &&
          primary &&
          (data.future_predictions[primary]?.extension?.dates.length ?? 0) > 0 && (
            <span className="row">
              <svg width="28" height="10" aria-hidden="true">
                <path
                  d="M0 5H28"
                  stroke={legend.find((x) => x.name === modelName(primary))?.color ?? "#0F766E"}
                  strokeWidth="2.5"
                  strokeDasharray="7 4"
                  opacity="0.78"
                />
              </svg>
              {modelName(primary)} extended tail (uncalibrated)
            </span>
          )}
      </div>
      <small>
        <strong>Validation vs future forecasts:</strong> Lines left of the
        dashed vertical forecast-origin line are historical chronological
        validation predictions; shaded lines right of it are forward future
        forecasts from a newer origin — the natural break between them is
        intentional. Missing calendar dates stay gapped (never 0). Scores use
        visible validation dates with both observations and predictions; Bias is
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
