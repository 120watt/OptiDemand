import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api, type Filters } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { useApp } from "../../app/AppContext";
import { useVersions } from "../../hooks/useWorkspace";
import {
  Badge,
  Button,
  Card,
  Select,
  Tabs,
  EmptyState,
} from "../../components/ui";
import {
  Facts,
  Load,
  Records,
  display,
  humanizeCode,
} from "../../components/feedback/Records";
import { ForecastComparisonChart } from "../../components/charts/ForecastComparisonChart";
import { saveFile } from "../../lib/csv";
import { plural } from "../../lib/format";
import { FilterBar, useAnalysis, useSeries } from "./Filters";
import { Patterns } from "./Patterns";
import type { Eda } from "../../types/responses";

type Version = Awaited<ReturnType<typeof api.versions>>[number];
function Summary({ v }: { v: Version }) {
  const report = v.validation_report;
  return (
    <Card className="stack">
      <Facts
        data={{
          Rows: v.row_count,
          Series: v.unique_series_count,
          From: v.date_min,
          Through: v.date_max,
          "Observed zero sales rows": report.observed_zero_sales_rows,
          "Missing calendar dates": report.missing_calendar_dates_in_span,
        }}
      />
      <h2>Source and mapping</h2>
      <Facts
        data={{
          File: v.original_filename,
          "Fingerprint SHA-256": v.fingerprint_sha256,
          "Parquet SHA-256": v.parquet_sha256,
          "Mapping source": humanizeCode(String(report.mapping_source ?? "")),
          "Column mapping": v.column_mapping,
          "Detected optional columns": report.detected_optional_columns,
          "Explicitly excluded columns": report.explicitly_excluded_columns,
          "Unmapped file columns": report.unmapped_file_columns,
        }}
      />
      <aside className="note">
        <h2>Data limitations</h2>
        <p>{display(report.data_limitations_disclosure)}</p>
        <h2>Feature usage</h2>
        <p>{display(report.feature_usage_disclosure)}</p>
      </aside>
    </Card>
  );
}
function useQuality(version: number, compare_version?: number) {
  const { dataset } = useApp();
  const params = { version, compare_version };
  return useQuery({
    queryKey: queryKeys.qualityExamples(dataset, params),
    queryFn: ({ signal }) => api.qualityExamples(dataset, params, signal),
  });
}
function Quality({ v }: { v: Version }) {
  const examples = useQuality(v.version);
  return (
    <div className="stack">
      <p>
        A missing date has no observation, so it stays a gap. A recorded zero
        means no sales were observed. Neither confirms a stockout.
      </p>
      <Facts
        data={{
          "Null prices": v.validation_report.null_price_rows,
          "Invalid or nonpositive prices":
            v.validation_report.invalid_or_nonpositive_price_rows,
        }}
      />
      <Load query={examples}>
        {(data) => (
          <>
            {Object.entries({
              "Missing Calendar Date Gaps": data.sample_missing_date_gaps,
              "Observed Zero Sales Rows": data.sample_zero_sales_rows,
              "Missing Price Rows": data.sample_missing_price_rows,
            }).map(([title, rows]) => (
              <Card className="stack" key={title}>
                <h2>{title}</h2>
                <Records rows={rows} />
              </Card>
            ))}
          </>
        )}
      </Load>
    </div>
  );
}
function Comparison({
  version,
  against,
}: {
  version: number;
  against: number;
}) {
  const query = useQuality(version, against);
  return (
    <Load query={query}>
      {({ version_diff: d }) =>
        d ? (
          <>
            <h2>
              Changes from v{d.version_a} to v{d.version_b}
            </h2>
            <Facts
              data={{
                "Row delta": d.row_count_delta,
                "Series delta": d.unique_series_delta,
                "Missing dates delta": d.missing_dates_delta,
                "Zero sales delta": d.zero_sales_delta,
                "Start date changed": d.date_min_changed,
                "End date changed": d.date_max_changed,
                "Mapping changed": d.mapping_changed,
                "Fingerprint changed": d.fingerprint_changed,
              }}
            />
          </>
        ) : (
          <p>Comparison unavailable</p>
        )
      }
    </Load>
  );
}
function Versions({ versions, v }: { versions: Version[]; v: Version }) {
  const [against, set] = useState("");
  const { dataset, select } = useApp();
  return (
    <Card className="stack">
      <div className="row spread wrap">
        <h2>Immutable versions</h2>
        <Link
          className="btn primary"
          to={"?import=1&target=" + encodeURIComponent(dataset)}
        >
          Upload New Version
        </Link>
      </div>
      <div className="table-scroll version-table-desktop">
        <table>
          <thead>
            <tr>
              {[
                "Version",
                "File",
                "Rows",
                "Series",
                "From",
                "Through",
                "Created",
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {versions.map((x) => (
              <tr key={x.id}>
                <td>
                  <Button
                    aria-pressed={x.version === v.version}
                    onClick={() => select(dataset, String(x.version))}
                  >
                    v{x.version}
                  </Button>
                </td>
                <td>{x.original_filename}</td>
                <td className="tabular-nums">{x.row_count}</td>
                <td className="tabular-nums">{x.unique_series_count}</td>
                <td className="tabular-nums">{x.date_min}</td>
                <td className="tabular-nums">{x.date_max}</td>
                <td className="tabular-nums">
                  {new Date(x.created_at).toLocaleDateString()}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="version-cards-mobile">
        {versions.map((x) => (
          <div className="version-card tabular-nums" key={x.id}>
            <div className="row spread">
              <Button
                aria-pressed={x.version === v.version}
                onClick={() => select(dataset, String(x.version))}
              >
                v{x.version}
              </Button>
              <small>{new Date(x.created_at).toLocaleDateString()}</small>
            </div>
            <div className="version-meta">
              <span>{x.original_filename}</span>
              <span>
                {plural(x.row_count, "row")} ·{" "}
                {plural(x.unique_series_count, "series", "series")}
              </span>
              <span>
                {x.date_min} – {x.date_max}
              </span>
            </div>
          </div>
        ))}
      </div>
      <label>
        Compare Against
        <Select
          disabled={versions.length < 2}
          value={against}
          onChange={(e) => set(e.target.value)}
        >
          <option value="">Select a version</option>
          {versions
            .filter((x) => x.version !== v.version)
            .map((x) => (
              <option key={x.id} value={x.version}>
                v{x.version}
              </option>
            ))}
        </Select>
      </label>
      {against && <Comparison version={v.version} against={Number(against)} />}
    </Card>
  );
}
function Sales({ data, filters }: { data: Eda; filters: Filters }) {
  const { dataset } = useApp();
  const [selection, set] = useState("");
  const first = data.top_series[0];
  const identity = (x: { store_id: string; item_id: string }) =>
    JSON.stringify([x.store_id, x.item_id]);
  const sku = selection ? (JSON.parse(selection) as [string, string]) : null;
  const series = useSeries(
    data.dataset_version,
    sku ? { store_id: sku[0], item_id: sku[1] } : first,
  );
  const download = useMutation({
    mutationFn: async () =>
      saveFile(
        "filtered.csv",
        await api.exportFiltered(dataset, {
          ...filters,
          version: data.dataset_version,
        }),
      ),
  });
  return (
    <div className="stack">
      <div className="row wrap">
        <Button disabled={download.isPending} onClick={() => download.mutate()}>
          Export Filtered CSV
        </Button>
        <small>
          Exports all matching rows up to 50,000 (narrow filters for larger
          datasets). Chart shows the selected SKU’s latest history.
        </small>
      </div>
      {download.error && <p role="alert">{download.error.message}</p>}
      <Load query={series}>
        {(s) => {
          const choices = new Map(
            [
              ...data.top_series,
              ...s.catalog_sample.filter(
                (x) =>
                  (!filters.stores || filters.stores === x.store_id) &&
                  (!filters.categories || filters.categories === x.category) &&
                  (!filters.q ||
                    [x.store_id, x.item_id].some((t) =>
                      t.toLowerCase().includes(filters.q!.toLowerCase()),
                    )),
              ),
              s.sku_meta,
            ].map((x) => [identity(x), x]),
          );
          return (
            <>
              <label>
                SKU · leading series and catalog sample
                <Select
                  value={identity(s.sku_meta)}
                  onChange={(e) => set(e.target.value)}
                >
                  {[...choices].map(([id, x]) => (
                    <option key={id} value={id}>
                      {x.store_id} · {x.item_id}
                    </option>
                  ))}
                </Select>
              </label>
              <ForecastComparisonChart data={s} />
            </>
          );
        }}
      </Load>
    </div>
  );
}
function Analysis({ sales = false }: { sales?: boolean }) {
  const { eda, filters } = useAnalysis();
  return (
    <div className="stack">
      <FilterBar options={eda.data?.available_filters} />
      <Load query={eda}>
        {(data) =>
          !data.row_count ? (
            <EmptyState title="No matching records" />
          ) : sales ? (
            <Sales
              key={JSON.stringify(filters)}
              data={data}
              filters={filters}
            />
          ) : (
            <Patterns data={data} />
          )
        }
      </Load>
    </div>
  );
}
export function Details({ name }: { name: string }) {
  const { dataset, version } = useApp();
  const [params, set] = useSearchParams();
  const versions = useVersions(dataset);
  const library = new URLSearchParams(params);
  library.delete("tab");
  return (
    <>
      <div className="row wrap spread">
        <Link to={"?" + library}>Back to library</Link>
        <Link to={"/?" + library}>Overview</Link>
      </div>
      <Load query={versions}>
        {(items) => {
          const v = version
            ? items.find((x) => x.version === Number(version))
            : [...items].sort((a, b) => b.version - a.version)[0];
          if (!v) return <EmptyState title="Version unavailable" />;
          const ids = ["summary", "sales", "quality", "patterns", "versions"];
          const current = params.get("tab") ?? "";
          const tabs = [
            { label: "Summary", content: <Summary v={v} /> },
            { label: "Sales Explorer", content: <Analysis sales /> },
            { label: "Data Quality", content: <Quality v={v} /> },
            { label: "Demand Patterns", content: <Analysis /> },
            { label: "Versions", content: <Versions versions={items} v={v} /> },
          ];
          return (
            <>
              <div className="row wrap">
                <h2>{name}</h2>
                <Badge>v{v.version}</Badge>
              </div>
              <Tabs
                key={v.id}
                items={tabs}
                value={tabs[ids.indexOf(current)]?.label ?? "Summary"}
                onValueChange={(value) => {
                  const next = new URLSearchParams(params);
                  next.set(
                    "tab",
                    ids[tabs.findIndex((t) => t.label === value)],
                  );
                  set(next, { replace: true });
                }}
              />
            </>
          );
        }}
      </Load>
    </>
  );
}
