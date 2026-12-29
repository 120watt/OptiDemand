import { lazy, Suspense, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Download, Plus } from "lucide-react";
import { api } from "../../api/endpoints";
import { useApp } from "../../app/AppContext";
import { useDatasets } from "../../hooks/useWorkspace";
import { DataTable } from "../../components/tables/DataTable";
import {
  Badge,
  Button,
  Card,
  Dialog,
  EmptyState,
  Skeleton,
} from "../../components/ui";
import { Load } from "../../components/feedback/Records";
import { saveFile } from "../../lib/csv";
import { Details } from "./Details";
import { LocalSourcesCard } from "./LocalSourcesCard";

const ImportWizard = lazy(() =>
  import("./ImportWizard").then((m) => ({ default: m.ImportWizard })),
);
type Dataset = Awaited<ReturnType<typeof api.dataset>>;
export function Datasets() {
  const list = useDatasets();
  const [params] = useSearchParams();
  const { dataset } = useApp();
  return (
    <Load query={list}>
      {({ items }) =>
        params.get("import") === "1" ? (
          <Suspense fallback={<Skeleton />}>
            <ImportWizard datasets={items} />
          </Suspense>
        ) : dataset && params.has("tab") ? (
          <Details
            key={dataset}
            name={items.find((d) => d.id === dataset)?.name ?? dataset}
          />
        ) : (
          <div className="stack">
            {params.get("local") ? (
              <>
                <LocalSourcesCard />
                <Library items={items} />
              </>
            ) : (
              <>
                <Library items={items} />
                <LocalSourcesCard />
              </>
            )}
          </div>
        )
      }
    </Load>
  );
}
function Library({ items }: { items: Dataset[] }) {
  const { density, dataset, select } = useApp();
  const [params, set] = useSearchParams();
  const [target, ask] = useState<Dataset>();
  const client = useQueryClient();
  const sample = useMutation({
    mutationFn: async () => saveFile("sample.csv", await api.sample()),
  });
  const remove = useMutation({
    mutationFn: (id: string) => api.deleteDataset(id),
    onSuccess: async (_, id) => {
      if (dataset === id) select("");
      ask(undefined);
      await client.invalidateQueries({ queryKey: ["datasets"] });
    },
  });
  function open(d: Dataset) {
    const next =
      d.id === dataset ? new URLSearchParams(params) : new URLSearchParams();
    next.set("dataset", d.id);
    next.set("version", String(d.current_version));
    next.set("tab", "summary");
    set(next);
  }
  return (
    <Card className="stack">
      <div className="row spread wrap">
        <h2>Dataset library</h2>
        <div className="row wrap">
          <Button disabled={sample.isPending} onClick={() => sample.mutate()}>
            <Download />
            Download Sample CSV
          </Button>
          <Link className="btn primary" to="?import=1">
            <Plus />
            Import Dataset
          </Link>
        </div>
      </div>
      {sample.error && <p role="alert">{sample.error.message}</p>}
      {items.length ? (
        <DataTable
          id="datasets"
          density={density}
          data={items}
          onRowClick={open}
          columns={[
            {
              accessorKey: "name",
              header: "Name",
              size: 205,
              cell: ({ row }) => (
                <button
                  className="link"
                  title={row.original.name}
                  onClick={() => open(row.original)}
                >
                  {row.original.name}
                </button>
              ),
            },
            {
              accessorKey: "current_version",
              header: "Ver.",
              size: 56,
              cell: ({ row }) => (
                <Badge tone="info">v{row.original.current_version}</Badge>
              ),
            },
            {
              accessorKey: "latest_version.original_filename",
              header: "Source File",
              size: 112,
              cell: ({ row }) => {
                const file = row.original.latest_version?.original_filename ?? "—";
                return (
                  <span className="truncate" title={file}>
                    {file}
                  </span>
                );
              },
            },
            {
              accessorKey: "latest_version.row_count",
              header: "Rows",
              size: 76,
            },
            {
              accessorKey: "latest_version.unique_series_count",
              header: "Series",
              size: 64,
            },
            {
              id: "range",
              accessorFn: (d) =>
                d.latest_version
                  ? [d.latest_version.date_min, d.latest_version.date_max].join(
                      " – ",
                    )
                  : "—",
              header: "Date Range",
              size: 176,
              cell: ({ getValue }) => {
                const range = String(getValue() ?? "—");
                return (
                  <span className="truncate" title={range}>
                    {range}
                  </span>
                );
              },
            },
            {
              accessorKey: "updated_at",
              header: "Updated",
              size: 92,
              cell: ({ row }) =>
                new Date(row.original.updated_at).toLocaleDateString(undefined, {
                  year: "2-digit",
                  month: "short",
                  day: "numeric",
                }),
            },
            {
              id: "actions",
              header: "Actions",
              size: 205,
              cell: ({ row: { original: d } }) => (
                <div className="row table-actions">
                  <Button onClick={() => open(d)}>Open</Button>
                  <Link
                    className="btn"
                    to={"?import=1&target=" + encodeURIComponent(d.id)}
                  >
                    New Ver.
                  </Link>
                  <Button
                    variant="ghost"
                    onClick={() => {
                      remove.reset();
                      ask(d);
                    }}
                  >
                    Delete
                  </Button>
                </div>
              ),
            },
          ]}
        />
      ) : (
        <EmptyState title="No datasets yet">
          <p>Import your first CSV or Parquet file.</p>
        </EmptyState>
      )}
      <Dialog
        title="Delete dataset?"
        open={!!target}
        onClose={() => {
          if (!remove.isPending) ask(undefined);
        }}
      >
        <p>Delete {target?.name} and all its versions from the library?</p>
        {remove.error && <p role="alert">{remove.error.message}</p>}
        <div className="row">
          <Button disabled={remove.isPending} onClick={() => ask(undefined)}>
            Cancel
          </Button>
          <Button
            disabled={remove.isPending}
            onClick={() => target && remove.mutate(target.id)}
          >
            Confirm delete
          </Button>
        </div>
      </Dialog>
    </Card>
  );
}
