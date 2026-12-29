import { useState } from "react";
import { ArrowLeft, ArrowRight, Columns3, Download } from "lucide-react";
import * as Popover from "@radix-ui/react-popover";
import {
  flexRender,
  getCoreRowModel,
  getFilteredRowModel,
  getPaginationRowModel,
  getSortedRowModel,
  useReactTable,
  type ColumnDef,
  type Column,
  type TableState,
} from "@tanstack/react-table";
import { useMedia } from "../../hooks/useMedia";
import type { Density } from "../../app/AppContext";
import { Button, Input, Select, EmptyState } from "../ui";
import { csv, saveFile } from "../../lib/csv";
import { plural } from "../../lib/format";
type View = Pick<
  TableState,
  "columnOrder" | "columnVisibility" | "columnSizing" | "sorting"
> & { density: Density };
type Preset = { name: string; view: View };
type Props<T> = {
  id: string;
  columns: ColumnDef<T>[];
  data: T[];
  onRowClick?: (item: T) => void;
  density?: Density;
  pageSize?: number;
  exportDisabled?: boolean;
  exportDisabledReason?: string;
};
function title<T>(c: Column<T>) {
  return typeof c.columnDef.header === "string" ? c.columnDef.header : c.id;
}
function presets(key: string): Preset[] {
  try {
    const items = JSON.parse(localStorage.getItem(key) ?? "[]");
    return Array.isArray(items)
      ? items.filter((x) => x?.name && x.view?.columnOrder)
      : [];
  } catch {
    return [];
  }
}
export function DataTable<T>({
  id,
  columns,
  data,
  onRowClick,
  density,
  pageSize = 10,
  exportDisabled = false,
  exportDisabledReason,
}: Props<T>) {
  const key = "optidemand.views." + id;
  const [views, setViews] = useState(() => presets(key));
  const [name, setName] = useState("");
  const [search, setSearch] = useState("");
  const [localDensity, setLocalDensity] = useState<Density>();
  const current =
    localDensity ??
    density ??
    (document.documentElement.dataset.density === "compact"
      ? "compact"
      : "comfortable");
  const cards = useMedia("(max-width: 639px)");
  const table = useReactTable<T>({
    data,
    columns,
    state: { globalFilter: search },
    onGlobalFilterChange: setSearch,
    globalFilterFn: "includesString",
    getColumnCanGlobalFilter: (c) => !!c.accessorFn,
    columnResizeMode: "onChange",
    initialState: { pagination: { pageIndex: 0, pageSize } },
    getCoreRowModel: getCoreRowModel(),
    getFilteredRowModel: getFilteredRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getPaginationRowModel: getPaginationRowModel(),
  });
  const all = table.getAllLeafColumns(),
    visible = table.getVisibleLeafColumns(),
    rows = table.getRowModel().rows;
  const state = table.getState();
  function move(index: number, step: number) {
    const ids = all.map((c) => c.id);
    const [removed] = ids.splice(index, 1);
    ids.splice(index + step, 0, removed);
    table.setColumnOrder(ids);
  }
  function save() {
    const { columnOrder, columnVisibility, columnSizing, sorting } = state;
    const updated = [
      ...views.filter((v) => v.name !== name.trim()),
      {
        name: name.trim(),
        view: {
          columnOrder,
          columnVisibility,
          columnSizing,
          sorting,
          density: current,
        },
      },
    ];
    localStorage.setItem(key, JSON.stringify(updated));
    setViews(updated);
    setName("");
  }
  function apply(view?: View) {
    table.reset();
    setSearch("");
    setLocalDensity(view?.density);
    if (view) {
      table.setColumnOrder(view.columnOrder);
      table.setColumnVisibility(
        all.every((c) => view.columnVisibility[c.id] === false)
          ? {}
          : view.columnVisibility,
      );
      table.setColumnSizing(view.columnSizing);
      table.setSorting(view.sorting);
    }
  }
  function exportCSV() {
    const fields = visible.filter((c) => c.accessorFn);
    const values = table
      .getSortedRowModel()
      .rows.map((row) => fields.map((c) => row.getValue(c.id)));
    saveFile(
      id + ".csv",
      new Blob([csv([fields.map(title), ...values])], {
        type: "text/csv;charset=utf-8",
      }),
    );
  }
  function sort(c: Column<T>) {
    const order = c.getIsSorted();
    return (
      <button
        type="button"
        disabled={!c.getCanSort()}
        onClick={c.getToggleSortingHandler()}
      >
        {title(c)}{" "}
        {order ? (order === "asc" ? "↑" : "↓") + (c.getSortIndex() + 1) : ""}
      </button>
    );
  }
  return (
    <div className="stack datatable" data-density={current}>
      <div className="row wrap">
        <Input
          aria-label="Search table"
          type="search"
          placeholder="Search records"
          value={search}
          onChange={(e) => table.setGlobalFilter(e.target.value)}
        />
        <Popover.Root>
          <Popover.Trigger asChild>
            <Button>
              <Columns3 />
              Columns
            </Button>
          </Popover.Trigger>
          <Popover.Portal>
            <Popover.Content
              className="popover"
              sideOffset={6}
              aria-label="Columns"
            >
              {all.map((c, i) => (
                <div className="row" key={c.id}>
                  <label className="grow">
                    <input
                      type="checkbox"
                      checked={c.getIsVisible()}
                      disabled={
                        !c.getCanHide() ||
                        (visible.length === 1 && c.getIsVisible())
                      }
                      onChange={c.getToggleVisibilityHandler()}
                    />
                    {title(c)}
                  </label>
                  <Button
                    aria-label={"Move " + title(c) + " left"}
                    disabled={!i}
                    onClick={() => move(i, -1)}
                  >
                    <ArrowLeft />
                  </Button>
                  <Button
                    aria-label={"Move " + title(c) + " right"}
                    disabled={i === all.length - 1}
                    onClick={() => move(i, 1)}
                  >
                    <ArrowRight />
                  </Button>
                </div>
              ))}
            </Popover.Content>
          </Popover.Portal>
        </Popover.Root>
        <Select
          aria-label="Density"
          value={current}
          onChange={(e) => setLocalDensity(e.target.value as Density)}
        >
          <option value="comfortable">Comfortable</option>
          <option value="compact">Compact</option>
        </Select>
        <Popover.Root>
          <Popover.Trigger asChild>
            <Button>Views</Button>
          </Popover.Trigger>
          <Popover.Portal>
            <Popover.Content
              className="popover stack"
              aria-label="Views"
              sideOffset={6}
            >
              <Input
                placeholder="View name"
                aria-label="View name"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
              <Button disabled={!name.trim()} onClick={save}>
                Save view
              </Button>
              {views.map((v) => (
                <Button key={v.name} onClick={() => apply(v.view)}>
                  {v.name}
                </Button>
              ))}
            </Popover.Content>
          </Popover.Portal>
        </Popover.Root>
        <Button variant="ghost" onClick={() => apply()}>
          Reset to default
        </Button>
        <Button
          onClick={exportCSV}
          title={exportDisabled ? exportDisabledReason : undefined}
          disabled={
            exportDisabled || !table.getFilteredRowModel().rows.length
          }
        >
          <Download />
          Export CSV
        </Button>
      </div>
      {cards ? (
        <>
          <div className="row wrap">
            Sort by{" "}
            {visible
              .filter((c) => c.getCanSort())
              .map((c) => (
                <span key={c.id}>{sort(c)}</span>
              ))}
          </div>
          {rows.map((row) => (
            <article className="record" key={row.id}>
              {row.getVisibleCells().map((cell) => (
                <div className="row spread record-row" key={cell.id}>
                  <strong className="record-label">{title(cell.column)}</strong>
                  <div className="record-value">
                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                  </div>
                </div>
              ))}
              {onRowClick && (
                <Button onClick={() => onRowClick(row.original)}>
                  View details
                </Button>
              )}
            </article>
          ))}
        </>
      ) : (
        <div className="table-scroll">
          <table aria-label={id} style={{ width: table.getTotalSize() }}>
            <thead>
              {table.getHeaderGroups().map((group) => (
                <tr key={group.id}>
                  {group.headers.map((h) => (
                    <th
                      key={h.id}
                      className="z-20"
                      style={{ width: h.getSize() }}
                      colSpan={h.colSpan}
                      aria-sort={
                        h.column.getIsSorted() === "asc"
                          ? "ascending"
                          : h.column.getIsSorted() === "desc"
                            ? "descending"
                            : undefined
                      }
                    >
                      {h.isPlaceholder
                        ? null
                        : typeof h.column.columnDef.header === "function"
                          ? flexRender(
                              h.column.columnDef.header,
                              h.getContext(),
                            )
                          : sort(h.column)}
                      {h.column.getCanResize() && (
                        <span
                          className="resizer"
                          role="separator"
                          aria-orientation="vertical"
                          aria-label={"Resize " + title(h.column)}
                          tabIndex={0}
                          onMouseDown={h.getResizeHandler()}
                          onTouchStart={h.getResizeHandler()}
                          onDoubleClick={() => h.column.resetSize()}
                          onKeyDown={(e) => {
                            if (
                              e.key === "ArrowLeft" ||
                              e.key === "ArrowRight"
                            ) {
                              e.preventDefault();
                              table.setColumnSizing((old) => ({
                                ...old,
                                [h.column.id]: Math.max(
                                  40,
                                  h.getSize() +
                                    (e.key === "ArrowLeft" ? -10 : 10),
                                ),
                              }));
                            }
                          }}
                        />
                      )}
                    </th>
                  ))}
                </tr>
              ))}
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr
                  key={row.id}
                  tabIndex={onRowClick ? 0 : undefined}
                  onClick={(e) => {
                    if (!(e.target as Element).closest("button,a,input,select"))
                      onRowClick?.(row.original);
                  }}
                  onKeyDown={(e) => {
                    if (e.target === e.currentTarget && e.key === "Enter")
                      onRowClick?.(row.original);
                  }}
                >
                  {row.getVisibleCells().map((cell) => (
                    <td key={cell.id}>
                      {flexRender(
                        cell.column.columnDef.cell,
                        cell.getContext(),
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {!rows.length && <EmptyState title="No matching records" />}
      <div className="row wrap spread">
        <small>{plural(table.getFilteredRowModel().rows.length, "record")}</small>
        <div className="row">
          <Button
            disabled={!table.getCanPreviousPage()}
            onClick={() => table.previousPage()}
          >
            Previous
          </Button>
          <span>
            {state.pagination.pageIndex + 1} /{" "}
            {Math.max(1, table.getPageCount())}
          </span>
          <Button
            disabled={!table.getCanNextPage()}
            onClick={() => table.nextPage()}
          >
            Next
          </Button>
        </div>
      </div>
    </div>
  );
}
