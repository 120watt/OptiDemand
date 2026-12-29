import type { ReactNode } from "react";
import type { UseQueryResult } from "@tanstack/react-query";
import { ErrorState, Skeleton } from "../ui";

export function Load<T>({
  query,
  children,
}: {
  query: UseQueryResult<T>;
  children: (value: T) => ReactNode;
}) {
  if (query.error)
    return (
      <ErrorState error={query.error} retry={() => void query.refetch()} />
    );
  if (!query.isSuccess) return <Skeleton />;
  return <>{children(query.data)}</>;
}

const FRIENDLY: Record<string, string> = {
  invalid_or_null_date: "Invalid or missing date",
  negative_quantity: "Negative quantity",
  invalid_or_null_quantity: "Invalid or missing quantity",
  nonfinite_quantity: "Non-finite quantity",
  blank_store_or_item: "Missing store or item ID",
  default_auto_detect: "Auto-detected canonical columns",
  explicit_user_mapping: "Explicit user mapping",
  waiting_resources: "Waiting for resources",
  feature_build: "Feature Build",
};
export function humanizeCode(raw: string): string {
  return Object.hasOwn(FRIENDLY, raw) ? FRIENDLY[raw] : raw;
}
export function display(value: unknown): string {
  if (value == null || value === "") return "Not reported";
  if (Array.isArray(value)) return value.map(display).join(", ") || "None";
  if (typeof value === "object")
    return (
      Object.entries(value)
        .map(([k, v]) => k.replaceAll("_", " ") + " → " + display(v))
        .join(" · ") || "None"
    );
  if (typeof value === "boolean") return value ? "Yes" : "No";
  return String(value);
}
export function Facts({ data }: { data: Record<string, unknown> }) {
  return (
    <dl className="facts tabular-nums">
      {Object.entries(data).map(([k, v]) => (
        <div key={k}>
          <dt>{k.replaceAll("_", " ")}</dt>
          <dd>{display(v)}</dd>
        </div>
      ))}
    </dl>
  );
}
export function Records({
  rows,
  columns,
}: {
  rows: Record<string, unknown>[];
  columns?: string[];
}) {
  if (!rows.length) return <small>No examples returned</small>;
  const fields = columns ?? Object.keys(rows[0]);
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {fields.map((k) => (
              <th key={k}>{k.replaceAll("_", " ")}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {fields.map((k) => (
                <td key={k}>{display(r[k])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
