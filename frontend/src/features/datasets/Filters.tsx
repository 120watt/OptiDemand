import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api, type Filters } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { useApp } from "../../app/AppContext";
import { Button, Input, Select } from "../../components/ui";
import type { Eda } from "../../types/responses";

const fields = ["start_date", "end_date", "stores", "categories", "q"] as const;
const presetKey = "optidemand.filters";
function read(params: URLSearchParams) {
  return Object.fromEntries(
    fields.filter((k) => params.get(k)).map((k) => [k, params.get(k)!]),
  );
}
export function useAnalysis() {
  const { dataset, version } = useApp();
  const [params] = useSearchParams();
  const filters: Filters = {
    ...read(params),
    version: version ? Number(version) : undefined,
  };
  const eda = useQuery({
    queryKey: queryKeys.eda(dataset, filters),
    queryFn: ({ signal }) => api.eda(dataset, filters, signal),
    enabled: !!dataset,
  });
  return { filters, eda };
}
export function useSeries(
  version?: number,
  sku?: { store_id: string; item_id: string },
  horizonDays = 14,
) {
  const { dataset } = useApp();
  const query = {
    version,
    store_id: sku?.store_id,
    item_id: sku?.item_id,
    history_days: 90,
    horizon_days: horizonDays,
    include_val_pred: true,
  };
  return useQuery({
    queryKey: queryKeys.series(dataset, query),
    queryFn: ({ signal }) => api.series(dataset, query, signal),
    enabled: !!dataset && !!version,
  });
}
export function FilterBar({ options }: { options?: Eda["available_filters"] }) {
  const [params, set] = useSearchParams();
  const [preset, save] = useState(() => localStorage.getItem(presetKey));
  const [notice, setNotice] = useState("");
  function change(values: Record<string, string>, reset = false) {
    const next = new URLSearchParams(params);
    if (reset) fields.forEach((k) => next.delete(k));
    for (const [k, v] of Object.entries(values))
      if (v) next.set(k, v);
      else next.delete(k);
    setNotice("");
    set(next, { replace: true });
  }
  return (
    <div className="row wrap filters">
      {(["start_date", "end_date"] as const).map((k) => (
        <label key={k}>
          {k === "start_date" ? "Start date" : "End date"}
          <Input
            type="date"
            value={params.get(k) ?? ""}
            onChange={(e) => change({ [k]: e.target.value })}
          />
        </label>
      ))}
      {(["stores", "categories"] as const).map((k) => {
        const value = params.get(k) ?? "";
        return (
          <label key={k}>
            {k === "stores" ? "Store" : "Category"}
            <Select
              value={value}
              onChange={(e) => change({ [k]: e.target.value })}
            >
              <option value="">All {k}</option>
              {[...new Set([...(options?.[k] ?? []), value])]
                .filter(Boolean)
                .map((v) => (
                  <option key={v}>{v}</option>
                ))}
            </Select>
          </label>
        );
      })}
      <label>
        SKU search
        <Input
          type="search"
          placeholder="Item or store ID"
          value={params.get("q") ?? ""}
          onChange={(e) => change({ q: e.target.value })}
        />
      </label>
      <Button variant="ghost" onClick={() => change({}, true)}>
        Clear filters
      </Button>
      <Button
        onClick={() => {
          const value = new URLSearchParams(read(params)).toString();
          localStorage.setItem(presetKey, value);
          save(value);
          setNotice("View saved");
        }}
      >
        Save View
      </Button>
      {preset !== null && (
        <Button onClick={() => change(read(new URLSearchParams(preset)), true)}>
          Apply saved view
        </Button>
      )}
      <small role="status">{notice}</small>
    </div>
  );
}
