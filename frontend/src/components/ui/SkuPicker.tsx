import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Search, X } from "lucide-react";
import { api } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { Button, Input, Select } from "./index";

export interface SkuChoice {
  store_id: string;
  item_id: string;
  category?: string;
}

/**
 * Scalable server-side Store–SKU search/filter/pagination picker.
 * Never truncates large uploaded datasets to the first 100/200 products.
 */
export function SkuPicker({
  datasetId,
  version,
  value,
  onChange,
  label = "Store–SKU series",
  allowDefaultLeading = true,
  idPrefix = "sku-picker",
}: {
  datasetId: string;
  version?: number;
  value: SkuChoice | null;
  onChange: (choice: SkuChoice | null) => void;
  label?: string;
  allowDefaultLeading?: boolean;
  idPrefix?: string;
}) {
  const [open, setOpen] = useState(false);
  const [rawQ, setRawQ] = useState("");
  const [debouncedQ, setDebouncedQ] = useState("");
  const [storeFilter, setStoreFilter] = useState("");
  const [catFilter, setCatFilter] = useState("");
  const [offset, setOffset] = useState(0);
  const limit = 25;

  useEffect(() => {
    const t = window.setTimeout(() => {
      setDebouncedQ(rawQ.trim());
      setOffset(0);
    }, 200);
    return () => window.clearTimeout(t);
  }, [rawQ]);

  useEffect(() => {
    setOffset(0);
  }, [datasetId, version, storeFilter, catFilter]);

  const query = useQuery({
    queryKey: queryKeys.skus(datasetId, {
      version,
      q: debouncedQ || undefined,
      store: storeFilter || undefined,
      category: catFilter || undefined,
      limit,
      offset,
    }),
    queryFn: ({ signal }) =>
      api.skus(
        datasetId,
        {
          version,
          q: debouncedQ || undefined,
          store: storeFilter || undefined,
          category: catFilter || undefined,
          limit,
          offset,
        },
        signal,
      ),
    enabled: !!datasetId && open,
  });

  const displayText = value
    ? `${value.store_id} · ${value.item_id}${value.category ? ` (${value.category})` : ""}`
    : allowDefaultLeading
      ? "Leading SKU by observed volume (auto)"
      : "Select a Store–SKU";

  return (
    <div className="sku-picker-wrap">
      <div className="sku-picker-label">{label}</div>
      <div className="row" style={{ gap: 6 }}>
        <Button
          id={`${idPrefix}-trigger`}
          aria-expanded={open}
          aria-label={`${label}: ${displayText}`}
          onClick={() => setOpen((o) => !o)}
          className="sku-picker-trigger"
        >
          <Search size={14} />
          <span className="truncate">{displayText}</span>
        </Button>
        {allowDefaultLeading && value && (
          <Button
            variant="ghost"
            aria-label="Reset to leading SKU by volume"
            title="Reset to leading SKU by observed volume"
            onClick={() => {
              onChange(null);
              setOpen(false);
            }}
          >
            <X size={14} />
          </Button>
        )}
      </div>

      {open && (
        <div
          role="region"
          aria-label="Search Store–SKU catalog"
          className="sku-picker-panel stack"
        >
          <div className="row wrap" style={{ gap: 6 }}>
            <Input
              id={`${idPrefix}-search`}
              type="search"
              placeholder="Search store or SKU ID…"
              aria-label="Search store or SKU ID"
              value={rawQ}
              onChange={(e) => setRawQ(e.target.value)}
            />
            <Select
              aria-label="Filter by store"
              value={storeFilter}
              onChange={(e) => setStoreFilter(e.target.value)}
            >
              <option value="">All stores</option>
              {(query.data?.available_stores ?? []).map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </Select>
            <Select
              aria-label="Filter by category"
              value={catFilter}
              onChange={(e) => setCatFilter(e.target.value)}
            >
              <option value="">All categories</option>
              {(query.data?.available_categories ?? []).map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </Select>
            <Button variant="ghost" onClick={() => setOpen(false)}>
              Close
            </Button>
          </div>

          {query.isLoading && <small>Searching SKUs…</small>}
          {query.error && (
            <small className="negative">{(query.error as Error).message}</small>
          )}
          {!query.isLoading && query.data && (
            <>
              {allowDefaultLeading && (
                <Button
                  variant="ghost"
                  className="sku-picker-row"
                  onClick={() => {
                    onChange(null);
                    setOpen(false);
                  }}
                >
                  <strong>Leading SKU by observed volume (default)</strong>
                </Button>
              )}
              {query.data.items.length === 0 ? (
                <small>No matching Store–SKUs found for current filters.</small>
              ) : (
                <div className="sku-picker-list">
                  {query.data.items.map((item) => {
                    const selected =
                      value?.store_id === item.store_id &&
                      value?.item_id === item.item_id;
                    return (
                      <button
                        type="button"
                        key={`${item.store_id}|${item.item_id}`}
                        className={`sku-picker-row${selected ? " sku-picker-selected" : ""}`}
                        onClick={() => {
                          onChange({
                            store_id: item.store_id,
                            item_id: item.item_id,
                            category: item.category,
                          });
                          setOpen(false);
                        }}
                      >
                        <span>
                          <strong>{item.store_id}</strong> · {item.item_id}{" "}
                          <small>({item.category})</small>
                        </span>
                        <small className="tabular-nums">
                          {item.total_quantity.toLocaleString("en-US")} units ·{" "}
                          {item.zero_pct.toFixed(0)}% zeros
                        </small>
                      </button>
                    );
                  })}
                </div>
              )}
              <div className="row spread wrap">
                <small className="tabular-nums">
                  {query.data.total === 0
                    ? "0 series"
                    : `${offset + 1}–${Math.min(offset + query.data.items.length, query.data.total)} of ${query.data.total.toLocaleString("en-US")} series`}
                </small>
                <div className="row" style={{ gap: 6 }}>
                  <Button
                    disabled={offset === 0}
                    onClick={() => setOffset((o) => Math.max(0, o - limit))}
                  >
                    Previous
                  </Button>
                  <Button
                    disabled={offset + limit >= query.data.total}
                    onClick={() => setOffset((o) => o + limit)}
                  >
                    Next
                  </Button>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
