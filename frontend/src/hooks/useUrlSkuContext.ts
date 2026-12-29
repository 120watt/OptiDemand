import { useEffect, useRef } from "react";
import { useSearchParams } from "react-router-dom";
import type { SkuChoice } from "../components/ui/SkuPicker";

/**
 * URL-backed Store–SKU & Model context that distinguishes:
 * - Initial mount / deep-link / refresh / browser Back-Forward (preserves `?store=&item=&model=`)
 * - Asynchronous dataset/version hydration (`"" -> "ds_..."` does NOT wipe deep-link)
 * - Genuine dataset switch (`"ds_A" -> "ds_B"` clears incompatible SKU & model params)
 * - Genuine version switch (`"v1" -> "v2"` keeps explicit SKU so destination can validate honestly)
 */
export function useUrlSkuContext(dataset: string, version: string) {
  const [searchParams, setSearchParams] = useSearchParams();
  const prevDatasetRef = useRef<string>(dataset);

  const urlStore = searchParams.get("store");
  const urlItem = searchParams.get("item");
  const urlModel = searchParams.get("model");

  const skuChoice: SkuChoice | null =
    urlStore && urlItem ? { store_id: urlStore, item_id: urlItem } : null;

  useEffect(() => {
    const prev = prevDatasetRef.current;
    prevDatasetRef.current = dataset;
    // Ignore initial hydration from empty string -> loaded dataset.
    if (!prev || prev === dataset) return;
    if (
      searchParams.has("store") ||
      searchParams.has("item") ||
      searchParams.has("model")
    ) {
      const next = new URLSearchParams(searchParams);
      next.delete("store");
      next.delete("item");
      next.delete("model");
      setSearchParams(next, { replace: true });
    }
  }, [dataset, version, searchParams, setSearchParams]);

  const setSkuInUrl = (choice: SkuChoice | null) => {
    const next = new URLSearchParams(searchParams);
    if (choice) {
      next.set("store", choice.store_id);
      next.set("item", choice.item_id);
    } else {
      next.delete("store");
      next.delete("item");
    }
    setSearchParams(next, { replace: true });
  };

  const setModelInUrl = (model: string) => {
    const next = new URLSearchParams(searchParams);
    if (model) next.set("model", model);
    else next.delete("model");
    setSearchParams(next, { replace: true });
  };

  const buildWorkspaceHref = (
    targetPath: string,
    opts?: {
      store_id?: string | null;
      item_id?: string | null;
      model?: string | null;
    },
  ) => {
    const next = new URLSearchParams();
    if (dataset) next.set("dataset", dataset);
    if (version) next.set("version", version);
    const s = opts?.store_id !== undefined ? opts.store_id : urlStore;
    const i = opts?.item_id !== undefined ? opts.item_id : urlItem;
    const m = opts?.model !== undefined ? opts.model : urlModel;
    if (s && i) {
      next.set("store", s);
      next.set("item", i);
    }
    if (m) next.set("model", m);
    const qs = next.toString();
    return qs ? `${targetPath}?${qs}` : targetPath;
  };

  return {
    skuChoice,
    urlModel: urlModel ?? "",
    partialUrlSku: Boolean((urlStore && !urlItem) || (!urlStore && urlItem)),
    setSkuInUrl,
    setModelInUrl,
    buildWorkspaceHref,
  };
}
