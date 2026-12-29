import { useSyncExternalStore } from "react";
export function useMedia(query: string) {
  const list = window.matchMedia?.(query);
  return useSyncExternalStore(
    (update) => {
      list?.addEventListener("change", update);
      return () => list?.removeEventListener("change", update);
    },
    () => list?.matches ?? false,
  );
}
