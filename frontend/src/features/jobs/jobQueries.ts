import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api } from "../../api/endpoints";
import { queryKeys } from "../../api/queryKeys";
import { subscribeJobEvents } from "../../api/sse";
export type Job = Awaited<ReturnType<typeof api.jobDetail>>;
export const live = ["queued", "running", "waiting_resources"];
export const statuses = [...live, "paused", "completed", "failed", "cancelled"];

export function useHistory(all = false) {
  const limit = all ? 200 : 10;
  return useQuery({
    queryKey: queryKeys.jobs({ limit }),
    queryFn: async ({ signal }) => {
      const page = await api.jobs({ limit }, signal);
      while (all && page.items.length < page.total) {
        const more = await api.jobs(
          { limit, offset: page.items.length },
          signal,
        );
        if (!more.items.length) break;
        page.items.push(...more.items);
      }
      return page;
    },
    refetchInterval: 15000,
  });
}
export function useJob(id: string) {
  return useQuery({
    queryKey: queryKeys.jobDetail(id),
    queryFn: ({ signal }) => api.jobDetail(id, signal),
    enabled: !!id,
    refetchInterval: (q) =>
      q.state.data && live.includes(q.state.data.status) ? 10000 : false,
  });
}

export function useLiveJob(id: string) {
  const client = useQueryClient();
  const [fallback, setFallback] = useState("");
  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    const signal = controller.signal;
    let timer: ReturnType<typeof setInterval> | undefined;
    const refresh = () => {
      void client.invalidateQueries({ queryKey: queryKeys.jobDetail(id) });
    };
    // Progress streams replay older events on reconnect. Refresh authoritative
    // state instead of letting replayed stages overwrite a newer job snapshot.
    void subscribeJobEvents(id, {
      signal,
      onEvent: ({ event }) => {
        if (event === "progress") refresh();
        if (event === "end") {
          void client.invalidateQueries({ queryKey: ["jobs"] });
          void client.invalidateQueries({
            queryKey: ["datasets"],
            predicate: (q) => q.queryKey[2] === "series",
          });
        }
      },
    }).then((result) => {
      if (!signal.aborted && result.polling) {
        setFallback(id);
        refresh();
        timer = setInterval(refresh, 2500);
      }
    });
    return () => {
      controller.abort();
      clearInterval(timer);
      setFallback("");
    };
  }, [id, client]);
  return fallback === id && !!id;
}
