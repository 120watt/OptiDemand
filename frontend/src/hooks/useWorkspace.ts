import { useQueries, useQuery } from "@tanstack/react-query";
import { api } from "../api/endpoints";
import { queryKeys as keys } from "../api/queryKeys";
export function useDiagnostics() {
  const health = useQuery({
    queryKey: keys.health(),
    queryFn: ({ signal }) => api.health(signal),
    refetchInterval: 15000,
  });
  const ready = useQuery({
    queryKey: keys.ready(),
    queryFn: ({ signal }) => api.ready(signal),
    refetchInterval: 15000,
  });
  const capabilities = useQuery({
    queryKey: keys.capabilities(),
    queryFn: ({ signal }) => api.capabilities(signal),
    refetchInterval: 60000,
  });
  return { health, ready, capabilities };
}
export function useDatasets() {
  return useQuery({
    queryKey: keys.datasets({ limit: 200 }),
    queryFn: async ({ signal }) => {
      const list = await api.datasets({ limit: 200 }, signal);
      while (list.items.length < list.total) {
        const next = await api.datasets(
          { limit: 200, offset: list.items.length },
          signal,
        );
        if (!next.items.length) break;
        list.items.push(...next.items);
      }
      return list;
    },
  });
}
export function useVersions(id: string) {
  return useQuery({
    queryKey: keys.versions(id),
    enabled: !!id,
    queryFn: ({ signal }) => api.versions(id, signal),
  });
}
export function useLocalDatasets() {
  return useQuery({
    queryKey: keys.localDatasets(),
    queryFn: ({ signal }) => api.localDatasets(signal),
    refetchOnWindowFocus: true,
    staleTime: 10000,
  });
}
export function useActiveJobs() {
  const statuses = ["running", "queued", "waiting_resources", "paused"];
  const queries = useQueries({
    queries: statuses.map((status) => {
      const params = { status, limit: 10 };
      return {
        queryKey: keys.jobs(params),
        queryFn: ({ signal }: { signal: AbortSignal }) =>
          api.jobs(params, signal),
        refetchInterval: 10000,
      };
    }),
  });
  const error = queries.find((q) => q.error)?.error;
  const count = queries.every((q) => q.data && !q.error)
    ? queries.reduce((sum, q) => sum + (q.data?.total ?? 0), 0)
    : null;
  return {
    error,
    count,
    items: queries.flatMap((q) => q.data?.items ?? []),
    retry: () => queries.forEach((q) => void q.refetch()),
  };
}
