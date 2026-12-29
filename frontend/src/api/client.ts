const KEY = "optidemand.apiKey",
  BASE = "optidemand.apiBase";
export const getApiBase = () => sessionStorage.getItem(BASE) || "/api/v1";
export const getApiKey = () => sessionStorage.getItem(KEY) || "";
export function setConnection(base: string, key: string) {
  const value = base.trim().replace(/\/+$/, "") || "/api/v1";
  const url = new URL(value, location.origin);
  if (
    !/^(https?:\/\/|\/(?!\/))/i.test(value) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    value.includes("\\")
  )
    throw new Error(
      "Use a root-relative path or an HTTP(S) URL without credentials, query or fragment.",
    );
  sessionStorage.setItem(BASE, value);
  if (key.trim()) sessionStorage.setItem(KEY, key.trim());
  else sessionStorage.removeItem(KEY);
}
export type ErrorDetail = { hint?: string; [field: string]: unknown };
export type ErrorEnvelope = {
  error: {
    code: string;
    message: string;
    request_id?: string;
    details?: ErrorDetail[];
  };
};
export class ApiRequestError extends Error {
  readonly name = "ApiRequestError";
  constructor(
    public status: number,
    public code: string,
    message: string,
    public request_id?: string,
    public details: ErrorDetail[] = [],
  ) {
    super(message);
  }
}
type Query = Record<string, number | string | boolean | null | undefined>;
export async function apiFetch(
  path: string,
  options: RequestInit = {},
  params?: Query,
) {
  const search = new URLSearchParams();
  for (const [k, v] of Object.entries(params ?? {}))
    if (v != null) search.set(k, String(v));
  const headers = new Headers(options.headers);
  const key = getApiKey();
  if (key) headers.set("X-API-Key", key);
  else headers.delete("X-API-Key");
  const response = await fetch(
    getApiBase() + path + (search.size ? "?" + search : ""),
    { ...options, headers, redirect: "error" },
  );
  if (!response.ok) {
    const body: Partial<ErrorEnvelope> | null = await response
      .json()
      .catch(() => null);
    const e = body?.error;
    throw new ApiRequestError(
      response.status,
      e?.code ?? "http_error",
      e?.message ?? "HTTP " + response.status + " " + response.statusText,
      e?.request_id ?? response.headers.get("x-request-id") ?? undefined,
      Array.isArray(e?.details) ? e.details : [],
    );
  }
  return response;
}
export async function request<T>(
  path: string,
  {
    query,
    signal,
    method = "GET",
    body,
  }: {
    query?: Query;
    signal?: AbortSignal;
    method?: "GET" | "POST" | "DELETE";
    body?: object;
  } = {},
): Promise<T> {
  const response = await apiFetch(
    path,
    {
      signal,
      method,
      ...(body instanceof FormData
        ? { body }
        : body
          ? {
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(body),
            }
          : {}),
    },
    query,
  );
  return response.status === 204 ? (undefined as T) : response.json();
}
export async function download(
  path: string,
  signal?: AbortSignal,
  query?: Query,
) {
  return (await apiFetch(path, { signal }, query)).blob();
}
