import { useCallback, useEffect, useMemo, useRef, useState } from "react";

/**
 * Deterministic, collision-safe serializer for calculation request snapshots.
 * - Distinguishes `undefined`, `null`, `""`, `NaN`, `+Infinity`, `-Infinity`
 *   so invalid or omitted values can NEVER collide with valid values.
 * - Sorts object keys recursively; preserves meaningful array order.
 */
export function canonicalSignature(value: unknown): string {
  const encode = (v: unknown): unknown => {
    if (v === undefined) return { __od: "undefined" };
    if (v === null) return null;
    if (typeof v === "number") {
      if (Number.isNaN(v)) return { __od: "NaN" };
      if (v === Number.POSITIVE_INFINITY) return { __od: "+Infinity" };
      if (v === Number.NEGATIVE_INFINITY) return { __od: "-Infinity" };
      // Normalize -0 to 0 to keep signatures stable.
      return Object.is(v, -0) ? 0 : v;
    }
    if (Array.isArray(v)) return v.map(encode);
    if (typeof v === "object") {
      const out: Record<string, unknown> = {};
      for (const k of Object.keys(v as Record<string, unknown>).sort()) {
        out[k] = encode((v as Record<string, unknown>)[k]);
      }
      return out;
    }
    return v;
  };
  return JSON.stringify(encode(value));
}

function cloneSnapshot<T>(value: T): T {
  const clone = (v: unknown): unknown => {
    if (v === undefined || v === null || typeof v !== "object") return v;
    if (Array.isArray(v)) return v.map(clone);
    const out: Record<string, unknown> = {};
    for (const [k, val] of Object.entries(v as Record<string, unknown>)) {
      out[k] = clone(val);
    }
    return out;
  };
  return clone(value) as T;
}

/** Recursively check whether a parameter tree contains non-finite numbers (`NaN` / `±Infinity`). */
export function findNonFiniteParam(value: unknown, path = ""): string | null {
  if (typeof value === "number" && !Number.isFinite(value)) {
    return path || "parameter";
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      const found = findNonFiniteParam(value[i], `${path}[${i}]`);
      if (found) return found;
    }
    return null;
  }
  if (value && typeof value === "object") {
    for (const [k, val] of Object.entries(value as Record<string, unknown>)) {
      const found = findNonFiniteParam(val, path ? `${path}.${k}` : k);
      if (found) return found;
    }
  }
  return null;
}

export type CalculationStatus =
  | "idle"
  | "pending"
  | "pending_stale"
  | "fresh"
  | "stale"
  | "error";

export interface SnapshotState<TParams, TData> {
  data: TData;
  snapshot: TParams;
  signature: string;
  artifactKey: string;
  scopeKey: string;
  completedAt: string;
}

export function useCalculationSnapshot<TParams, TData>({
  scopeKey,
  artifactKey = "",
  currentParams,
  runFn,
}: {
  scopeKey: string;
  /** Revision key of saved models/version behind "Latest" — changes invalidate results! */
  artifactKey?: string;
  currentParams: TParams;
  runFn: (params: TParams, signal: AbortSignal) => Promise<TData>;
}) {
  const currentSig = useMemo(
    () => canonicalSignature({ scopeKey, artifactKey, params: currentParams }),
    [scopeKey, artifactKey, currentParams],
  );

  const seqRef = useRef(0);
  const mountedRef = useRef(true);
  const abortRef = useRef<AbortController | null>(null);
  const [state, setState] = useState<SnapshotState<TParams, TData> | null>(null);
  const [isPending, setIsPending] = useState(false);
  const [pendingSignature, setPendingSignature] = useState<string | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [errorSignature, setErrorSignature] = useState<string | null>(null);
  const prevScopeRef = useRef(scopeKey);

  // Immediately abort in-flight work and clear incompatible results on dataset/version change.
  useEffect(() => {
    if (prevScopeRef.current !== scopeKey) {
      prevScopeRef.current = scopeKey;
      seqRef.current += 1;
      abortRef.current?.abort();
      abortRef.current = null;
      setState(null);
      setIsPending(false);
      setPendingSignature(null);
      setError(null);
      setErrorSignature(null);
    }
  }, [scopeKey]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      seqRef.current += 1;
      abortRef.current?.abort();
    };
  }, []);

  const execute = useCallback(
    async (overrideParams?: TParams) => {
      const target = overrideParams ?? currentParams;
      const badField = findNonFiniteParam(target);
      if (badField) {
        const err = new Error(
          `Invalid non-finite numeric input for '${badField}'. Enter a valid finite number before calculating.`,
        );
        if (mountedRef.current) {
          setError(err);
          setErrorSignature(currentSig);
        }
        return undefined;
      }
      const snap = cloneSnapshot(target);
      const sig = canonicalSignature({ scopeKey, artifactKey, params: snap });
      const reqSeq = seqRef.current + 1;
      seqRef.current = reqSeq;
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      if (mountedRef.current) {
        setIsPending(true);
        setPendingSignature(sig);
        setError(null);
        setErrorSignature(null);
      }
      try {
        const data = await runFn(snap, ctrl.signal);
        if (!mountedRef.current || seqRef.current !== reqSeq || ctrl.signal.aborted) {
          return undefined;
        }
        // Only store the completed response paired with its OWN submitted snapshot.
        setState({
          data,
          snapshot: snap,
          signature: sig,
          artifactKey,
          scopeKey,
          completedAt: new Date().toISOString(),
        });
        return data;
      } catch (err) {
        if (!mountedRef.current || seqRef.current !== reqSeq || ctrl.signal.aborted) {
          return undefined;
        }
        // Never allow a failed recalculation to present an older result as fresh.
        setError(err instanceof Error ? err : new Error(String(err)));
        setErrorSignature(sig);
        return undefined;
      } finally {
        if (mountedRef.current && seqRef.current === reqSeq) {
          abortRef.current = null;
          setIsPending(false);
          setPendingSignature(null);
        }
      }
    },
    [currentParams, currentSig, scopeKey, artifactKey, runFn],
  );

  const reset = useCallback(() => {
    seqRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    if (mountedRef.current) {
      setState(null);
      setIsPending(false);
      setPendingSignature(null);
      setError(null);
      setErrorSignature(null);
    }
  }, []);

  // Even during the render frame immediately after scopeKey changes (before effect fires),
  // never expose state belonging to a previous scope!
  const scopedState = state && state.scopeKey === scopeKey ? state : null;
  const scopedError = error && errorSignature === currentSig ? error : null;

  const isStale =
    scopedState !== null &&
    (scopedState.signature !== currentSig || scopedError !== null);
  const isArtifactChanged =
    scopedState !== null && scopedState.artifactKey !== artifactKey;
  const isPendingForDifferentInputs =
    isPending && pendingSignature !== null && pendingSignature !== currentSig;

  const status: CalculationStatus = isPending
    ? isPendingForDifferentInputs
      ? "pending_stale"
      : "pending"
    : error !== null && errorSignature === currentSig
      ? "error"
      : scopedState === null
        ? "idle"
        : isStale
          ? "stale"
          : "fresh";

  return {
    result: scopedState,
    data: scopedState?.data,
    snapshot: scopedState?.snapshot,
    status,
    isStale,
    isArtifactChanged,
    isPending,
    isPendingForDifferentInputs,
    error: scopedError,
    execute,
    reset,
    currentSig,
  };
}
