import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export function canonicalSignature(value: unknown): string {
  const sort = (v: unknown): unknown => {
    if (Array.isArray(v)) return v.map(sort);
    if (v && typeof v === "object") {
      const out: Record<string, unknown> = {};
      for (const k of Object.keys(v as Record<string, unknown>).sort()) {
        out[k] = sort((v as Record<string, unknown>)[k]);
      }
      return out;
    }
    return v;
  };
  return JSON.stringify(sort(value));
}

function cloneSnapshot<T>(value: T): T {
  return JSON.parse(canonicalSignature(value)) as T;
}

export interface SnapshotState<TParams, TData> {
  data: TData;
  snapshot: TParams;
  signature: string;
  completedAt: string;
}

export function useCalculationSnapshot<TParams, TData>({
  scopeKey,
  currentParams,
  runFn,
}: {
  scopeKey: string;
  currentParams: TParams;
  runFn: (params: TParams, signal: AbortSignal) => Promise<TData>;
}) {
  const currentSig = useMemo(
    () => canonicalSignature(currentParams),
    [currentParams],
  );
  const currentSigRef = useRef(currentSig);
  currentSigRef.current = currentSig;

  const seqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const [state, setState] = useState<SnapshotState<TParams, TData> | null>(null);
  const [isPending, setIsPending] = useState(false);
  const [pendingSignature, setPendingSignature] = useState<string | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const prevScopeRef = useRef(scopeKey);

  // Immediately abort in-flight work and clear incompatible results on dataset/version change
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
    }
  }, [scopeKey]);

  useEffect(() => {
    return () => {
      seqRef.current += 1;
      abortRef.current?.abort();
    };
  }, []);

  const execute = useCallback(
    async (overrideParams?: TParams) => {
      const target = overrideParams ?? currentParams;
      const snap = cloneSnapshot(target);
      const sig = canonicalSignature(snap);
      const reqSeq = seqRef.current + 1;
      seqRef.current = reqSeq;
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setIsPending(true);
      setPendingSignature(sig);
      setError(null);
      try {
        const data = await runFn(snap, ctrl.signal);
        if (seqRef.current !== reqSeq || ctrl.signal.aborted) {
          return undefined;
        }
        // Only store the completed response paired with its OWN submitted snapshot.
        setState({
          data,
          snapshot: snap,
          signature: sig,
          completedAt: new Date().toISOString(),
        });
        return data;
      } catch (err) {
        if (seqRef.current !== reqSeq || ctrl.signal.aborted) {
          return undefined;
        }
        setError(err instanceof Error ? err : new Error(String(err)));
        return undefined;
      } finally {
        if (seqRef.current === reqSeq) {
          abortRef.current = null;
          setIsPending(false);
          setPendingSignature(null);
        }
      }
    },
    [currentParams, runFn],
  );

  const reset = useCallback(() => {
    seqRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    setState(null);
    setIsPending(false);
    setPendingSignature(null);
    setError(null);
  }, []);

  const isStale = state !== null && state.signature !== currentSig;
  const isPendingForDifferentInputs =
    isPending && pendingSignature !== null && pendingSignature !== currentSig;

  return {
    result: state,
    data: state?.data,
    snapshot: state?.snapshot,
    isStale,
    isPending,
    isPendingForDifferentInputs,
    error,
    execute,
    reset,
    currentSig,
  };
}
