import { act, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  canonicalSignature,
  findNonFiniteParam,
  useCalculationSnapshot,
} from "../hooks/useCalculationSnapshot";
import { alignForecastIntervals } from "../components/charts/alignIntervals";
import type { ForecastsResponse } from "../types/phase5b";
import type { SkuSeries } from "../types/series";

const baseSeries: SkuSeries = {
  dataset_id: "ds_a",
  dataset_version: 2,
  missing_dates_represented_as_null: true,
  sku_meta: {
    store_id: "S1",
    item_id: "I1",
    category: "BEV",
    region: "SOUTH",
    obs_count: 3,
    total_quantity: 12,
  },
  dates: ["2026-01-01", "2026-01-02", "2026-01-03"],
  actual: [4, 4, 4],
  available_models: ["lgbm_tweedie"],
  val_predictions: {},
  future_predictions: {
    lgbm_tweedie: {
      origin_date: "2026-01-03",
      dates: ["2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"],
      values: [5, 5, 5, 5],
      trained_horizon_days: 3,
      extrapolated_days: 1,
    },
  },
  catalog_sample: [{ store_id: "S1", item_id: "I1", category: "BEV" }],
};

function makeFc(overrides: Partial<ForecastsResponse> = {}): ForecastsResponse {
  return {
    dataset_scope: "custom_upload",
    dataset_id: "ds_a",
    dataset_version: 2,
    model_artifact_id: "art_1",
    forecast_origin_date: "2026-01-03",
    dates: ["2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"],
    model_requested: "lgbm_tweedie",
    model_used: "lgbm_tweedie",
    fallback_used: false,
    fallback_reason: null,
    trained_horizon_days: 3,
    directly_predicted_days: 3,
    extrapolated_days: 1,
    extension_method: "periodic_3d_tail_repeat",
    interval_calibration_applicable: false,
    direct_horizon_intervals_available: true,
    calibrated_interval_days: 3,
    horizon_days: 4,
    intervals_source: "model_validation_residual_quantiles_direct_days_1_to_3_only",
    series: [
      {
        store_id: "S1",
        item_id: "I1",
        category: "BEV",
        point_forecast: [5, 5, 5, 5],
        p10: [2, 3, 2, null],
        p90: [8, 7, 8, null],
      },
    ],
    ...overrides,
  };
}

describe("Checkpoint 5B.2 strict snapshot serialization & artifact invalidation", () => {
  it("never collides undefined, null, empty string, NaN, or +/-Infinity", () => {
    expect(canonicalSignature({ a: undefined })).not.toBe(canonicalSignature({}));
    expect(canonicalSignature({ a: undefined })).not.toBe(canonicalSignature({ a: null }));
    expect(canonicalSignature({ a: Number.NaN })).not.toBe(canonicalSignature({ a: null }));
    expect(canonicalSignature({ a: Number.POSITIVE_INFINITY })).not.toBe(
      canonicalSignature({ a: Number.NEGATIVE_INFINITY }),
    );
    expect(canonicalSignature({ a: "" })).not.toBe(canonicalSignature({ a: null }));
    expect(canonicalSignature({ arr: [1, 2] })).not.toBe(canonicalSignature({ arr: [2, 1] }));
    expect(findNonFiniteParam({ nested: { cap: Number.NaN } })).toBe("nested.cap");
  });

  it("invalidates on artifactKey change (retraining same model) and rejects non-finite input", async () => {
    const { result, rerender } = renderHook(
      ({ artifactKey, cap }: { artifactKey: string; cap: number | null }) =>
        useCalculationSnapshot({
          scopeKey: "ds_a@2",
          artifactKey,
          currentParams: { cap },
          runFn: async (p) => `qty:${p.cap}`,
        }),
      { initialProps: { artifactKey: "art_v1", cap: 30 as number | null } },
    );

    await act(async () => {
      await result.current.execute();
    });
    expect(result.current.status).toBe("fresh");
    expect(result.current.isStale).toBe(false);

    // Same-name model retrained -> artifactKey changes -> result invalidated immediately!
    rerender({ artifactKey: "art_v2", cap: 30 });
    expect(result.current.isStale).toBe(true);
    expect(result.current.isArtifactChanged).toBe(true);
    expect(result.current.status).toBe("stale");

    // NaN rejected before executing network call
    rerender({ artifactKey: "art_v2", cap: Number.NaN });
    await act(async () => {
      const out = await result.current.execute();
      expect(out).toBeUndefined();
    });
    expect(result.current.status).toBe("error");
    expect(result.current.error?.message).toMatch(/non-finite/i);
  });

  it("marks previous result stale if recalculation fails and prevents unmount setState", async () => {
    let shouldFail = false;
    const { result, unmount } = renderHook(() =>
      useCalculationSnapshot({
        scopeKey: "ds_a@2",
        artifactKey: "art_1",
        currentParams: { x: 1 },
        runFn: async () => {
          if (shouldFail) throw new Error("boom");
          return "ok";
        },
      }),
    );

    await act(async () => {
      await result.current.execute();
    });
    expect(result.current.status).toBe("fresh");

    shouldFail = true;
    await act(async () => {
      await result.current.execute();
    });
    expect(result.current.status).toBe("error");
    expect(result.current.isStale).toBe(true);
    unmount();
  });
});

describe("Checkpoint 5B.2 adversarial forecast interval & date alignment", () => {
  const expected = {
    datasetId: "ds_a",
    datasetVersion: 2,
    modelName: "lgbm_tweedie",
    storeId: "S1",
    itemId: "I1",
    series: baseSeries,
    chartHorizon: 4,
  };

  it("rejects mismatched dataset, version, model fallback, origin, and length", () => {
    expect(alignForecastIntervals(makeFc({ dataset_id: "ds_b" }), expected).status.state).toBe(
      "error",
    );
    expect(alignForecastIntervals(makeFc({ dataset_version: 1 }), expected).status.state).toBe(
      "error",
    );
    expect(
      alignForecastIntervals(makeFc({ model_used: "seasonal_naive_7" }), expected).status.state,
    ).toBe("fallback");
    expect(
      alignForecastIntervals(makeFc({ forecast_origin_date: "2026-01-01" }), expected).status.state,
    ).toBe("error");
    expect(
      alignForecastIntervals(makeFc({ dates: ["2026-01-04", "2026-01-05"] }), expected).status
        .state,
    ).toBe("error");
  });

  it("rejects malformed/reversed bounds and labels nonconsecutive available days honestly", () => {
    const res = makeFc({
      series: [
        {
          store_id: "S1",
          item_id: "I1",
          category: "BEV",
          point_forecast: [5, 5, 5, 5],
          p10: [2, 9, 3, null], // index 1 reversed: 9 > 7!
          p90: [8, 7, 6, null],
        },
      ],
    });
    const out = alignForecastIntervals(res, expected);
    expect(out.status.state).toBe("ready");
    expect(out.status.message).toMatch(/nonconsecutive/i);
    expect(out.status.message).toContain("(1, 3)");
    expect(out.status.message).toMatch(/malformed bound/i);
    expect(out.aligned?.["2026-01-05"]?.p10).toBeNull();
    expect(out.aligned?.["2026-01-07"]?.extrapolated).toBe(true);
  });
});
