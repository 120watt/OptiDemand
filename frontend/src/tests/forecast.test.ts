import { expect, it } from "vitest";
import { forecastMetrics } from "../components/charts/metrics";
import { forecastView } from "../components/charts/forecast";
import type { SkuSeries } from "../types/series";
it("scores observed pairs only, including zero sales", () => {
  const score = forecastMetrics([10, null, 0, 20, 99], [12, 100, 1, 16, null]);
  expect(score.count).toBe(3);
  expect(score.mae).toBeCloseTo(7 / 3);
  expect(score.rmse).toBeCloseTo(Math.sqrt(7));
  expect(score.wmape).toBeCloseTo(700 / 30);
  expect(score.bias).toBeCloseTo(-1 / 3);
});
it("leaves undefined metrics empty", () => {
  expect(forecastMetrics([0], [1]).wmape).toBeNull();
  expect(forecastMetrics([null], [1])).toEqual({
    count: 0,
    mae: null,
    rmse: null,
    bias: null,
    wmape: null,
  });
});
it("keeps gaps and rejects other-model, null and extrapolated intervals", () => {
  const data: SkuSeries = {
    dataset_id: "d",
    dataset_version: 1,
    dates: ["1", "2", "3"],
    actual: [1, null, 2],
    sku_meta: {
      store_id: "s",
      item_id: "a",
      category: "x",
      region: "r",
      obs_count: 2,
      total_quantity: 3,
    },
    missing_dates_represented_as_null: true,
    available_models: [],
    catalog_sample: [],
    val_predictions: {},
    future_predictions: {
      lgbm_tweedie: {
        dates: ["4", "5"],
        values: [2, 3],
        trained_horizon_days: 1,
        extrapolated_days: 1,
      },
    },
  };
  const b = { p10: 0, p90: 3, extrapolated: false };
  const view = forecastView(data, ["lgbm_tweedie"], 14, 7, false, true, {
    other: { 4: b },
    lgbm_tweedie: { 4: { ...b, p10: null }, 5: b },
  });
  expect(view.canBand).toBe(false);
  expect(view.option.series).toEqual(
    expect.arrayContaining([
      expect.objectContaining({ connectNulls: false, data: [1, "-", 2] }),
    ]),
  );
  expect(
    forecastView(data, ["lgbm_tweedie"], 14, 7, true, true, {
      lgbm_tweedie: { 4: b },
    }).canBand,
  ).toBe(true);
});
