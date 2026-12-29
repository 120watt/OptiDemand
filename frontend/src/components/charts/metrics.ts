import type { Points } from "../../types/series";
export function forecastMetrics(actual: Points, predicted: Points) {
  let count = 0,
    sum = 0,
    abs = 0,
    squares = 0,
    volume = 0;
  actual.forEach((a, i) => {
    const p = predicted[i];
    if (a == null || p == null || !Number.isFinite(a) || !Number.isFinite(p))
      return;
    const error = p - a;
    count++;
    sum += error;
    abs += Math.abs(error);
    squares += error * error;
    volume += Math.abs(a);
  });
  return {
    count,
    mae: count ? abs / count : null,
    rmse: count ? Math.sqrt(squares / count) : null,
    wmape: volume ? (100 * abs) / volume : null,
    bias: count ? sum / count : null,
  };
}
