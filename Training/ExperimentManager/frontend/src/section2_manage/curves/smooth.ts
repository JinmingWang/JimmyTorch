import type { ScalarPoint } from "../../api/rest";

/** Exponential moving average smoothing (TensorBoard-style). ``factor`` in [0, 1). */
export function smoothSeries(points: ScalarPoint[], factor: number): ScalarPoint[] {
  if (factor <= 0 || points.length === 0) return points;
  const f = Math.min(0.99, factor);
  const out: ScalarPoint[] = new Array(points.length);
  let ema = 0;
  let debias = 0;
  for (let i = 0; i < points.length; i++) {
    ema = ema * f + points[i].value * (1 - f);
    debias = debias * f + (1 - f);
    out[i] = { ...points[i], value: ema / Math.max(debias, 1e-9) };
  }
  return out;
}

// Count chart points, since the live log can contain hundreds of records per point.
// Truncate before smoothing so hidden peaks cannot influence the visible range.
export function visibleCurve(sampled: ScalarPoint[], skip: number, smoothing: number) {
  return {
    skipped: Math.min(skip, sampled.length),
    points: smoothSeries(skip ? sampled.slice(skip) : sampled, smoothing),
  };
}

export function computeRange(
  seriesList: ScalarPoint[][],
  override: [number | null, number | null],
  axis: "x" | "y",
): [number, number] {
  const [lo, hi] = override;
  let mn = Infinity;
  let mx = -Infinity;
  for (const s of seriesList) {
    for (const p of s) {
      const v = axis === "x" ? p.step : p.value;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
  }
  if (!isFinite(mn) || !isFinite(mx)) return [0, 1];
  // Skipping the start of a short run can leave a single step.
  const pad = axis === "y" ? (mx - mn || 1) * 0.05 : mn === mx ? 1 : 0;
  return [lo ?? mn - pad, hi ?? mx + pad];
}
