import uPlot from "uplot";

type Bounds = [number, number];
export type PlotView = { x: Bounds; y: Bounds | null };

export function applyView(plot: uPlot, { x, y }: PlotView) {
  // Setting X also refits automatic Y scales, even after a two-axis drag zoom.
  plot.setScale("x", { min: x[0], max: x[1] });
  if (!y) return;
  // A saved viewport from a linear axis may be invalid after switching to log.
  if (plot.scales.y.distr === 3 && !(y[0] > 0 && y[0] < y[1] && Number.isFinite(y[1]))) return;
  plot.setScale("y", { min: y[0], max: y[1] });
}

export function logLimits([lo, hi]: uPlot.Range.MinMax): uPlot.Range.MinMax {
  const min = lo != null && Number.isFinite(lo) && lo > 0 ? lo : null;
  const max = hi != null && Number.isFinite(hi) && hi > 0 ? hi : null;
  return min != null && max != null && min >= max ? [null, null] : [min, max];
}

export function logYScale([lo, hi]: uPlot.Range.MinMax): uPlot.Scale {
  if (lo == null && hi == null) return { distr: 3 };
  return {
    distr: 3,
    range: (_plot, min, max) => {
      if (lo != null && hi != null) return [lo, hi];
      if (min == null || max == null) return [null, null];
      const auto = uPlot.rangeLog(min, max, 10, false);
      const lower = lo ?? auto[0];
      const upper = hi ?? auto[1];
      return lower != null && upper != null && lower < upper ? [lower, upper] : auto;
    },
  };
}
