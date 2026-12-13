import type uPlot from "uplot";
import { markerPaths, type RunStyle } from "../../state/runMarkers";

type Range = { start: number | null; end: number | null };

// Each run may use a different step schedule. Index the points actually drawn
// by uPlot once per history update, omitting gaps and log-filtered samples.
function sampleIndices(values: uPlot.AlignedData[number]) {
  const indices: number[] = [];
  for (let i = 0; i < values.length; i++) {
    if (Number.isFinite(values[i])) indices.push(i);
  }
  return indices;
}

// The line spans gaps. Interpolate in screen space so markers sit on the
// rendered segment even for a logarithmic Y axis or a fractional range handle.
function lineY(u: uPlot, series: number, indices: number[], step: number) {
  const steps = u.data[0];
  const values = u.data[series];
  let lo = 0, hi = indices.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (steps[indices[mid]] < step) lo = mid + 1;
    else hi = mid;
  }
  const right = indices[lo];
  const y1 = u.valToPos(values[right]!, "y", true);
  if (steps[right] === step) return y1;
  const left = indices[lo - 1];
  const y0 = u.valToPos(values[left]!, "y", true);
  return y0 + (y1 - y0) * (step - steps[left]) / (steps[right] - steps[left]);
}

export function runMarkerLayer(styles: RunStyle[], background: string) {
  const paths = styles.map(s => new Path2D(markerPaths[s.marker]));
  const series = styles.map((_, i) => i);
  let data: uPlot.AlignedData | undefined;
  let samples: number[][] = [];

  return (u: uPlot, range: Range, cursor: number | null) => {
    const { ctx, bbox, scales } = u;
    const { min, max } = scales.x;
    if (min == null || max == null) return;
    if (data !== u.data) {
      data = u.data;
      samples = styles.map((_, i) => sampleIndices(u.data[i + 1]));
    }

    const steps = u.data[0];
    const cursorStep = cursor == null ? null : steps[cursor];
    const dpr = window.devicePixelRatio || 1;
    ctx.save();
    ctx.strokeStyle = background;
    ctx.lineJoin = "round";
    // Draw the highlighted run last so coincident markers can't obscure it.
    const alpha = (i: number) => u.series[i + 1].alpha ?? 1;
    const focused = series.some(i => alpha(i) < 1);
    const order = focused ? series.slice().sort((a, b) => alpha(a) - alpha(b)) : series;
    order.forEach(i => {
      const indices = samples[i];
      if (!indices.length) return;
      // Clip the window to this run's span. A shorter run ends at its last
      // sample, never at an extrapolated value on the other side of the plot.
      const left = Math.max(min, steps[indices[0]]);
      const right = Math.min(max, steps[indices[indices.length - 1]]);
      if (left > right) return;

      ctx.globalAlpha = alpha(i);
      ctx.fillStyle = styles[i].color;
      const size = focused && alpha(i) === 1 ? 12 : styles.length > 6 ? 8 : 10;
      const anchors = new Set([left, right, range.start, range.end, cursorStep]);
      for (const step of anchors) {
        if (step == null || step < left || step > right) continue;
        const y = lineY(u, i + 1, indices, step);
        if (!(y >= bbox.top && y <= bbox.top + bbox.height)) continue;
        const x = u.valToPos(step, "x", true);
        const scale = (size + (step === cursorStep ? 1 : 0)) * dpr / 16;
        ctx.save();
        ctx.translate(x - 8 * scale, y - 8 * scale);
        ctx.scale(scale, scale);
        ctx.lineWidth = 2 * dpr / scale;
        ctx.stroke(paths[i]);
        ctx.fill(paths[i]);
        ctx.restore();
      }
    });
    ctx.restore();
  };
}
