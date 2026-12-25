import { markerPaths, type Marker } from "../state/runMarkers";

// Run Tree glyphs use a 16 × 16 viewBox, including the asymmetric triangles.
export function markerAt(marker: Marker, x: number, y: number) {
  return { d: markerPaths[marker], transform: `translate(${x - 8} ${y - 8})` };
}

const compact = new Intl.NumberFormat("en", { notation: "compact", maximumSignificantDigits: 5 });
export function format(value: number) {
  const v = Math.abs(value);
  if (v !== 0 && (v < 0.001 || v >= 1e15)) return Number(value.toPrecision(5)).toExponential();
  return compact.format(value);
}

// Work in normalized units so padding, tick spacing and interpolation also work
// for very large values and for small learning rates.
export function scale(values: number[], tickCount: number, includeZero = false) {
  let min = includeZero ? 0 : values[0], max = min;
  for (const value of values) {
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  if (includeZero && min === max) max = 1;
  const unit = Math.max(Math.abs(min), Math.abs(max)) || 1;
  const lo = min / unit, hi = max / unit;
  const padding = lo === hi ? 0.08 : (hi - lo) * 0.08;
  const lower = includeZero && lo === 0 ? 0 : lo - padding;
  const upper = includeZero && hi === 0 ? 0 : hi + padding;
  const rawStep = (upper - lower) / tickCount;
  const exponent = Math.floor(Math.log10(rawStep) + Math.log10(unit));
  const stepUnit = Math.pow(10, Math.max(-323, exponent)) / unit || rawStep;
  const multiple = [1, 2, 2.5, 5, 10].find((n) => n * stepUnit >= rawStep) ?? 10;
  const step = multiple * stepUnit;
  const first = Math.ceil(lower / step);
  const stepValue = step * unit;
  const ticks: { at: number; label: string }[] = [];
  for (let i = 0; i <= tickCount + 1; i++) {
    const n = (first + i) * step;
    if (n > upper) break;
    const value = n * unit;
    if (Number.isFinite(value)) {
      // Closely spaced metrics can share the same compact label.
      const label = format(value) === format(value + stepValue) ? String(Number(value.toPrecision(14))) : format(value);
      ticks.push({ at: (n - lower) / (upper - lower), label });
    }
  }
  return {
    ticks,
    position: (v: number) => (v / unit - lower) / (upper - lower),
    value: (t: number) => (lower + t * (upper - lower)) * unit,
  };
}

export type Grouping = "none" | "model";

// Keep input order within each model, even when runs from different datasets are interleaved.
export function barLayout<T extends { model: string }>(
  runs: T[], grouping: Grouping, available: number, horizontal: boolean,
) {
  const groups = new Map<string | number, T[]>();
  runs.forEach((run, i) => {
    const key = grouping === "model" ? run.model : i;
    const group = groups.get(key);
    if (group) group.push(run);
    else groups.set(key, [run]);
  });
  const minWidth = horizontal ? 34 : 36;
  const minGap = horizontal ? (grouping === "model" ? 46 : 16)
    : Math.max(14, Math.min(40, available / runs.length * .26));
  const length = Math.max(available, minWidth * runs.length + minGap * groups.size);
  const width = Math.min(horizontal ? 60 : 160, (length - minGap * groups.size) / runs.length);
  const gap = (length - width * runs.length) / groups.size;
  let start = gap / 2;
  const bands = Array.from(groups.values(), (members) => {
    const band = { start, length: width * members.length, members };
    start += band.length + gap;
    return band;
  });
  return { length, width, gap, bands };
}
