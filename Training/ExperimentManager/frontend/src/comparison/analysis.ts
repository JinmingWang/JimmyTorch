import type { Reduction, ScalarPoint } from "../api/rest";

export type Statistic = Reduction | "step" | "common" | "mean" | "auc";
export type Direction = "min" | "max";
export type Objectives = { x: Direction; y: Direction };

// Sort best X first and break ties by best Y. Equal pairs share a single corner.
export function frontier<T extends { x: number; y: number }>(points: T[], objectives: Objectives) {
  const dx = objectives.x === "min" ? 1 : -1;
  const dy = objectives.y === "min" ? 1 : -1;
  const sorted = [...points].sort((a, b) => dx * (a.x - b.x) || dy * (a.y - b.y));
  const corners: T[] = [];
  let best = Infinity;
  for (const point of sorted) {
    if (dy * point.y < best) {
      corners.push(point);
      best = dy * point.y;
    }
  }
  return corners;
}

// The dominated region is the union of rectangles extending toward the worst corner.
export function staircase(corners: { cx: number; cy: number }[], worstX: number, worstY: number) {
  if (!corners.length) return "";
  return `M${corners[0].cx},${worstY}` + corners.map((p, i) =>
    `V${p.cy}H${corners[i + 1]?.cx ?? worstX}`).join("");
}

export type Trace = Map<number, number>;
export function makeTrace(points: ScalarPoint[]): Trace {
  // The API returns ascending steps. For repeated steps use the last finite observation.
  const trace: Trace = new Map();
  for (const p of points) if (Number.isFinite(p.value)) trace.set(p.step, p.value);
  return trace;
}

export function latestCommon(traces: Trace[]) {
  if (!traces.length) return undefined;
  const smallest = traces.reduce((a, b) => a.size <= b.size ? a : b);
  for (const step of Array.from(smallest.keys()).reverse()) {
    if (traces.every((t) => t.has(step))) return step;
  }
}

export function measure(trace: Trace, stat: Statistic, argument: number | undefined) {
  if (stat === "step" || stat === "common") return argument == null ? undefined : trace.get(argument);
  if (stat === "mean") {
    if (!argument || argument > trace.size) return undefined;
    return Array.from(trace.values()).slice(-argument).reduce((a, b) => a + b, 0) / argument;
  }
  if (stat !== "auc" || trace.size < 2) return undefined;
  let sum = 0;
  let previous: [number, number] | undefined;
  for (const entry of trace) {
    if (previous) sum += (entry[0] - previous[0]) * (previous[1] + entry[1]) / 2;
    previous = entry;
  }
  return sum;
}

// DynamicConfig values are sometimes stored as multiline text, including nested optimizer output.
export function flattenSettings(value: unknown) {
  const cells = new Map<string, string>();
  function visit(v: unknown, path: string) {
    if (typeof v === "string" && /^-- .+ Config --\r?\n/.test(v)) {
      const [header, ...lines] = v.split(/\r?\n/);
      cells.set(path + ".(type)", header.slice(3, -10));
      let key = "";
      for (const line of lines) {
        const match = /^(\w+): (.*)$/.exec(line);
        if (match) {
          key = path + "." + match[1];
          cells.set(key, match[2]);
        } else if (key && line) cells.set(key, cells.get(key) + "\n" + line);
      }
    } else if (v && typeof v === "object" && !Array.isArray(v)) {
      for (const [name, item] of Object.entries(v)) {
        const field = name.replaceAll("\\", "\\\\").replaceAll(".", "\\.");
        visit(item, path ? path + "." + field : field);
      }
    } else if (path || v != null) {
      cells.set(path || "Configuration", JSON.stringify(v));
    }
  }
  visit(value, "");
  return cells;
}
