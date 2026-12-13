import type { TreeResponse } from "../api/rest";
import type { UIState } from "./uiStore";
import { effectiveColor, iterRuns, keyOf } from "./runTree";

// One 16-unit outline for the picker, legend and canvas (including PNG exports).
export const markerPaths = {
  Circle: "M8 1.5a6.5 6.5 0 1 0 0 13a6.5 6.5 0 1 0 0-13Z",
  Triangle: "M8 0.5L15.5 14H0.5Z",
  Square: "M2 2H14V14H2Z",
  Diamond: "M8 0L16 8L8 16L0 8Z",
  Plus: "M5.5 0.5H10.5V5.5H15.5V10.5H10.5V15.5H5.5V10.5H0.5V5.5H5.5Z",
  "Inverted triangle": "M0.5 2H15.5L8 15.5Z",
};
export type Marker = keyof typeof markerPaths;
export const markers = Object.keys(markerPaths) as Marker[];
export interface RunStyle { color: string; marker: Marker }

function rgb(color: string): number {
  const hex = color.replace(/^#/, "");
  return parseInt(hex.length === 3 ? hex.replace(/./g, "$&$&") : hex.slice(0, 6), 16) || 0;
}

// Maximize distance to the nearest color already using this shape. When
// all shapes have been used for this color, prefer its least repeated pair.
function separation(color: number, used: Map<number, number>) {
  const repeats = used.get(color);
  if (repeats) return -repeats;
  let min = 100 ** 2;
  for (const other of used.keys()) {
    const r = (other >> 16) - (color >> 16);
    const g = ((other >> 8) & 255) - ((color >> 8) & 255);
    const b = (other & 255) - (color & 255);
    min = Math.min(min, r * r + g * g + b * b);
  }
  return min;
}

// Use the whole tree so checking, filtering and changing metrics cannot reassign
// shapes. Reserve explicit choices first. Newer runs choose after older ones.
export function assignRunStyles(tree: TreeResponse | null, overrides: Record<string, Marker>) {
  const runs = iterRuns(tree).map(node => {
    const key = keyOf(node);
    const color = effectiveColor(node);
    const fixed = markers.includes(overrides[key]) ? overrides[key] : null;
    return { key, color, fixed, created: node.created_at ?? 0 };
  }).sort((a, b) => Number(!!b.fixed) - Number(!!a.fixed) ||
    a.created - b.created || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));

  const styles = new Map<string, RunStyle>();
  const used = markers.map(marker => ({ marker, colors: new Map<number, number>(), count: 0 }));
  for (const { key, color, fixed } of runs) {
    const value = rgb(color);
    let slot = used[0];
    let best = -Infinity;
    for (const candidate of used) {
      if (candidate.marker === fixed) { slot = candidate; break; }
      const distance = separation(value, candidate.colors);
      if (distance > best || (distance === best && candidate.count < slot.count)) {
        best = distance;
        slot = candidate;
      }
    }
    slot.colors.set(value, (slot.colors.get(value) ?? 0) + 1);
    slot.count++;
    styles.set(key, { color, marker: slot.marker });
  }
  return styles;
}

// Share the assignment across cards. Preserve unchanged entries on tree updates
// so a status or star change doesn't rebuild plotted data.
let previousTree: TreeResponse | null;
let previousOverrides: Record<string, Marker>;
let styles = new Map<string, RunStyle>();
export function selectRunStyles({ tree, markerOverrides }: Pick<UIState, "tree" | "markerOverrides">) {
  if (tree !== previousTree || markerOverrides !== previousOverrides) {
    const next = assignRunStyles(tree, markerOverrides);
    for (const [key, style] of next) {
      const previous = styles.get(key);
      if (previous?.color === style.color && previous.marker === style.marker) next.set(key, previous);
    }
    styles = next;
    previousTree = tree;
    previousOverrides = markerOverrides;
  }
  return styles;
}
