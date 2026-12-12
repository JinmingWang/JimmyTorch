import type { StateCreator } from "zustand";
import type { UIState } from "./uiStore";
import { fetchTree, type RunNode, type TreeResponse } from "../api/rest";

export interface RunKey { dataset: string; model: string; run_name: string; }

export function keyOf(k: RunKey): string {
  return `${k.dataset}\u0000${k.model}\u0000${k.run_name}`;
}

export function parseKey(s: string): RunKey {
  const [dataset, model, run_name] = s.split("\u0000");
  return { dataset, model, run_name };
}

export interface RunTree {
  tree: TreeResponse | null;
  loadedTree: boolean;

  loadTree: () => Promise<void>;
  applyTreeUpdate: (t: TreeResponse) => void;

}

export const runTree: StateCreator<UIState, [], [], RunTree> = (set, get) => ({
  tree: null,
  loadedTree: false,
  async loadTree() {
    const previous = get().tree;
    const t = await fetchTree();
    // A more recent websocket snapshot can arrive while the GET is pending.
    if (get().tree === previous) set({ tree: t, loadedTree: true });
  },

  applyTreeUpdate(t) {
    // Prune checked keys that no longer exist.
    const currentKeys = new Set<string>();
    for (const [ds, models] of Object.entries(t.datasets)) {
      for (const [m, runs] of Object.entries(models)) {
        for (const r of Object.keys(runs)) {
          currentKeys.add(keyOf({ dataset: ds, model: m, run_name: r }));
        }
      }
    }
    const currentChecked = get().checkedKeys;
    const pruned = new Set<string>();
    for (const k of currentChecked) if (currentKeys.has(k)) pruned.add(k);
    const selected = get().selectedKey;
    set({
      tree: t,
      loadedTree: true,
      checkedKeys: pruned.size === currentChecked.size ? currentChecked : pruned,
      selectedKey: selected && currentKeys.has(selected) ? selected : null,
    });
  },
});

export function iterRuns(tree: TreeResponse | null): RunNode[] {
  if (!tree) return [];
  const out: RunNode[] = [];
  for (const [_, models] of Object.entries(tree.datasets)) {
    for (const [__, runs] of Object.entries(models)) {
      for (const r of Object.values(runs)) out.push(r);
    }
  }
  return out;
}

export function findRun(tree: TreeResponse | null, key: string): RunNode | null {
  if (!tree) return null;
  const k = parseKey(key);
  return tree.datasets[k.dataset]?.[k.model]?.[k.run_name] ?? null;
}

export const RUN_COLORS = [
  "#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#5e3c99",
  "#17becf", "#e7298a", "#66a61e", "#a6761d", "#1f78b4", "#e31a1c",
];

/** Deterministic default color for a run key when the user hasn't picked one. */
export function defaultColorForKey(key: string): string {
  let h = 0;
  for (let i = 0; i < key.length; i++) h = (h * 31 + key.charCodeAt(i)) >>> 0;
  return RUN_COLORS[h % RUN_COLORS.length];
}

export function effectiveColor(node: RunNode): string {
  return node.color && node.color.length > 0
    ? node.color
    : defaultColorForKey(keyOf(node));
}
