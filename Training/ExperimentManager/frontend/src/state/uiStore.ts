import { create } from "zustand";
import { preferences, type Preferences } from "./preferences";
import { runTree, type RunTree } from "./runTree";

export * from "./runTree";
export type { ExperimentNote } from "./preferences";

// Only transient view state lives here. Persisted preferences and the server
// tree share a store so removal and selection pruning remain one atomic update.
export interface UIState extends Preferences, RunTree {
  selectedKey: string | null;
  select: (key: string | null) => void;
  // Currently-expanded curve tag (only one at a time). Not persisted.
  expandedTag: string | null;

  // Bumped when the user clicks the manual refresh button. Not persisted.
  refreshTick: number;
  pollTick: number;
  poll: () => void;

  setExpandedTag: (tag: string | null) => void;
  bumpRefresh: () => void;
}

export const useUIStore = create<UIState>((set, get, api) => ({
  ...preferences(set, get, api),
  ...runTree(set, get, api),
  selectedKey: null,
  expandedTag: null,
  refreshTick: 0,
  pollTick: 0,
  poll: () => set(s => ({ pollTick: s.pollTick + 1 })),

  select(key) {
    set({ selectedKey: key });
  },

  bumpRefresh() {
    set({ refreshTick: get().refreshTick + 1 });
  },

  setExpandedTag(tag) {
    set({ expandedTag: tag });
  },
}));
