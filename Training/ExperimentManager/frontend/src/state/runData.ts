import { useEffect } from "react";
import { fetchFigureIndex, fetchRunSummary, fetchScalars, type RunNode } from "../api/rest";
import { findRun, keyOf, parseKey, useUIStore, type RunKey } from "./uiStore";

// One poll clock for both pages. Tree events carry the committed close time.
// A final snapshot can precede the SQLite commit, so never use it as a data revision.
export function usePollRuns() {
  const tick = useUIStore(s => s.poll);
  useEffect(() => {
    const timer = window.setInterval(tick, 10000);
    return () => window.clearInterval(timer);
  }, [tick]);
}

function version(node: RunNode | null, poll: number, manual: number, summary: boolean) {
  if (!node) return null;
  const active = !node.closed_at && (node.writer_active || ["training","evaluating"].includes(node.status));
  return [node.created_at, node.closed_at, active ? poll : node.closed_at ?? node.updated_at, manual,
    summary ? node.profile_revision ?? node.has_profile : null, summary ? node.comments_revision : null];
}

export function useRevision(keys: string[], summary = false) {
  return useUIStore(s => JSON.stringify(keys.map(key =>
    [key, version(findRun(s.tree, key), s.pollTick, s.refreshTick, summary)])));
}

// Share in-flight reads without tying request cancellation to any one card.
// Replace the old revision in place and bound the completed history cache.
const cache = new Map<string, { revision: string; value: Promise<unknown> }>();
function read<T>(run: RunKey, field: string, tag: string, load: () => Promise<T>): Promise<T> {
  const s = useUIStore.getState();
  const key = keyOf(run);
  const id = JSON.stringify([key, field, tag]);
  const revision = JSON.stringify(version(findRun(s.tree, key), s.pollTick, s.refreshTick, field === "summary"));
  const old = cache.get(id);
  cache.delete(id);
  if (old?.revision === revision) {
    cache.set(id, old);
    return old.value as Promise<T>;
  }
  const value = load().catch(error => {
    if (cache.get(id)?.value === value) cache.delete(id);
    throw error;
  });
  cache.set(id, { revision, value });
  if (cache.size > 192) cache.delete(cache.keys().next().value!);
  return value;
}

export function summaryFor(key: string) {
  const run = parseKey(key);
  return read(run, "summary", "", () => fetchRunSummary(run.dataset, run.model, run.run_name));
}

export function historyFor(run: RunKey, tag: string) {
  return read(run, "scalar", tag, () => fetchScalars(run.dataset, run.model, run.run_name, tag, null));
}

export function figuresFor(run: RunKey, tag: string) {
  return read(run, "figures", tag, () => fetchFigureIndex(run.dataset, run.model, run.run_name, tag));
}
