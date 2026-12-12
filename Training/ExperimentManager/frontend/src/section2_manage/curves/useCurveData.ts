import { useEffect, useMemo, useState } from "react";
import type { ScalarPoint } from "../../api/rest";
import { historyFor, useRevision } from "../../state/runData";
import { effectiveColor, findRun, keyOf, useUIStore } from "../../state/uiStore";
import { useLiveStore } from "../../state/liveStore";
import { visibleCurve } from "./smooth";
import { bucketDownsample } from "./downsample";

export interface RunSeries {
  runKey: string;
  color: string;
  isLive: boolean;
  points: ScalarPoint[];
  skipped?: number;
}

export function useCurveData(tag: string, runKeys: string[], skipInitial: number, smoothing: number) {
  const revision = useRevision(runKeys);
  const loadedTree = useUIStore((s) => s.loadedTree);
  const [error, setError] = useState(false);
  const [sampled, setSampled] = useState<RunSeries[]>([]);

  const appearance = useUIStore(s => JSON.stringify(runKeys.map(k => findRun(s.tree, k)?.color)));
  const liveKey = useLiveStore(({snapshot: live, wsState}) => {
    const r = live?.run;
    return wsState === "open" && live?.connected && r?.dataset && r.model && r.run_name
      ? keyOf({ dataset: r.dataset, model: r.model, run_name: r.run_name }) : null;
  });
  useEffect(() => {
    if (!loadedTree) return;
    let cancelled = false;
    const nodes = runKeys.map(k => findRun(useUIStore.getState().tree, k)).filter(n => !!n);
    void Promise.all(nodes.map(async node => {
      const resp = await historyFor(node, tag);
      return { runKey: keyOf(node), color: effectiveColor(node), isLive: false,
        points: bucketDownsample(resp.points) };
    })).then(data => {
      if (!cancelled) { setSampled(data); setError(false); }
    }).catch(() => { if (!cancelled) setError(true); });
    return () => { cancelled = true; };
  }, [tag, revision, loadedTree, appearance]);

  const displayed = useMemo(() => sampled.map((s) => ({
    ...s, isLive: s.runKey === liveKey, ...visibleCurve(s.points, skipInitial, smoothing),
  })), [sampled, skipInitial, smoothing, liveKey]);

  return { sampled, displayed, error };
}
