import { useEffect, useMemo, useState } from "react";
import type { ScalarPoint } from "../../api/rest";
import { historyFor, useRevision } from "../../state/runData";
import { useShallow } from "zustand/react/shallow";
import { findRun, keyOf, useUIStore } from "../../state/uiStore";
import { selectRunStyles, type RunStyle } from "../../state/runMarkers";
import { useLiveStore } from "../../state/liveStore";
import { visibleCurve } from "./smooth";
import { bucketDownsample } from "./downsample";

interface Samples {
  runKey: string;
  points: ScalarPoint[];
}

export interface RunSeries extends Samples, RunStyle {
  isLive: boolean;
  skipped?: number;
}

export function useCurveData(tag: string, runKeys: string[], skipInitial: number, smoothing: number) {
  const revision = useRevision(runKeys);
  const loadedTree = useUIStore((s) => s.loadedTree);
  const [error, setError] = useState(false);
  const [sampled, setSampled] = useState<Samples[]>([]);

  const styles = useUIStore(useShallow(s => {
    const byKey = selectRunStyles(s);
    return sampled.map(run => byKey.get(run.runKey));
  }));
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
      return { runKey: keyOf(node), points: bucketDownsample(resp.points) };
    })).then(data => {
      if (!cancelled) { setSampled(data); setError(false); }
    }).catch(() => { if (!cancelled) setError(true); });
    return () => { cancelled = true; };
  }, [tag, revision, loadedTree]);

  const displayed = useMemo(() => sampled.flatMap((s, i): RunSeries[] => {
    const style = styles[i];
    if (!style) return [];
    return [{ ...s, ...style, isLive: s.runKey === liveKey, ...visibleCurve(s.points, skipInitial, smoothing) }];
  }), [sampled, styles, skipInitial, smoothing, liveKey]);

  return { sampled, displayed, error };
}
