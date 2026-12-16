import { useLanguage } from "../language";
import { useEffect, useState, type RefObject } from "react";
import { useLiveStore } from "../state/liveStore";
import { formatInt, formatRate, formatPercent, formatDuration } from "../utils/format";

export function TrainingStrip({ panel, onReturn }: { panel: RefObject<HTMLElement>; onReturn(): void }) {
  const { tr, zh } = useLanguage();
  const [past, setPast] = useState(false);
  const snapshot = useLiveStore((s) => s.snapshot);
  const ws = useLiveStore((s) => s.wsState);
  useEffect(() => {
    const target = panel.current;
    if (!target) return;
    const observer = new IntersectionObserver(([entry]) => setPast(entry.boundingClientRect.bottom <= 0));
    observer.observe(target);
    return () => observer.disconnect();
  }, [panel]);
  if (!past || !snapshot?.run) return null;
  const { progress: p, run, status, system } = snapshot;
  const live = ws === "open" && snapshot.connected;
  const state = ws !== "open" ? tr("Offline") : !live && (status === "training" || status === "evaluating") ? tr("Disconnected") : tr(status);
  const gpu = system.gpus?.find((g) => g.training_ranks?.length)?.utilization ?? system.gpu_util;
  return <button className="training-strip" type="button" onClick={() => { onReturn(); window.scrollTo({ top: 0 }); }}
    title={tr("Return to current training")}>
    <strong className={live ? "reporting" : ""}>{state}</strong>
    <span className="strip-name">{run.run_name}</span>
    <span>Epoch {p.epoch}/{p.epochs}</span>
    <span className="strip-step">{formatInt(p.overall)} / {formatInt(p.total)}</span>
    <progress max={100} value={p.percent} />
    <b>{formatPercent(p.percent, 1)}</b>
    {live && gpu != null && <span className="strip-gpu">GPU {formatPercent(gpu, 0)}</span>}
    {live && <span className="strip-rate">{formatRate(p.rate)}</span>}
    {live && p.remaining != null && <span className="strip-remaining">{zh ? "剩余 " + formatDuration(p.remaining) : formatDuration(p.remaining) + " left"}</span>}
    <span aria-hidden="true">↑</span>
  </button>;
}
