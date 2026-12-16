import { useLanguage } from "../language";
import { HISTORY_SECONDS, type Sample } from "../state/telemetry";

export function Sparkline({ samples, metric, format, maximum }: {
  samples?: Sample[]; metric: string; format: (n: number) => string; maximum?: number;
}) {
  const { tr, zh } = useLanguage();
  if (!samples?.length) return null;
  const points = samples.filter((s) => s.values[metric] != null);
  if (!points.length) return null;
  const data = points.map((s) => s.values[metric]);
  const mean = data.reduce((a, b) => a + b, 0) / data.length;
  // Give tiny fluctuations around a stable reading a minimum 5% vertical scale.
  const low = Math.min(...data), high = Math.max(...data);
  const padding = Math.max(0, high * .05 - (high - low)) / 2;
  const min = maximum ? 0 : low - padding;
  const max = maximum || high + padding;
  const start = samples[0].time;
  const seconds = samples[samples.length - 1].time - start;
  const label = `${tr("Mean")} ${format(mean)} · ${seconds < 60 ? seconds + "s" : (seconds / 60).toFixed(1) + " min"}`;
  let path = "";
  let lastTime: number | undefined;
  for (const sample of samples) {
    const v = sample.values[metric];
    if (v == null) { lastTime = undefined; continue; }
    const x = (sample.time - start) / Math.max(1, seconds) * 200;
    const y = max === min ? 13 : 24 - 22 * Math.min(1, Math.max(0, (v - min) / (max - min)));
    const gap = lastTime === undefined || sample.time - lastTime > 15;
    path += gap ? `M${x},${y}h.1` : `L${x},${y}`;
    lastTime = sample.time;
  }
  return <div className="history-line" title={zh ? `本页最多保留 ${HISTORY_SECONDS / 60} 分钟 · ${points.length} 条读数` : `Up to ${HISTORY_SECONDS / 60} minutes in this tab · ${points.length} readings`}>
    <svg viewBox="0 0 200 26" preserveAspectRatio="none" aria-hidden="true">
      <path d={path} fill="none" stroke="currentColor" strokeWidth="1.7" vectorEffect="non-scaling-stroke" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
    <span>{points.length === 1 ? tr("Collecting history…") : label}</span>
  </div>;
}
