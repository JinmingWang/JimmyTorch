import { useLanguage } from "../language";
import type { ReactNode } from "react";
import { Sparkline } from "./Sparkline";
import type { Sample } from "../state/telemetry";
import type { GpuStats, NodeStats, Progress, SystemStats } from "../api/types";
import { formatBytes, formatDuration, formatPercent, formatRate } from "../utils/format";

interface Props {
  progress: Progress;
  system: SystemStats;
  nodes?: NodeStats[];
  samples?: Sample[];
  children?: ReactNode;
}

export function MetricCards({ progress, system, nodes, samples, children }: Props) {
  const { tr } = useLanguage();
  const cards = [
    { title: tr("Throughput"), value: formatRate(progress.rate), accent: "lime", metric: "rate", format: formatRate },
    {
      title: nodes?.length ? tr("Primary CPU Memory") : tr("CPU Memory"),
      value: system.cpu_mem_bytes != null && system.cpu_mem_total != null
        ? `${formatBytes(system.cpu_mem_bytes)} / ${formatBytes(system.cpu_mem_total)}`
        : system.cpu_mem_bytes != null ? formatBytes(system.cpu_mem_bytes) : "—",
      accent: "cyan", metric: "cpu", format: formatBytes,
    },
  ];

  return (
    <div className="resource-metrics">
      <div className="metric-grid">
        <div className="metric-card time-card accent-yellow">
          <div>
            <div className="metric-title">{tr("Elapsed")}</div>
            <div className="metric-value">{formatDuration(progress.elapsed)}</div>
          </div>
          <div>
            <div className="metric-title">{tr("Remaining")}</div>
            <div className="metric-value">{formatDuration(progress.remaining)}</div>
          </div>
        </div>
        {cards.map((card) => (
          <div key={card.metric} className={`metric-card accent-${card.accent}`}>
            <div className="metric-title">{card.title}</div>
            <div className="metric-value">{card.value}</div>
            <Sparkline samples={samples} metric={card.metric} format={card.format} />
          </div>
        ))}
        {children}
      </div>
      {nodes?.length ? <div className="node-resources">
        {nodes.map((node) => <section className="node-card" key={node.node_id}>
          <div className="node-heading"><h3>{tr("Machine")} {node.node_id} · {node.hostname}</h3>
            <span className={node.connected ? "" : "node-stale"}>{node.connected ? tr("Reporting") : node.received_at == null ? tr("Telemetry unavailable") : tr("Telemetry inactive / stale")}</span></div>
          <p>{tr("Training ranks")} {node.ranks.join(", ")} {tr("· CPU memory")} {node.system.cpu_mem_bytes != null && node.system.cpu_mem_total != null
            ? `${formatBytes(node.system.cpu_mem_bytes)} / ${formatBytes(node.system.cpu_mem_total)}` : "—"}</p>
          <Sparkline samples={samples} metric={node.node_id + "/cpu"} format={formatBytes} />
          <GpuCards system={node.system} samples={samples} prefix={node.node_id + "/"} />
        </section>)}
      </div> : <GpuCards system={system} samples={samples} />}

    </div>
  );
}

function GpuCards({ system, samples, prefix = "" }: { system: SystemStats; samples?: Sample[]; prefix?: string }) {
  const { tr } = useLanguage();
  let gpus: GpuStats[] | null = system.gpus ?? null;
  if (system.gpus === undefined && [system.gpu_util, system.gpu_mem_used, system.gpu_mem_total].some((value) => value != null)) {
    gpus = [{ id: "legacy", index: 0, name: null, utilization: system.gpu_util ?? null,
      memory_used: system.gpu_mem_used ?? null, memory_total: system.gpu_mem_total ?? null,
      training_ranks: null }];
  }

  return (
      <section className="gpu-section" aria-label={tr("GPU resources")}>
        <div className="gpu-section-heading"><h3>GPUs {gpus != null ? `(${gpus.length})` : ""}</h3><span>{tr("Device-wide usage")}</span></div>
        {gpus === null ? <p className="gpu-empty">{tr("GPU telemetry unavailable")}</p>
          : gpus.length === 0 ? <p className="gpu-empty">{tr("No GPUs detected")}</p>
          : <div className="gpu-grid">{[...gpus].sort((left, right) => left.index - right.index).map((gpu) => {
            const memory_percent = gpu.memory_used != null && gpu.memory_total != null && gpu.memory_total > 0
              ? gpu.memory_used / gpu.memory_total * 100 : null;
            const assignment = gpu.training_ranks == null ? tr("Assignment unknown")
              : gpu.training_ranks.length ? `${tr("Training")} · rank${gpu.training_ranks.length > 1 ? "s" : ""} ${gpu.training_ranks.join(", ")}` : tr("Not assigned to this run");
            return <article className="gpu-card" key={gpu.id}>
              <div className="gpu-card-heading"><strong>GPU {gpu.index}</strong><span className={`gpu-assignment${gpu.training_ranks?.length ? " is-training" : ""}`}>{assignment}</span></div>
              <div className="gpu-name">{gpu.name ?? tr("Device name unavailable")}</div>
              <div className="gpu-reading"><span>{tr("Utilization")}</span><strong>{gpu.utilization != null ? formatPercent(gpu.utilization, 0) : "—"}</strong></div>
              <progress aria-label={`GPU ${gpu.index} ${tr("utilization")}`} max={100} value={Math.min(100, Math.max(0, gpu.utilization ?? 0))} className={gpu.utilization == null ? "is-unavailable" : ""} />
              <Sparkline samples={samples} metric={prefix + gpu.index + "/util"} maximum={100} format={(n) => formatPercent(n, 1)} />
              <div className="gpu-reading"><span>{tr("Memory")}</span><strong>{gpu.memory_used != null && gpu.memory_total != null ? `${formatBytes(gpu.memory_used)} / ${formatBytes(gpu.memory_total)}` : "—"}</strong></div>
              <progress aria-label={`GPU ${gpu.index} ${tr("memory")}`} max={100} value={Math.min(100, Math.max(0, memory_percent ?? 0))} className={memory_percent == null ? "is-unavailable" : ""} />
              <Sparkline samples={samples} metric={prefix + gpu.index + "/mem"} format={formatBytes} />
            </article>;
          })}</div>}
      </section>
  );
}
