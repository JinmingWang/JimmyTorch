import type { LiveSnapshot, SystemStats } from "../api/types";

export type Sample = { time: number; values: Record<string, number> };
export type History = { run: string; samples: Sample[] };
export const HISTORY_SECONDS = 300;

// Keep only numeric readings, at most one per second. Missing/stale values leave gaps.
export function appendSample(history: History | undefined, snapshot: LiveSnapshot): History {
  const id = snapshot.run;
  const run = JSON.stringify([id?.id, id?.dataset, id?.model, id?.run_name]);
  const time = Math.floor(snapshot.server_time);
  const values: Record<string, number> = {};
  const add = (key: string, value?: number | null) => {
    if (value != null && Number.isFinite(value)) values[key] = value;
  };
  function record(system: SystemStats, prefix: string) {
    add(prefix + "cpu", system.cpu_mem_bytes);
    if (system.gpus) {
      for (const gpu of system.gpus) {
        add(prefix + gpu.index + "/util", gpu.utilization);
        add(prefix + gpu.index + "/mem", gpu.memory_used);
      }
    } else {
      add(prefix + "0/util", system.gpu_util);
      add(prefix + "0/mem", system.gpu_mem_used);
    }
  }
  if (snapshot.connected && (snapshot.status === "training" || snapshot.status === "evaluating")) {
    add("rate", snapshot.progress.rate);
    add("lr", snapshot.learning_rate?.applied);
    record(snapshot.system, "");
    for (const node of snapshot.nodes ?? []) {
      if (node.connected) record(node.system, node.node_id + "/");
    }
  }
  const samples = history?.run === run
    ? history.samples.filter((s) => s.time < time && time - s.time < HISTORY_SECONDS) : [];
  samples.push({ time, values });
  return { run, samples };
}
