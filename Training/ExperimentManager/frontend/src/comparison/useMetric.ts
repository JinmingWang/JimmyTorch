import { useLanguage } from "../language";
import { historyFor } from "../state/runData";
import { useEffect, useMemo, useState } from "react";
import type { ComparisonRun } from "../api/rest";
import { keyOf } from "../state/uiStore";
import { latestCommon, makeTrace, measure, type Statistic, type Trace } from "./analysis";

export type NumericAxis = {
  family: "measurements" | "metrics" | "hparams";
  field: string;
  reduction: Statistic;
  argument?: string;
};

type History = { request: object; traces: Map<string, Trace>; failed: number };

export function useMetric(axis: NumericAxis | null, runs: ComparisonRun[]) {
  const { tr, zh } = useLanguage();
  const field = axis?.family === "metrics" ? axis.field : "";
  const stat = axis?.reduction ?? "last";
  const needsHistory = !!field && !["last", "lowest", "highest"].includes(stat);
  // Changing N or a requested step should reuse the same retained samples.
  const request = useMemo(() => needsHistory ? { field, runs } : null, [needsHistory, field, runs]);
  const [history, setHistory] = useState<History | null>(null);
  useEffect(() => {
    if (!request) { setHistory(null); return; }
    const controller = new AbortController();
    const traces = new Map<string, Trace>();
    let failed = 0;
    const eligible = request.runs.filter((r) => r.metrics[request.field]);
    Promise.all(eligible.map(async (run) => {
      try {
        const data = await historyFor(run, request.field);
        traces.set(keyOf(run), makeTrace(data.points));
      } catch { failed++; }
    })).then(() => {
      if (!controller.signal.aborted) setHistory({ request, traces, failed });
    });
    return () => controller.abort();
  }, [request]);

  return useMemo(() => {
    const values = new Map<string, number>();
    const pending = !!request && history?.request !== request;
    let note = axis?.family === "metrics" ? tr("Computed from retained samples.") : "";
    if (!axis || pending) return { values, pending, note };
    const traces = history?.request === request ? history.traces : undefined;
    const failed = traces ? history?.failed : 0;
    let arg = axis.argument ? Number(axis.argument) : undefined;
    if (stat === "common" && traces) {
      arg = failed ? undefined : latestCommon([...traces.values()]);
      note = arg == null ? tr("No exact shared retained step.") : zh ? `${traces.size} 次运行都保留了第 ${arg.toLocaleString()} 步的该指标。` : `Step ${arg.toLocaleString()} retained by ${traces.size} runs with this metric.`;
    } else if (stat === "step" || stat === "mean") {
      if (arg == null || !Number.isSafeInteger(arg) || arg < (stat === "mean" ? 1 : 0)) {
        return { values, pending, note: stat === "step" ? tr("Enter a nonnegative integer step.") : tr("Enter a positive integer count.") };
      }
      note = stat === "step" ? tr("Exact retained step only.") : tr("Requires at least N retained steps.");
    } else if (stat === "auc") {
      const intervals = runs.flatMap(run => {
        const steps = Array.from(traces?.get(keyOf(run))?.keys() ?? []);
        return steps.length > 1 ? [`${run.model}/${run.run_name} [${steps[0]}, ${steps.at(-1)}]`] : [];
      });
      note = tr("Trapezoids over retained steps. ") + intervals.join(" · ");
    }
    if (failed) note += zh ? ` ${failed} 份历史记录不可用，请尝试刷新。` : ` ${failed} histories unavailable. Try Refresh.`;
    for (const run of runs) {
      const key = keyOf(run);
      const trace = traces?.get(key);
      const value = axis.family !== "metrics" ? run[axis.family][axis.field]
        : stat === "last" || stat === "lowest" || stat === "highest" ? run.metrics[field]?.[stat]
        : trace && measure(trace, stat, arg);
      if (value != null && Number.isFinite(value)) values.set(key, value);
    }
    return { values, pending, note };
  }, [axis, field, history, request, runs, stat, tr, zh]);
}
