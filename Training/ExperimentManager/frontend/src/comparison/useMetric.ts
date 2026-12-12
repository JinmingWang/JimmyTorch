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
    let note = axis?.family === "metrics" ? "Computed from retained samples." : "";
    if (!axis || pending) return { values, pending, note };
    const traces = history?.request === request ? history.traces : undefined;
    const failed = traces ? history?.failed : 0;
    let arg = axis.argument ? Number(axis.argument) : undefined;
    if (stat === "common" && traces) {
      arg = failed ? undefined : latestCommon([...traces.values()]);
      note = arg == null ? "No exact shared retained step." : `Step ${arg.toLocaleString()} retained by ${traces.size} runs with this metric.`;
    } else if (stat === "step" || stat === "mean") {
      if (arg == null || !Number.isSafeInteger(arg) || arg < (stat === "mean" ? 1 : 0)) {
        return { values, pending, note: stat === "step" ? "Enter a nonnegative integer step." : "Enter a positive integer count." };
      }
      note = stat === "step" ? "Exact retained step only." : "Requires at least N retained steps.";
    } else if (stat === "auc") {
      const intervals = runs.flatMap(run => {
        const steps = Array.from(traces?.get(keyOf(run))?.keys() ?? []);
        return steps.length > 1 ? [`${run.model}/${run.run_name} [${steps[0]}, ${steps.at(-1)}]`] : [];
      });
      note = "Trapezoids over retained steps. " + intervals.join(" · ");
    }
    if (failed) note += ` ${failed} histories unavailable. Try Refresh.`;
    for (const run of runs) {
      const key = keyOf(run);
      const trace = traces?.get(key);
      const value = axis.family !== "metrics" ? run[axis.family][axis.field]
        : stat === "last" || stat === "lowest" || stat === "highest" ? run.metrics[field]?.[stat]
        : trace && measure(trace, stat, arg);
      if (value != null && Number.isFinite(value)) values.set(key, value);
    }
    return { values, pending, note };
  }, [axis, field, history, request, runs, stat]);
}
