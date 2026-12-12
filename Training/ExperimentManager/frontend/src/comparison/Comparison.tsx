import { useEffect, useMemo, useState } from "react";
import { fetchComparison, type ComparisonRun } from "../api/rest";
import { effectiveColor, findRun, iterRuns, keyOf, useUIStore } from "../state/uiStore";
import { ScatterPlot, type PlotPoint } from "./ScatterPlot";
import { BarPlot, type BarRun } from "./BarPlot";
import type { Grouping } from "./plotGeometry";
import { ParameterTable } from "./ParameterTable";
import { useMetric, type NumericAxis } from "./useMetric";
import type { Direction, Statistic } from "./analysis";
import "./comparison.css";

const measurementNames: Record<string, string> = {
  parameters: "Parameters",
  iterations_per_second: "Training throughput (it/s)",
  checkpoint_mib: "Model file size (MiB)",
  forward_macs: "Forward MACs",
  forward_flops: "Forward FLOPs",
};
const families = { measurements: "Measurement", metrics: "Metric", hparams: "Hyperparameter" };
type Family = keyof typeof families;

type Axis = NumericAxis | { family: "runs"; grouping: Grouping };
type Fields = Record<Family, string[]>;

const statistics: Record<Statistic, string> = {
  last: "Last", lowest: "Lowest", highest: "Highest", step: "At step",
  common: "Latest common step", mean: "Mean of last N", auc: "Area under curve",
};

function axisTitle(axis: NumericAxis) {
  if (axis.family === "measurements") return measurementNames[axis.field];
  if (axis.family === "metrics" && axis.field) {
    const label = axis.reduction === "step" ? `Step ${axis.argument}` :
      axis.reduction === "mean" ? `Mean of last ${axis.argument}` : statistics[axis.reduction];
    return `${axis.field} · ${label}`;
  }
  return axis.field;
}

function AxisPicker({ name, axis, fields, runsDisabled, note, onChange }: {
  name: string; axis: Axis; fields: Fields; note: string; runsDisabled: boolean; onChange: (axis: Axis) => void;
}) {
  return <fieldset className="axis-picker">
    <legend>{name} axis</legend>
    <select aria-label={`${name} source`} value={axis.family} onChange={(event) => {
      const family = event.target.value as Axis["family"];
      if (family === "runs") {
        if (!runsDisabled) onChange({ family, grouping: "none" });
        return;
      }
      onChange({ family, field: fields[family][0] ?? "", reduction: "last" });
    }}>
      {Object.entries(families).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      <option value="runs" disabled={runsDisabled}>Runs</option>
    </select>
    {axis.family === "runs" ? <select aria-label={`${name} grouping`} value={axis.grouping}
      onChange={(event) => onChange({ ...axis, grouping: event.target.value as Grouping })}>
      <option value="none">No Group</option>
      <option value="model">Group by model</option>
    </select> : <select aria-label={`${name} field`} value={axis.field} disabled={!fields[axis.family].length}
      onChange={(event) => onChange({ ...axis, field: event.target.value })}>
      {!fields[axis.family].length && <option value="">No recorded fields</option>}
      {fields[axis.family].map((key) => <option key={key} value={key}>
        {axis.family === "measurements" ? measurementNames[key] : key}
      </option>)}
    </select>}
    {axis.family === "metrics" && <select aria-label={`${name} statistic`} value={axis.reduction}
      onChange={(event) => {
        const reduction = event.target.value as Statistic;
        onChange({ ...axis, reduction, argument: reduction === "mean" ? "10" : reduction === "step" ? "0" : undefined });
      }}>
      {Object.entries(statistics).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
    </select>}
    {axis.family === "metrics" && (axis.reduction === "mean" || axis.reduction === "step") &&
      <label>{axis.reduction === "step" ? "Step" : "N"} <input type="number" min={axis.reduction === "step" ? 0 : 1}
        aria-label={`${name} ${axis.reduction === "step" ? "step" : "count"}`}
        value={axis.argument} onChange={(event) => onChange({ ...axis, argument: event.target.value })} /></label>}
    {note && <small>{note}</small>}
  </fieldset>;
}

function defaultAxis(family: Family, field: string): NumericAxis {
  return { family, field, reduction: "last" };
}

export function Comparison({ highlighted, onPick, onClear }: {
  highlighted: string | null; onPick: (key: string) => void; onClear: () => void;
}) {
  const tree = useUIStore((s) => s.tree);
  const checked = useUIStore((s) => s.checkedKeys);
  const [showFrontier, setShowFrontier] = useState(false);
  const [xGoal, setXGoal] = useState<Direction>("min");
  const [yGoal, setYGoal] = useState<Direction>("min");
  const [checkedOnly, setCheckedOnly] = useState(false);
  const [rows, setRows] = useState<ComparisonRun[]>([]);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const refresh = useUIStore(s => s.refreshTick);
  const setRefresh = useUIStore(s => s.bumpRefresh);
  const [chosenX, setX] = useState<Axis | null>(null);
  const [chosenY, setY] = useState<Axis | null>(null);
  // Reload on run creation, completion, or profile arrival. Frequent status/color updates need no rescan.
  const membership = useMemo(() => tree && JSON.stringify(iterRuns(tree).map((r) => [keyOf(r), r.created_at, r.closed_at, r.profile_revision, r.has_profile])), [tree]);
  useEffect(() => {
    if (membership === null) return;
    const controller = new AbortController();
    setBusy(true);
    setError("");
    fetchComparison(controller.signal).then((data) => {
      if (!controller.signal.aborted) setRows(data);
    }).catch((reason) => {
      if (!controller.signal.aborted) setError(String(reason));
    }).finally(() => {
      if (!controller.signal.aborted) setBusy(false);
    });
    return () => controller.abort();
  }, [membership, refresh]);

  const fields = useMemo(() => {
    const keys = (family: Family) => Array.from(new Set(rows.flatMap((r) => Object.keys(r[family])))).sort();
    return { measurements: Object.keys(measurementNames), metrics: keys("metrics"), hparams: keys("hparams") };
  }, [rows]);
  const available = fields.measurements.map((field) => ({
    field, count: rows.filter((r) => Number.isFinite(r.measurements[field])).length,
  })).filter(({ count }) => count > 0).sort((a, b) => b.count - a.count).map(({ field }) => field);
  const metric = fields.metrics.includes("Eval/Main") ? "Eval/Main" : fields.metrics[0];
  const numericSetting = defaultAxis("hparams", fields.hparams[0] ?? "");
  const x = chosenX ?? (available.length ? defaultAxis("measurements", available[0]) :
    fields.hparams.length ? numericSetting : defaultAxis("metrics", fields.metrics[0] ?? ""));
  const y = chosenY ?? (metric ? defaultAxis("metrics", metric) :
    fields.hparams.length ? numericSetting : defaultAxis("measurements", available[1] ?? available[0] ?? "checkpoint_mib"));
  // Status heartbeats may replace the checked Set without changing its membership.
  const filter = checkedOnly ? JSON.stringify([...checked]) : "";
  const runs = useMemo(() => {
    if (!filter) return rows;
    const keys = new Set<string>(JSON.parse(filter));
    return rows.filter((row) => keys.has(keyOf(row)));
  }, [filter, rows]);
  const xMetric = useMetric(x.family === "runs" ? null : x, runs);
  const yMetric = useMetric(y.family === "runs" ? null : y, runs);
  const pending = xMetric.pending || yMetric.pending;
  const points: PlotPoint[] = [];
  const bars: BarRun[] = [];
  for (const row of runs) {
    const key = keyOf(row);
    const node = findRun(tree, key);
    if (!node) continue;
    const run = { key, name: row.run_name, path: node.path, color: effectiveColor(node) };
    const vx = xMetric.values.get(key), vy = yMetric.values.get(key);
    if (vx != null && vy != null) points.push({ ...run, x: vx, y: vy });
    else if (x.family === "runs" && vy != null) bars.push({ ...run, model: row.model, value: vy });
    else if (y.family === "runs" && vx != null) bars.push({ ...run, model: row.model, value: vx });
  }
  const plotted = points.length + bars.length;
  const missing = runs.length - plotted;
  const plotActions = { selected: highlighted, onPick, onClear };
  const empty = error || (busy || pending ? "Loading comparison…" : !rows.length ? "No runs to compare." :
    !runs.length ? "Check runs in the tree to compare them." :
    x.family === "runs" || y.family === "runs" ? "No runs have a value for the selected field." : "No runs have values for both axes.");

  return <main className="comparison-panel">
    <header className="comparison-toolbar">
      <div><h1>Run comparison</h1>
        <div className="comparison-count" role="status">{busy || pending ? "Reading saved runs…" :
          `${plotted} of ${runs.length} runs plotted${missing ? ` · ${missing} missing axis values` : ""}`}</div>
      </div>
      <div className="comparison-actions">
        <select aria-label="Runs to compare" value={checkedOnly ? "checked" : "all"}
          onChange={(e) => setCheckedOnly(e.target.value === "checked")}>
          <option value="all">All runs</option><option value="checked">Checked runs</option>
        </select>
        <button className="curve-btn" onClick={() => setRefresh()} disabled={busy}>↻ Refresh</button>
      </div>
    </header>
    <div className="comparison-axes">
      <AxisPicker name="X" fields={fields} axis={x} note={xMetric.note} runsDisabled={y.family === "runs"} onChange={setX} />
      <AxisPicker name="Y" fields={fields} axis={y} note={yMetric.note} runsDisabled={x.family === "runs"} onChange={setY} />
    </div>
    {x.family !== "runs" && y.family !== "runs" && <div className="frontier-controls">
      <label><input type="checkbox" role="switch" checked={showFrontier} onChange={(e) => setShowFrontier(e.target.checked)} /> Pareto frontier</label>
      {showFrontier && <>
        <label>X <select aria-label="X objective" value={xGoal} onChange={(e) => setXGoal(e.target.value as Direction)}>
          <option value="min">Minimize</option><option value="max">Maximize</option>
        </select></label>
        <label>Y <select aria-label="Y objective" value={yGoal} onChange={(e) => setYGoal(e.target.value as Direction)}>
          <option value="min">Minimize</option><option value="max">Maximize</option>
        </select></label>
        <span>Shaded area is dominated</span>
      </>}
    </div>}
    {error || !plotted ? <div className="comparison-empty">{empty}</div> :
      x.family !== "runs" && y.family !== "runs" ?
        <ScatterPlot points={points} xTitle={axisTitle(x)} yTitle={axisTitle(y)}
          objectives={showFrontier ? { x: xGoal, y: yGoal } : null} {...plotActions} /> :
      x.family === "runs" && y.family !== "runs" ?
        <BarPlot runs={bars} grouping={x.grouping} horizontal={false} title={axisTitle(y)} {...plotActions} /> :
      y.family === "runs" && x.family !== "runs" &&
        <BarPlot runs={bars} grouping={y.grouping} horizontal title={axisTitle(x)} {...plotActions} />}
    <ParameterTable runs={runs} onPick={onPick} />
  </main>;
}
