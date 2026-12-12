import { useEffect, useMemo, useState } from "react";
import { fetchComparison, type ComparisonRun, type Reduction } from "../api/rest";
import { effectiveColor, findRun, iterRuns, keyOf, useUIStore } from "../state/uiStore";
import { ScatterPlot, type PlotPoint } from "./ScatterPlot";
import { BarPlot, type BarRun } from "./BarPlot";
import type { Grouping } from "./plotGeometry";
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
type NumericAxis = { family: Family; field: string; reduction: Reduction };
type Axis = NumericAxis | { family: "runs"; grouping: Grouping };
type Fields = Record<Family, string[]>;

type Chart =
  | { kind: "scatter"; x: NumericAxis; y: NumericAxis; points: PlotPoint[] }
  | { kind: "bars"; numeric: NumericAxis; grouping: Grouping; horizontal: boolean; runs: BarRun[] };

function createChart(x: Axis, y: Axis): Chart {
  if (x.family === "runs") {
    if (y.family === "runs") throw new Error("Runs requires a numeric axis.");
    return { kind: "bars", numeric: y, grouping: x.grouping, horizontal: false, runs: [] };
  }
  if (y.family === "runs") return { kind: "bars", numeric: x, grouping: y.grouping, horizontal: true, runs: [] };
  return { kind: "scatter", x, y, points: [] };
}

function axisTitle(axis: NumericAxis) {
  if (axis.family === "measurements") return measurementNames[axis.field];
  if (axis.family === "metrics" && axis.field) return `${axis.field} · ${axis.reduction}`;
  return axis.field;
}

function axisValue(run: ComparisonRun, axis: NumericAxis) {
  if (axis.family === "metrics") return run.metrics[axis.field]?.[axis.reduction];
  return run[axis.family][axis.field];
}

function AxisPicker({ name, axis, fields, runsDisabled, onChange }: {
  name: string; axis: Axis; fields: Fields; runsDisabled: boolean; onChange: (axis: Axis) => void;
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
      onChange={(event) => onChange({ ...axis, reduction: event.target.value as Reduction })}>
      <option value="last">Last</option><option value="lowest">Lowest</option><option value="highest">Highest</option>
    </select>}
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
  const [checkedOnly, setCheckedOnly] = useState(false);
  const [rows, setRows] = useState<ComparisonRun[]>([]);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [chosenX, setX] = useState<Axis | null>(null);
  const [chosenY, setY] = useState<Axis | null>(null);
  // Reload on run creation, completion, or profile arrival. Frequent status/color updates need no rescan.
  const membership = useMemo(() => tree && JSON.stringify(iterRuns(tree).map((r) => [keyOf(r), r.closed_at, r.has_profile])), [tree]);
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
  const runs = checkedOnly ? rows.filter((row) => checked.has(keyOf(row))) : rows;
  const chart = createChart(x, y);
  for (const row of runs) {
    const key = keyOf(row);
    const node = findRun(tree, key);
    if (!node) continue;
    const run = { key, name: row.run_name, path: node.path, color: effectiveColor(node) };
    if (chart.kind === "scatter") {
      const vx = axisValue(row, chart.x), vy = axisValue(row, chart.y);
      if (Number.isFinite(vx) && Number.isFinite(vy)) chart.points.push({ ...run, x: vx, y: vy });
    } else {
      const value = axisValue(row, chart.numeric);
      if (Number.isFinite(value)) chart.runs.push({ ...run, model: row.model, value });
    }
  }
  const plotted = chart.kind === "scatter" ? chart.points.length : chart.runs.length;
  const missing = runs.length - plotted;
  const plotActions = { selected: highlighted, onPick, onClear };
  const empty = error || (busy ? "Loading comparison…" : !rows.length ? "No runs to compare." :
    !runs.length ? "Check runs in the tree to compare them." :
    chart.kind === "bars" ? "No runs have a value for the selected field." : "No runs have values for both axes.");

  return <main className="comparison-panel">
    <header className="comparison-toolbar">
      <div><h1>Run comparison</h1>
        <div className="comparison-count" role="status">{busy ? "Reading saved runs…" :
          `${plotted} of ${runs.length} runs plotted${missing ? ` · ${missing} missing axis values` : ""}`}</div>
      </div>
      <div className="comparison-actions">
        <select aria-label="Runs to compare" value={checkedOnly ? "checked" : "all"}
          onChange={(e) => setCheckedOnly(e.target.value === "checked")}>
          <option value="all">All runs</option><option value="checked">Checked runs</option>
        </select>
        <button className="curve-btn" onClick={() => setRefresh((n) => n + 1)} disabled={busy}>↻ Refresh</button>
      </div>
    </header>
    <div className="comparison-axes">
      <AxisPicker name="X" fields={fields} axis={x} runsDisabled={y.family === "runs"} onChange={setX} />
      <AxisPicker name="Y" fields={fields} axis={y} runsDisabled={x.family === "runs"} onChange={setY} />
    </div>
    {error || !plotted ? <div className="comparison-empty">{empty}</div> :
      chart.kind === "scatter" ?
        <ScatterPlot points={chart.points} xTitle={axisTitle(chart.x)} yTitle={axisTitle(chart.y)} {...plotActions} /> :
        <BarPlot runs={chart.runs} grouping={chart.grouping} horizontal={chart.horizontal}
          title={axisTitle(chart.numeric)} {...plotActions} />}
  </main>;
}
