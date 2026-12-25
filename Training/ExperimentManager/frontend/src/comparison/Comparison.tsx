import { useLanguage, type Message } from "../language";
import { useEffect, useMemo, useState } from "react";
import { fetchComparison, type ComparisonRun } from "../api/rest";
import { findRun, iterRuns, keyOf, useUIStore } from "../state/uiStore";
import { selectRunStyles } from "../state/runMarkers";
import { ScatterPlot, type PlotPoint } from "./ScatterPlot";
import { BarPlot, type BarRun } from "./BarPlot";
import type { Grouping } from "./plotGeometry";
import { ParameterTable } from "./ParameterTable";
import { useMetric, type NumericAxis } from "./useMetric";
import type { Direction, Statistic } from "./analysis";
import "./comparison.css";

const measurementNames: Record<string, Message> = {
  parameters: "Parameters",
  iterations_per_second: "Training throughput (it/s)",
  checkpoint_mib: "Model file size (MiB)",
  forward_macs: "Forward MACs",
  forward_flops: "Forward FLOPs",
};
const families = { measurements: "Measurement", metrics: "Metric", hparams: "Hyperparameter" } as const;
type Family = keyof typeof families;

type Axis = NumericAxis | { family: "runs"; grouping: Grouping };
type Fields = Record<Family, string[]>;

const statistics: Record<Statistic, Message> = {
  last: "Last", lowest: "Lowest", highest: "Highest", step: "At step",
  common: "Latest common step", mean: "Mean of last N", auc: "Area under curve",
};

function axisTitle(axis: NumericAxis, tr: (text: Message) => string, zh: boolean) {
  if (axis.family === "measurements") return tr(measurementNames[axis.field]);
  if (axis.family === "metrics" && axis.field) {
    const label = axis.reduction === "step" ? `${tr("Step")} ${axis.argument}` :
      axis.reduction === "mean" ? (zh ? `最近 ${axis.argument} 步均值` : `Mean of last ${axis.argument}`) : tr(statistics[axis.reduction]);
    return `${axis.field} · ${label}`;
  }
  return axis.field;
}

function AxisPicker({ name, axis, fields, runsDisabled, note, onChange, goal, onGoalChange }: {
  name: "X" | "Y"; axis: Axis; fields: Fields; note: string; runsDisabled: boolean; onChange: (axis: Axis) => void;
  goal: Direction | null; onGoalChange: (goal: Direction) => void;
}) {
  const { tr, zh } = useLanguage();
  return <fieldset className={`axis-picker axis-${name.toLowerCase()}`}>
    <legend>{name} {tr("axis")}</legend>
    <select aria-label={zh ? `${name} 轴来源` : `${name} source`} value={axis.family} onChange={(event) => {
      const family = event.target.value as Axis["family"];
      if (family === "runs") {
        if (!runsDisabled) onChange({ family, grouping: "none" });
        return;
      }
      onChange({ family, field: fields[family][0] ?? "", reduction: "last" });
    }}>
      {Object.entries(families).map(([key, label]) => <option key={key} value={key}>{tr(label)}</option>)}
      <option value="runs" disabled={runsDisabled}>{tr("Runs")}</option>
    </select>
    {axis.family === "runs" ? <select aria-label={zh ? `${name} 轴分组` : `${name} grouping`} value={axis.grouping}
      onChange={(event) => onChange({ ...axis, grouping: event.target.value as Grouping })}>
      <option value="none">{tr("No Group")}</option>
      <option value="model">{tr("Group by model")}</option>
    </select> : <select aria-label={zh ? `${name} 轴字段` : `${name} field`} title={axisTitle(axis, tr, zh)}
      value={axis.field} disabled={!fields[axis.family].length}
      onChange={(event) => onChange({ ...axis, field: event.target.value })}>
      {!fields[axis.family].length && <option value="">{tr("No recorded fields")}</option>}
      {fields[axis.family].map((key) => <option key={key} value={key}>
        {axis.family === "measurements" ? tr(measurementNames[key]) : key}
      </option>)}
    </select>}
    {axis.family === "metrics" && <select aria-label={zh ? `${name} 轴统计量` : `${name} statistic`} value={axis.reduction}
      onChange={(event) => {
        const reduction = event.target.value as Statistic;
        onChange({ ...axis, reduction, argument: reduction === "mean" ? "10" : reduction === "step" ? "0" : undefined });
      }}>
      {Object.entries(statistics).map(([key, label]) => <option key={key} value={key}>{tr(label)}</option>)}
    </select>}
    {axis.family === "metrics" && (axis.reduction === "mean" || axis.reduction === "step") &&
      <label>{axis.reduction === "step" ? tr("Step") : "N"} <input type="number" min={axis.reduction === "step" ? 0 : 1}
        aria-label={zh ? `${name} 轴${axis.reduction === "step" ? "步数" : "数量"}` : `${name} ${axis.reduction === "step" ? "step" : "count"}`}
        value={axis.argument} onChange={(event) => onChange({ ...axis, argument: event.target.value })} /></label>}
    {goal && <select aria-label={tr(name === "X" ? "X objective" : "Y objective")} value={goal}
      onChange={e => onGoalChange(e.target.value as Direction)}>
      <option value="min">{tr("Minimize")}</option><option value="max">{tr("Maximize")}</option>
    </select>}
    {note && <small>{note}</small>}
  </fieldset>;
}

function defaultAxis(family: Family, field: string): NumericAxis {
  return { family, field, reduction: "last" };
}

export function Comparison({ highlighted, onPick, onClear }: {
  highlighted: string | null; onPick: (key: string) => void; onClear: () => void;
}) {
  const { tr, zh } = useLanguage();
  const tree = useUIStore((s) => s.tree);
  const styles = useUIStore(selectRunStyles);
  const checked = useUIStore((s) => s.checkedKeys);
  const [showFrontier, setShowFrontier] = useState(false);
  const [xGoal, setXGoal] = useState<Direction>("min");
  const [yGoal, setYGoal] = useState<Direction>("min");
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
  const runs = useMemo(() => rows.filter(row => checked.has(keyOf(row))), [rows, checked]);
  const xMetric = useMetric(x.family === "runs" ? null : x, runs);
  const yMetric = useMetric(y.family === "runs" ? null : y, runs);
  const pending = xMetric.pending || yMetric.pending;
  const points: PlotPoint[] = [];
  const bars: BarRun[] = [];
  for (const row of runs) {
    const key = keyOf(row);
    const node = findRun(tree, key);
    const style = styles.get(key);
    if (!node || !style) continue;
    const run = { key, name: row.run_name, path: node.path, ...style };
    const vx = xMetric.values.get(key), vy = yMetric.values.get(key);
    if (vx != null && vy != null) points.push({ ...run, x: vx, y: vy });
    else if (x.family === "runs" && vy != null) bars.push({ ...run, model: row.model, value: vy });
    else if (y.family === "runs" && vx != null) bars.push({ ...run, model: row.model, value: vx });
  }
  const plotted = points.length + bars.length;
  const scatter = x.family !== "runs" && y.family !== "runs";
  const objectives = scatter && showFrontier ? { x: xGoal, y: yGoal } : null;
  const missing = runs.length - plotted;
  const plotActions = { selected: highlighted, onPick, onClear };
  const empty = error || (busy || pending ? tr("Loading comparison…") : !rows.length ? tr("No runs to compare.") :
    !runs.length ? tr("Check runs in the tree to compare them.") :
    x.family === "runs" || y.family === "runs" ? tr("No runs have a value for the selected field.") : tr("No runs have values for both axes."));

  return <main className="comparison-panel">
    <header className="comparison-toolbar">
      <div><h1>{tr("Run comparison")}</h1>
        <div className="comparison-count" role="status">{busy || pending ? tr("Reading saved runs…") :
          zh ? `已绘制 ${plotted}/${runs.length} 次运行${missing ? ` · ${missing} 次缺少坐标值` : ""}` :
          `${plotted} of ${runs.length} runs plotted${missing ? ` · ${missing} missing axis values` : ""}`}</div>
      </div>
      {scatter && <div className="frontier-controls">
        <label><input type="checkbox" role="switch" checked={showFrontier} onChange={e => setShowFrontier(e.target.checked)} /> {tr("Pareto frontier")}</label>
        {showFrontier && <span>{tr("Shaded area is dominated")}</span>}
      </div>}
      <button className="curve-btn" onClick={setRefresh} disabled={busy}>{tr("↻ Refresh")}</button>
    </header>
    <div className="comparison-axes">
      <AxisPicker name="Y" fields={fields} axis={y} note={yMetric.note} runsDisabled={x.family === "runs"} onChange={setY}
        goal={objectives?.y ?? null} onGoalChange={setYGoal} />
      {error || !plotted ? <div className="comparison-empty">{empty}</div> :
        scatter ?
          <ScatterPlot points={points} xTitle={axisTitle(x, tr, zh)} yTitle={axisTitle(y, tr, zh)}
            objectives={objectives} {...plotActions} /> :
        x.family === "runs" && y.family !== "runs" ?
          <BarPlot runs={bars} grouping={x.grouping} horizontal={false} title={axisTitle(y, tr, zh)} {...plotActions} /> :
        y.family === "runs" && x.family !== "runs" &&
          <BarPlot runs={bars} grouping={y.grouping} horizontal title={axisTitle(x, tr, zh)} {...plotActions} />}
      <AxisPicker name="X" fields={fields} axis={x} note={xMetric.note} runsDisabled={y.family === "runs"} onChange={setX}
        goal={objectives?.x ?? null} onGoalChange={setXGoal} />
    </div>
    <ParameterTable runs={runs} onPick={onPick} />
  </main>;
}
