import { useLanguage } from "../language";
import { summaryFor } from "../state/runData";
import { useEffect, useMemo, useState } from "react";
import type { ComparisonRun } from "../api/rest";
import { effectiveColor, findRun, keyOf, useUIStore } from "../state/uiStore";
import { flattenSettings } from "./analysis";

type Column = { run: ComparisonRun; settings: Map<string, string> | null };

export function ParameterTable({ runs, onPick }: { runs: ComparisonRun[]; onPick: (key: string) => void }) {
  const { tr, zh } = useLanguage();
  const tree = useUIStore((s) => s.tree);
  const [onlyChanges, setOnlyChanges] = useState(true);
  const [columns, setColumns] = useState<Column[]>([]);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    Promise.all(runs.map(async (run) => {
      try {
        const summary = await summaryFor(keyOf(run));
        return { run, settings: flattenSettings(summary.normalized_hparams ?? summary.hparams) };
      } catch {
        return { run, settings: null };
      }
    })).then((results) => {
      if (controller.signal.aborted) return;
      setColumns(results);
      setLoading(false);
    });
    return () => controller.abort();
  }, [runs]);

  const rows = useMemo(() => {
    const fields = new Set<string>();
    for (const c of columns) c.settings?.forEach((_, k) => fields.add(k));
    return Array.from(fields).sort().map((key) => {
      const values = columns.map((c) => c.settings?.get(key));
      const changed = new Set(values.filter((_, i) => columns[i].settings)).size > 1;
      return { key, values, changed };
    });
  }, [columns]);
  const shown = rows.filter((r) => !onlyChanges || r.changed);
  return <section className="parameter-panel">
    <header className="comparison-toolbar">
      <div><h2>{tr("Hyperparameters")}</h2>
        <div className="comparison-count">{loading ? tr("Reading configurations…") :
          zh ? `${runs.length} 次运行的 ${rows.length} 个字段中，${rows.filter(r => r.changed).length} 个有差异` :
          `${rows.filter((r) => r.changed).length} of ${rows.length} fields differ across ${runs.length} runs`}</div>
      </div>
      <label><input type="checkbox" checked={onlyChanges} onChange={(e) => setOnlyChanges(e.target.checked)} /> {tr("Show differences only")}</label>
    </header>
    {!loading && (columns.length ? <>
      <div className="parameter-scroll">
        <table aria-label={tr("Hyperparameters by run")}>
          <thead><tr><th scope="col">{tr("Parameter")}</th>{columns.map(({ run, settings }) => {
            const key = keyOf(run);
            const node = findRun(tree, key);
            return <th key={key} scope="col"><button type="button" onClick={() => onPick(key)} title={run.dataset}>
              <span><i style={{ background: node ? effectiveColor(node) : undefined }} />{run.model}</span>{run.run_name}
              {!settings && <small>{tr("Unavailable")}</small>}
            </button></th>;
          })}</tr></thead>
          <tbody>{shown.map(({ key, values, changed }) => <tr key={key} className={changed ? "changed" : ""}>
            <th scope="row">{key}</th>
            {values.map((value, i) => <td key={i} className={columns[i].settings && columns[0].settings && value !== values[0] ? "different" : ""}>
              {value ?? "—"}
            </td>)}
          </tr>)}</tbody>
        </table>
      </div>
      <p className="comparison-count">{!shown.length ?
        !rows.length ? tr("No saved hyperparameters.") : tr("No differences found. Turn off the filter to see all fields.") :
        tr("Highlighted cells differ from the first run. A dash means no recorded value.")}</p>
    </> : <p>{tr("Check runs in the tree to compare their settings.")}</p>)}
  </section>;
}
