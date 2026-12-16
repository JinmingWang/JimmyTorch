import { useLanguage } from "../../language";
import type { ScalarPoint } from "../../api/rest";
import type { RunSeries } from "./useCurveData";
import { RunMarker } from "../RunMarker";
import { useHighlightedRun, useRunHighlight } from "../runHighlight";
import { formatStep, formatY, formatRatio } from "./curveFormat";

export function LegendTable({
  series,
  cursorX,
  rangeStart,
  rangeEnd,
}: {
  series: RunSeries[];
  cursorX: number | null;
  rangeStart: number | null;
  rangeEnd: number | null;
}) {
  const { tr } = useLanguage();
  const highlight = useRunHighlight();
  const highlighted = useHighlightedRun(s => s.key);
  return (
    <div className="curve-legend">
      <div className="curve-legend-scroll">
        <table>
          <thead>
            <tr>
              <th className="col-swatch" />
              <th>{tr("Dataset")}</th>
              <th>{tr("Model")}</th>
              <th>{tr("Run")}</th>
              <th className="col-value" title={cursorX != null ? `${tr("Cursor at")} x=${formatStep(cursorX)}` : tr("Hover over the plot to inspect points")}>{tr("Cursor")}</th>
              <th className="col-value" title={rangeStart != null ? `${tr("Start at")} x=${formatStep(rangeStart)}` : ""}>{tr("Start")}</th>
              <th className="col-value" title={rangeEnd != null ? `${tr("End at")} x=${formatStep(rangeEnd)}` : ""}>{tr("End")}</th>
              <th className="col-value">{tr("Diff")}</th>
              <th className="col-value">{tr("Ratio")}</th>
            </tr>
          </thead>
          <tbody>
            {series.map((s) => {
              const [dataset, model, run] = s.runKey.split("\u0000");
              const cv = valueAtNearest(s.points, cursorX);
              const sv = valueAtNearest(s.points, rangeStart);
              const ev = valueAtNearest(s.points, rangeEnd);
              const diff = sv != null && ev != null ? ev - sv : null;
              const ratio = sv != null && ev != null && sv !== 0 ? diff! / sv : null;
              return (
                <tr key={s.runKey} {...highlight(s.runKey)}
                  className={highlighted === s.runKey ? "is-highlighted" : undefined}>
                  <td className="col-swatch" aria-label={tr(s.marker)} title={tr(s.marker)}>
                    <RunMarker color={s.color} marker={s.marker} size={13} />
                  </td>
                  <td title={dataset}>{dataset}</td>
                  <td title={model}>{model}</td>
                  <td title={run}>{run}</td>
                  {s.skipped && !s.points.length ? (
                    <td colSpan={5} title={tr("Lower Skip to show this run")}>{s.skipped} {tr("skipped")}</td>
                  ) : <>
                    <td className="col-value">{cv == null ? "—" : formatY(cv)}</td>
                    <td className="col-value">{sv == null ? "—" : formatY(sv)}</td>
                    <td className="col-value">{ev == null ? "—" : formatY(ev)}</td>
                    <td className="col-value">{diff == null ? "—" : formatY(diff)}</td>
                    <td className="col-value">{ratio == null ? "—" : formatRatio(ratio)}</td>
                  </>}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function valueAtNearest(points: ScalarPoint[], x: number | null): number | null {
  if (x === null || points.length === 0) return null;
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < points.length; i++) {
    const d = Math.abs(points[i].step - x);
    if (d < bestDist) { bestDist = d; bestIdx = i; }
  }
  return points[bestIdx].value;
}
