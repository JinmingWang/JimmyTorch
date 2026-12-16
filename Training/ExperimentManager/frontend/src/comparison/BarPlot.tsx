import { useLanguage } from "../language";
import { useLayoutEffect, useRef, useState } from "react";
import { barLayout, format, scale, type Grouping } from "./plotGeometry";

export type BarRun = {
  key: string; name: string; model: string; path: string; color: string; value: number;
};

type Props = {
  runs: BarRun[]; grouping: Grouping; horizontal: boolean; title: string;
  selected: string | null; onPick: (key: string) => void; onClear: () => void;
};

function shorten(label: string, width: number) {
  const count = Math.max(5, Math.floor(width / 7));
  if (label.length <= count) return label;
  const tail = Math.floor(count / 2);
  return label.slice(0, count - tail - 1) + "…" + label.slice(-tail);
}

export function BarPlot({ runs, grouping, horizontal, title, selected, onPick, onClear }: Props) {
  const { tr, zh } = useLanguage();
  const frame = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 640, height: 480 });
  const [tip, setTip] = useState<{ key: string; x: number; y: number } | null>(null);
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setSize({ width: entry.contentRect.width, height: entry.contentRect.height });
      setTip(null);
    });
    observer.observe(frame.current!);
    return () => observer.disconnect();
  }, []);

  const grouped = grouping === "model";
  const negative = runs.some((r) => r.value < 0);
  const compact = size.width < 550;
  const labels = Math.min(260, Math.max(105, size.width * .30));
  const left = horizontal ? labels + (negative ? 80 : 0) : compact ? 66 : 104;
  const right = horizontal ? 82 : compact ? 12 : 24;
  const header = compact ? 30 : 0;
  const layout = barLayout(runs, grouping,
    horizontal ? size.height - 78 - header : size.width - left - right, horizontal);
  const slot = layout.width + (grouped ? 0 : layout.gap);
  const turnNames = !horizontal && slot < 112;
  const turnValues = !horizontal && slot < 80;
  const valueSpace = turnValues ? 84 : 24;
  const top = header + (horizontal ? 16 : valueSpace + 8);
  const bottom = horizontal ? 62 : (grouped ? 98 : 66) + (negative ? valueSpace : 0) + (turnNames ? 88 : 0);
  const width = horizontal ? Math.max(130, size.width - left - right) : layout.length;
  const height = horizontal ? layout.length : Math.max(160, size.height - top - bottom);
  const tickCount = Math.max(2, Math.min(10, Math.floor(horizontal ? width / 100 : height / 60)));
  const axis = scale(runs.map((r) => r.value), tickCount, true);
  const position = (t: number) => horizontal ? left + t * width : top + (1 - t) * height;
  const zero = position(axis.position(0));
  const category = grouped ? tr("Runs by model") : tr("Runs");
  const labelY = top + height + (negative ? valueSpace : 0) + 22;
  const modelY = labelY + (turnNames ? 88 : 0);
  const active = runs.find((r) => r.key === tip?.key);

  function showTip(key: string, clientX: number, clientY: number) {
    const rect = frame.current!.getBoundingClientRect();
    setTip({ key, x: clientX - rect.left, y: clientY - rect.top });
  }

  return <div className="scatter-frame bar-frame" ref={frame}>
    <div className="bar-scroll" onScroll={() => setTip(null)}>
      <svg className="bar-plot" width={left + width + right} height={top + height + bottom}
        role="group" aria-label={zh ? `按${category}展示${title}的柱状图` : `Bar chart of ${title} by ${category}`} onClick={onClear}>
        <rect className="scatter-area" x={left} y={top} width={width} height={height} />
        {axis.ticks.map((tick, i) => {
          const at = position(tick.at);
          return <g key={i}>
            <line className={at === zero ? "bar-origin" : "scatter-grid"}
              x1={horizontal ? at : left} x2={horizontal ? at : left + width}
              y1={horizontal ? top : at} y2={horizontal ? top + height : at} />
            <text className="scatter-tick" textAnchor={horizontal ? "middle" : "end"}
              x={horizontal ? at : left - 10} y={horizontal ? top + height + 21 : at + 4}>{tick.label}</text>
          </g>;
        })}
        <text className="scatter-title" textAnchor="middle" x={left + width / 2} y={top + height + bottom - 15}>
          {horizontal ? title : category}
        </text>
        <text className="scatter-title" textAnchor="middle" transform={compact
          ? `translate(${(left + width + right) / 2} 21)`
          : `translate(17 ${top + height / 2}) rotate(-90)`}>
          {horizontal ? category : title}
        </text>
        {layout.bands.map(({ start, length, members }) => {
          const model = members[0].model;
          const origin = (horizontal ? top : left) + start;
          const modelWidth = horizontal ? (compact ? width + labels - 24 : labels - 40) : length + layout.gap - 18;
          return <g key={members[0].key} className="bar-band">
            {grouped && <>
              {!horizontal && <line className="bar-divider" x1={origin} x2={origin + length} y1={modelY + 12} y2={modelY + 12} />}
              <text className="bar-model" textAnchor={horizontal ? (compact ? "start" : "end") : "middle"}
                x={horizontal ? (compact ? 12 : labels - 12) : origin + length / 2} y={horizontal ? origin - 9 : modelY + 31}>
                <title>{model}</title>{shorten(model, modelWidth)}
              </text>
            </>}
            {members.map((run, i) => {
              const offset = origin + i * layout.width;
              const center = offset + layout.width / 2;
              const end = position(axis.position(run.value));
              const low = Math.min(zero, end);
              const span = Math.max(1, Math.abs(end - zero));
              const positive = run.value >= 0;
              const labelWidth = horizontal ? labels - (compact ? 20 : 40)
                : turnNames ? 98 : layout.width + (members.length === 1 ? layout.gap : 0) - 10;
              return <g key={run.key} className="bar-run" tabIndex={0} role="button"
                aria-label={`${run.path}, ${title} ${run.value}`} aria-pressed={selected === run.key}
                onClick={(e) => { e.stopPropagation(); onPick(run.key); }}
                onPointerEnter={(e) => showTip(run.key, e.clientX, e.clientY)}
                onPointerLeave={() => setTip(null)}
                onFocus={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  showTip(run.key, rect.x + rect.width / 2, rect.y + rect.height / 2);
                }}
                onBlur={() => setTip(null)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(run.key); }
                  if (e.key === "Escape") { setTip(null); onClear(); }
                }}>
                <rect className="run-bar" fill={run.color} x={horizontal ? low : offset} y={horizontal ? offset : low}
                  width={horizontal ? span : layout.width} height={horizontal ? layout.width : span} />
                <text className="bar-value" textAnchor={horizontal || turnValues ? (positive ? "start" : "end") : "middle"}
                  transform={horizontal ? `translate(${end + (positive ? 7 : -7)} ${center + 4})` :
                    turnValues ? `translate(${center + 4} ${end + (positive ? -7 : 7)}) rotate(-90)` :
                    `translate(${center} ${end + (positive ? -8 : 16)})`}>{format(run.value)}</text>
                <text className="bar-label" textAnchor={horizontal || turnNames ? "end" : "middle"}
                  transform={horizontal ? `translate(${labels - 12} ${center + 4})` :
                    turnNames ? `translate(${center + 4} ${labelY - 12}) rotate(-90)` :
                    `translate(${center} ${labelY})`}>
                  {shorten(run.name, labelWidth)}
                </text>
              </g>;
            })}
          </g>;
        })}
      </svg>
    </div>
    {active && tip && <div role="tooltip" className="scatter-tip" style={{
      left: tip.x > size.width / 2 ? undefined : tip.x + 12,
      right: tip.x > size.width / 2 ? size.width - tip.x + 12 : undefined,
      top: tip.y > size.height / 2 ? undefined : tip.y + 12,
      bottom: tip.y > size.height / 2 ? size.height - tip.y + 12 : undefined,
    }}>
      <strong>{active.name}</strong>
      <div>{active.model}</div>
      <div>{title} <b>{Number(active.value.toPrecision(10))}</b></div>
    </div>}
  </div>;
}
