import { useLanguage } from "../language";
import { RunMarker } from "../section2_manage/RunMarker";
import type { RunStyle } from "../state/runMarkers";
import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { barLayout, format, markerAt, scale, type Grouping } from "./plotGeometry";

export type BarRun = RunStyle & {
  key: string; name: string; model: string; path: string; value: number;
};

type Props = {
  runs: BarRun[]; grouping: Grouping; horizontal: boolean; title: string;
  selected: string | null; onPick: (key: string) => void; onClear: () => void;
};

function shorten(label: string, width: number) {
  // The 11px monospace labels can mix narrow Latin and full-width CJK text.
  const chars = Array.from(label);
  const advance = (char: string) => char.charCodeAt(0) > 255 ? 12 : 7;
  if (chars.reduce((sum, char) => sum + advance(char), 0) <= width) return label;
  let head = 0, tail = chars.length, remaining = width - 7;
  while (head < tail) {
    const keepTail = chars.length - tail <= head;
    remaining -= advance(chars[keepTail ? tail - 1 : head]);
    if (remaining < 0) break;
    if (keepTail) tail--;
    else head++;
  }
  return chars.slice(0, head).join("") + "…" + chars.slice(tail).join("");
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
  // Reserve space for the 16px end marker and the widest formatted value.
  const bars = useMemo(() => runs.map(run => ({ ...run, label: format(run.value) })), [runs]);
  const valueWidth = bars.reduce((max, bar) => Math.max(max, bar.label.length * 7), 0);
  const valueOffset = 15;
  const valueLength = valueWidth + valueOffset + 8;
  const labels = Math.min(236, Math.max(88, size.width * .27));
  const left = horizontal ? labels + (negative ? valueLength : 0) : Math.max(48, valueWidth + 16);
  const right = horizontal ? valueLength : compact ? 12 : 24;
  const topInset = 16, tickSpace = 34;
  const layout = barLayout(bars, grouping,
    horizontal ? size.height - topInset - tickSpace : size.width - left - right, horizontal);
  const slot = layout.width + (grouped ? 0 : layout.gap);
  const turnNames = !horizontal && slot < 112;
  const turnValues = !horizontal && slot < valueWidth + 10;
  const valueSpace = turnValues ? valueLength : 32;
  const top = horizontal ? topInset : valueSpace + 8;
  const bottom = tickSpace + (horizontal ? 0 : (grouped ? 32 : 0) + (negative ? valueSpace : 0) + (turnNames ? 88 : 0));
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
        {layout.bands.map(({ start, length, members }) => {
          const model = members[0].model;
          const origin = (horizontal ? top : left) + start;
          const modelWidth = horizontal ? (compact ? width + labels - 20 : labels - 16) : length + layout.gap - 18;
          return <g key={members[0].key} className="bar-band">
            {grouped && <>
              {!horizontal && <line className="bar-divider" x1={origin} x2={origin + length} y1={modelY + 12} y2={modelY + 12} />}
              <text className="bar-model" textAnchor={horizontal ? (compact ? "start" : "end") : "middle"}
                x={horizontal ? (compact ? 8 : labels - 12) : origin + length / 2} y={horizontal ? origin - 9 : modelY + 31}>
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
              const shift = positive ? valueOffset : -valueOffset;
              const labelWidth = horizontal ? labels - 16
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
                <path className="bar-marker" fill={run.color}
                  {...markerAt(run.marker, horizontal ? end : center, horizontal ? center : end)} />
                <text className="bar-value" textAnchor={horizontal || turnValues ? (positive ? "start" : "end") : "middle"}
                  transform={horizontal ? `translate(${end + shift} ${center + 4})` :
                    turnValues ? `translate(${center + 4} ${end - shift}) rotate(-90)` :
                    `translate(${center} ${end - shift + (positive ? 0 : 8)})`}>{run.label}</text>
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
      <strong><RunMarker marker={active.marker} color={active.color} size={14} />{active.name}</strong>
      <div>{active.model}</div>
      <div>{title} <b>{Number(active.value.toPrecision(10))}</b></div>
    </div>}
  </div>;
}
