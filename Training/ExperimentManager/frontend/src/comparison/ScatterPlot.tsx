import { useLanguage } from "../language";
import { RunMarker } from "../section2_manage/RunMarker";
import type { RunStyle } from "../state/runMarkers";
import { frontier, staircase, type Objectives } from "./analysis";
import { markerAt, scale } from "./plotGeometry";
import { useLayoutEffect, useMemo, useRef, useState, type PointerEvent } from "react";

export type PlotPoint = RunStyle & { key: string; name: string; path: string; x: number; y: number };
type Props = {
  objectives: Objectives | null;
  points: PlotPoint[]; selected: string | null; xTitle: string; yTitle: string;
  onPick: (key: string) => void; onClear: () => void;
};
export function ScatterPlot({ objectives, points, selected, xTitle, yTitle, onPick, onClear }: Props) {
  const { tr, zh } = useLanguage();
  const box = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 640, height: 480 });
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setSize({ width: entry.contentRect.width, height: entry.contentRect.height });
      setCursor(null);
    });
    if (box.current) observer.observe(box.current);
    return () => observer.disconnect();
  }, []);

  const top = 24;
  const height = Math.max(1, size.height - top - 34);
  const { xs, ys, dots, left, width } = useMemo(() => {
    const ys = scale(points.map((p) => p.y), Math.max(2, Math.min(10, Math.floor(height / 66))));
    const left = Math.max(32, ...ys.ticks.map(tick => tick.label.length * 7 + 16));
    const width = Math.max(1, size.width - left - 28);
    const xs = scale(points.map((p) => p.x), Math.max(2, Math.min(10, Math.floor(width / 100))));
    const dots = points.map(p => {
      const cx = left + xs.position(p.x) * width;
      const cy = top + (1 - ys.position(p.y)) * height;
      return { ...p, cx, cy, glyph: markerAt(p.marker, cx, cy) };
    });
    return { xs, ys, dots, left, width };
  }, [points, size.width, height]);

  const boundary = useMemo(() => {
    if (!objectives) return null;
    const corners = frontier(dots, objectives);
    const worstX = objectives.x === "min" ? left + width : left;
    const worstY = objectives.y === "min" ? top : top + height;
    const path = staircase(corners, worstX, worstY);
    return { corners, path, area: path + `V${worstY}Z` };
  }, [dots, objectives, width, height, left]);

  function locate(event: PointerEvent<SVGSVGElement> | React.MouseEvent<SVGSVGElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - rect.left, y = event.clientY - rect.top;
    return x >= left && x <= left + width && y >= top && y <= top + height ? { x, y } : null;
  }
  function hits(pos: typeof cursor) {
    if (!pos) return [];
    return dots.map((dot) => ({ dot, distance: Math.hypot(pos.x - dot.cx, pos.y - dot.cy) }))
      .filter(({ distance }) => distance <= 10).sort((a, b) => a.distance - b.distance);
  }
  const nearby = hits(cursor);
  const closest = nearby[0]?.dot;
  const stack = closest ? nearby.filter(({ dot }) => dot.cx === closest.cx && dot.cy === closest.cy) : [];
  const hover = stack.find(({ dot }) => dot.key === selected)?.dot ?? closest;
  const focus = dots.find((d) => d.key === selected);
  const cross = hover ? { x: hover.cx, y: hover.cy } : cursor;
  return <div className="scatter-frame" ref={box}>
    <svg className="scatter" role="group" aria-label={zh ? `${yTitle} 与 ${xTitle} 的散点图` : `Scatter plot of ${yTitle} by ${xTitle}`}
      onPointerMove={(e) => setCursor(locate(e))} onPointerLeave={() => setCursor(null)}
      onClick={(e) => {
        const nearest = hits(locate(e));
        const first = nearest[0]?.dot;
        if (!first) { onClear(); return; }
        const same = nearest.filter(({ dot }) => dot.cx === first.cx && dot.cy === first.cy);
        const index = same.findIndex(({ dot }) => dot.key === selected);
        onPick(same[(index + 1) % same.length].dot.key);
      }}>
      <rect className="scatter-area" x={left} y={top} width={width} height={height} rx="4" />
      {xs.ticks.map((t, i) => <g key={i} transform={`translate(${left + width * t.at},0)`}>
        <line className="scatter-grid" y1={top} y2={top + height} />
        <text className="scatter-tick" textAnchor="middle" y={top + height + 21}>{t.label}</text>
      </g>)}
      {ys.ticks.map((t, i) => <g key={i} transform={`translate(0,${top + height * (1 - t.at)})`}>
        <line className="scatter-grid" x1={left} x2={left + width} />
        <text className="scatter-tick" textAnchor="end" x={left - 10} dy=".34em">{t.label}</text>
      </g>)}
      {boundary && <g pointerEvents="none" className="pareto">
        <path d={boundary.area} fill="var(--cyan)" opacity=".06" />
        <path d={boundary.path} fill="none" stroke="var(--cyan)" strokeWidth="2" />
        {boundary.corners.map(d => <path key={d.key} {...d.glyph} fill="none" stroke="var(--cyan)" strokeWidth="6" strokeLinejoin="round" />)}
      </g>}
      {cross && <g className="scatter-cross">
        <line x1={cross.x} x2={cross.x} y1={top} y2={top + height} />
        <line y1={cross.y} y2={cross.y} x1={left} x2={left + width} />
      </g>}
      {dots.map((dot) => <path key={dot.key} className="scatter-dot" {...dot.glyph}
        fill={dot.color} tabIndex={0} role="button" aria-label={dot.path} aria-pressed={selected === dot.key}
        onFocus={() => setCursor({ x: dot.cx, y: dot.cy })} onBlur={() => setCursor(null)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(dot.key); }
          if (e.key === "Escape") onClear();
        }} />)}
      {focus && <g className="scatter-selection" pointerEvents="none">
        <path {...focus.glyph} fill="none" stroke={focus.color} strokeWidth={11} strokeOpacity={0.35} strokeLinejoin="round" />
        <path {...focus.glyph} fill={focus.color} />
      </g>}
    </svg>
    {cross && <div role="tooltip" className="scatter-tip" style={{
      left: cross.x > size.width / 2 ? undefined : cross.x + 14,
      right: cross.x > size.width / 2 ? size.width - cross.x + 14 : undefined,
      top: cross.y > size.height - 115 ? undefined : cross.y + 12,
      bottom: cross.y > size.height - 115 ? size.height - cross.y + 12 : undefined,
    }}>
      {hover && <strong><RunMarker marker={hover.marker} color={hover.color} size={14} />{hover.name}</strong>}
      <div>X <b>{Number((hover?.x ?? xs.value((cross.x - left) / width)).toPrecision(10)).toString()}</b></div>
      <div>Y <b>{Number((hover?.y ?? ys.value(1 - (cross.y - top) / height)).toPrecision(10)).toString()}</b></div>
      {hover && boundary && <div>{boundary.corners.some((p) => p.x === hover.x && p.y === hover.y) ? tr("On frontier") : tr("Dominated")}</div>}
      {stack.length > 1 && <small>{stack.length} {tr("runs here · click to cycle")}</small>}
    </div>}
  </div>;
}
