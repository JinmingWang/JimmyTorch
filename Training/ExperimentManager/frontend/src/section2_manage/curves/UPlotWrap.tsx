import { useLanguage } from "../../language";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type MutableRefObject } from "react";
import uPlot, { type AlignedData, type Options } from "uplot";
import "uplot/dist/uPlot.min.css";
import { useUIStore } from "../../state/uiStore";
import { computeRange } from "./smooth";
import { applyView, logLimits, logYScale, type PlotView } from "./plotScales";
import { LegendTable } from "./LegendTable";
import type { RunSeries } from "./useCurveData";
import { cssVar, formatStep, formatXAxisStep, formatY, labelForKey } from "./curveFormat";
import { drawRangeOverlay } from "./drawRangeOverlay";
import { runMarkerLayer } from "./runMarkerLayer";
import { useHighlightedRun } from "../runHighlight";
import { interactions } from "./interactions";
import { cardKey } from "./CardSection";

type PlotZoom = { x?: [number, number]; y?: [number, number] };
export type CollapsedZooms = Map<string, PlotZoom>;

export function UPlotWrap({
  reset,
  zooms,
  tag,
  series,
  xlim,
  ylim,
  logScale,
  fullscreen,
  rangeStartVal,
  rangeEndVal,
  setRange,
}: {
  reset: MutableRefObject<(() => void) | null>;
  zooms: CollapsedZooms;
  tag: string;
  series: RunSeries[];
  xlim: [number | null, number | null];
  ylim: [number | null, number | null];
  logScale: boolean;
  fullscreen: boolean;
  rangeStartVal: number | null;
  rangeEndVal: number | null;
  setRange: (tag: string, s: number | null, e: number | null) => void;
}) {
  const { tr } = useLanguage();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const theme = useUIStore(s => s.theme);
  const highlighted = useHighlightedRun(s => s.key);
  const plotRef = useRef<uPlot | null>(null);
  const rangeRef = useRef<{ start: number | null; end: number | null }>({ start: rangeStartVal, end: rangeEndVal });
  // While a line drag is in progress, suppress the useEffect sync so the in-progress drag isn't wiped by a re-render.
  const draggingLineRef = useRef(false);
  useEffect(() => {
    if (draggingLineRef.current) return;
    rangeRef.current = { start: rangeStartVal, end: rangeEndVal };
  }, [rangeStartVal, rangeEndVal]);

  // Interactive zoom/pan state kept in a ref so it survives data refreshes without any re-render.
  const scaleRef = useRef<PlotZoom>(zooms.get(tag) ?? {});
  // Latest data-derived x/y ranges, used by Reset to snap back to the auto range.
  const dataRangeRef = useRef<PlotView>({ x: [0, 1], y: null });
  // True while a mouse button is held down over the plot; blocks auto-refit during live refreshes.
  const mouseDownRef = useRef(false);
  // True when the user has zoomed/panned interactively; blocks auto-refit until Reset.
  const hasUserZoomedRef = useRef(zooms.has(tag));
  // Positive counter while WE are calling setScale; the setScale hook uses this to distinguish
  // programmatic scale changes (ready hook, reset, auto-refit) from real user interactions.
  const programmaticSetScaleRef = useRef(0);
  // True immediately after a plot rebuild so the data-only effect can skip a redundant setData.
  const justRebuiltRef = useRef(false);

  const [size, setSize] = useState({ w: 400, h: fullscreen ? 480 : 260 });
  const [cursorIdx, setCursorIdx] = useState<number | null>(null);
  const [menu, setMenu] = useState<{x: number; y: number} | null>(null);

  useLayoutEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect;
      if (!r) return;
      setSize({
        w: Math.max(80, Math.floor(r.width)),
        h: fullscreen ? Math.max(360, Math.floor(r.height)) : 260,
      });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [fullscreen]);

  const { data, opts, xRange, yRange } = useMemo(() => {
    if (series.length === 0) {
      return {
        data: [[]] as unknown as AlignedData,
        opts: null as Options | null,
        xRange: [0, 1] as [number, number],
        yRange: null,
      };
    }
    const stepSet = new Set<number>();
    for (const s of series) for (const p of s.points) stepSet.add(p.step);
    const steps = Array.from(stepSet).sort((a, b) => a - b);
    const stepIndex = new Map<number, number>();
    steps.forEach((s, i) => stepIndex.set(s, i));

    const yArrays: (number | null)[][] = series.map(() => new Array(steps.length).fill(null));
    for (let i = 0; i < series.length; i++) {
      for (const p of series[i].points) {
        if (logScale && (!Number.isFinite(p.value) || p.value <= 0)) continue;
        yArrays[i][stepIndex.get(p.step)!] = p.value;
      }
    }
    const data: AlignedData = [steps, ...yArrays] as AlignedData;

    const [xMinSet, xMaxSet] = xlim;
    const yLimits = logScale ? logLimits(ylim) : ylim;
    const [yMinSet, yMaxSet] = yLimits;
    const xIsAuto = xMinSet == null && xMaxSet == null;
    const yIsAuto = yMinSet == null && yMaxSet == null;

    let seriesForY = series;
    if (!logScale && yIsAuto && !xIsAuto) {
      seriesForY = series.map((s) => ({
        ...s,
        points: s.points.filter((p) => (xMinSet == null || p.step >= xMinSet) && (xMaxSet == null || p.step <= xMaxSet)),
      }));
    }
    let seriesForX = series;
    if (xIsAuto && !yIsAuto) {
      seriesForX = series.map((s) => ({
        ...s,
        points: s.points.filter((p) => (yMinSet == null || p.value >= yMinSet) && (yMaxSet == null || p.value <= yMaxSet)),
      }));
    }

    // Linear padding can cross zero. Let uPlot refit log Y from the visible positive points.
    const yRange = logScale ? null : computeRange(seriesForY.map((s) => s.points), ylim, "y");
    const xRange = computeRange(seriesForX.map((s) => s.points), xlim, "x");

    const opts: Options = {
      width: size.w,
      height: size.h,
      // Leave room for the last centered step label after a card reflows.
      padding: [24, 20, 0, 0],
      focus: { alpha: 0.16 },
      cursor: {
        drag: { x: true, y: true, uni: 0, setScale: true },
        points: { show: false },
      },
      scales: {
        x: { time: false },
        y: logScale ? logYScale(yLimits) : {},
      },
      axes: [
        {
          stroke: cssVar("--text-dim", "#7f8ea0"),
          grid: { stroke: cssVar("--border", "#22303d") },
          values: (u, ticks) => u.data[0].length === 1
            ? ticks.map((t) => t === u.data[0][0] ? formatStep(t) : "")
            : ticks.map(formatXAxisStep),
        },
        {
          stroke: cssVar("--text-dim", "#7f8ea0"),
          grid: { stroke: cssVar("--border", "#22303d") },
          size: 86,
          values: (_u, ticks) => ticks.map((t) => t == null ? "" : formatY(t)),
        },
      ],
      series: [
        { label: "step" },
        ...series.map((s) => ({
          label: labelForKey(s.runKey),
          stroke: s.color,
          width: s.isLive ? 2.5 : 1.75,
          points: { show: false },
          spanGaps: true,
        })),
      ],
      legend: { show: false },
    };
    return { data, opts, yRange, xRange };
  }, [series, size.w, size.h, theme, xlim[0], xlim[1], ylim[0], ylim[1], logScale]);  // eslint-disable-line react-hooks/exhaustive-deps

  // Signature of everything that requires a full plot rebuild. Excludes point-values-only changes
  // so live data updates go through setData without destroying the plot.
  const optsStructKey = useMemo(
    () =>
      series.map((s) => `${s.runKey}|${s.color}|${s.marker}|${theme}`).join(";") +
      `#${size.w},${size.h}` +
      `#${xlim[0] ?? "a"},${xlim[1] ?? "a"}` +
      `#${ylim[0] ?? "a"},${ylim[1] ?? "a"}` +
      `#${logScale ? 1 : 0}`,
    [series, size.w, size.h, theme, xlim[0], xlim[1], ylim[0], ylim[1], logScale],  // eslint-disable-line react-hooks/exhaustive-deps
  );

  // Ensure default range covers full data range on first data load OR after a reset that nulls it.
  const dataXMin = data && data[0] && (data[0] as number[]).length > 0 ? (data[0] as number[])[0] : null;
  const dataXMax = data && data[0] && (data[0] as number[]).length > 0 ? (data[0] as number[])[(data[0] as number[]).length - 1] : null;
  useEffect(() => {
    if (dataXMin === null || dataXMax === null) return;
    if (rangeStartVal === null && rangeEndVal === null) setRange(tag, dataXMin, dataXMax);
  }, [dataXMin, dataXMax, rangeStartVal, rangeEndVal]);  // eslint-disable-line react-hooks/exhaustive-deps

  // Keep the data-range ref in sync so Reset knows what to snap back to.
  dataRangeRef.current = { x: xRange, y: yRange };

  // A hidden card releases its plot and stops requesting data. Keep only its
  // interactive bounds in the current grid, separate from saved axis limits.
  useLayoutEffect(() => {
    zooms.delete(tag);
    return () => {
      if (hasUserZoomedRef.current && useUIStore.getState().collapsedCards.has(cardKey({ tag }))) {
        zooms.set(tag, scaleRef.current);
      }
    };
  }, [tag, zooms]);

  const previousLogScale = useRef(logScale);
  useEffect(() => {
    if (previousLogScale.current !== logScale) scaleRef.current.y = undefined;
    previousLogScale.current = logScale;
  }, [logScale]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !opts) return;

    const mouse = interactions({ rangeRef, logScale, mouseDownRef, hasUserZoomedRef,
      draggingLineRef, setCursorIdx, setMenu, setRange, tag });
    const drawMarkers = runMarkerLayer(series, cssVar("--bg-1", "#fff"));
    const optsWithHooks: Options = {
      ...opts,
      cursor: {
        ...opts.cursor,
        bind: {
          mousedown: ((u: uPlot, _t: HTMLElement, handler: (e: MouseEvent) => null) => (e: MouseEvent) => {
            // Suppress uPlot's built-in drag-select when we're starting our own alt-pan / line-drag.
            if (e.altKey) return null;
            if (mouse.nearLine(e.clientX, u) !== null) return null;
            handler(e);
            return null;
          }) as unknown as Options["cursor"] extends { bind?: infer B } ? (B extends { mousedown?: infer M } ? M : never) : never,
        },
      },
      hooks: {
        ready: [(u) => {
          // uPlot's `ready` fires inside _commit(); calling setScale directly is a no-op
          // because queuedCommit blocks the follow-up microtask. Queue our own microtask
          // so setScale is applied after _commit returns.
          const xHasExplicit = xlim[0] != null || xlim[1] != null;
          const yHasExplicit = ylim[0] != null || ylim[1] != null;
          const savedX = xHasExplicit ? undefined : scaleRef.current.x;
          const savedY = yHasExplicit ? undefined : scaleRef.current.y;
          if (xHasExplicit) scaleRef.current.x = undefined;
          if (yHasExplicit) scaleRef.current.y = undefined;
          queueMicrotask(() => {
            programmaticSetScaleRef.current++;
            applyView(u, { x: savedX ?? xRange, y: savedY ?? yRange });
            queueMicrotask(() => { programmaticSetScaleRef.current--; });
          });
        }],
        draw: [(u) => {
          const cursor = mouse.cursorVisible() ? u.cursor.idx ?? null : null;
          drawRangeOverlay(u, rangeRef.current, cursor);
          drawMarkers(u, rangeRef.current, cursor);
        }],
        setCursor: [(u) => {
          const idx = u.cursor.idx ?? null;
          setCursorIdx((prev) => prev === idx ? prev : idx);
        }],
        setScale: [(u, key) => {
          // Initial scale hooks run before ready, potentially after the constructor returns.
          // Only remember interactive changes, never the provisional or fitted ranges.
          if (u.status === 0 || programmaticSetScaleRef.current > 0) return;
          hasUserZoomedRef.current = true;
          if (key === "x" && u.scales.x.min != null && u.scales.x.max != null) {
            scaleRef.current.x = [u.scales.x.min as number, u.scales.x.max as number];
          } else if (key === "y" && u.scales.y.min != null && u.scales.y.max != null) {
            scaleRef.current.y = [u.scales.y.min as number, u.scales.y.max as number];
          }
        }],
      },
    };
    const p = new uPlot(optsWithHooks, data, el);
    plotRef.current = p;
    justRebuiltRef.current = true;

    const unbind = mouse.bind(p);
    reset.current = () => {
      scaleRef.current = {};
      hasUserZoomedRef.current = false;
      programmaticSetScaleRef.current++;
      applyView(p, dataRangeRef.current);
      queueMicrotask(() => { programmaticSetScaleRef.current--; });
    };

    return () => {
      unbind();
      p.destroy();
      plotRef.current = null;
      reset.current = null;
    };
  }, [optsStructKey]);  // eslint-disable-line react-hooks/exhaustive-deps

  // uPlot can fade the other lines in place without touching data or zoom.
  const focusIndex = series.findIndex(s => s.runKey === highlighted && s.points.length > 0);
  useEffect(() => {
    plotRef.current?.setSeries(focusIndex < 0 ? null : focusIndex + 1, { focus: true });
  }, [focusIndex, optsStructKey]);

  // Data-only refresh: update the existing plot in place so zoom/pan/mid-drag survive.
  // Auto-refits scales only when in default view AND the user is not touching the plot.
  useEffect(() => {
    const p = plotRef.current;
    if (!p) return;
    if (justRebuiltRef.current) { justRebuiltRef.current = false; return; }
    const xHasExplicit = xlim[0] != null || xlim[1] != null;
    const yHasExplicit = ylim[0] != null || ylim[1] != null;
    const canRefit = !xHasExplicit && !yHasExplicit && !hasUserZoomedRef.current && !mouseDownRef.current;
    programmaticSetScaleRef.current++;
    p.setData(data, canRefit);
    if (!canRefit) {
      // redraw() resets automatic Y when rebuilding X. Keep the zoomed Y in the same commit.
      p.redraw();
      const y = scaleRef.current.y;
      if (y) p.setScale("y", { min: y[0], max: y[1] });
    }
    queueMicrotask(() => { programmaticSetScaleRef.current--; });
  }, [data]);  // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => { plotRef.current?.redraw(false); }, [rangeStartVal, rangeEndVal]);

  const saveAsImage = useCallback(() => {
    const p = plotRef.current;
    if (!p) return;
    const link = document.createElement("a");
    link.download = `${tag.replace(/\//g, "_")}.png`;
    link.href = p.ctx.canvas.toDataURL("image/png");
    link.click();
    setMenu(null);
  }, [tag]);

  useEffect(() => {
    if (!menu) return;
    const onDoc = () => setMenu(null);
    window.addEventListener("mousedown", onDoc);
    return () => window.removeEventListener("mousedown", onDoc);
  }, [menu]);

  const cursorX = cursorIdx != null && data[0] ? ((data[0] as number[])[cursorIdx] as number | undefined) ?? null : null;

  return (
    <>
      <div className="curve-plot-wrap" style={{ height: size.h }}>
        <div ref={containerRef} className="curve-plot" />
        {series.length === 0 && <div className="curve-empty">{tr("No data for the selected runs.")}</div>}
      </div>
      {series.length > 0 && (
        <LegendTable
          series={series}
          cursorX={cursorX}
          rangeStart={rangeStartVal}
          rangeEnd={rangeEndVal}
        />
      )}
      {menu && (
        <div
          className="curve-context-menu"
          style={{ left: menu.x, top: menu.y }}
          onMouseDown={(e) => e.stopPropagation()}
        >
          <button type="button" onClick={saveAsImage}>{tr("💾 Save as Image")}</button>
        </div>
      )}
    </>
  );
}
