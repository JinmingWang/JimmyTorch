import type uPlot from "uplot";
import type { MutableRefObject } from "react";

interface LineDrag { which: "start" | "end"; }
interface PanState { startClientX: number; startClientY: number; x0: number; x1: number; y0: number; y1: number; }
interface ContextMenuState { x: number; y: number; }

const HIT_DISTANCE_PX = 8;

type Flag = MutableRefObject<boolean>;
type Range = { start: number | null; end: number | null };

export function interactions({ rangeRef, logScale, mouseDownRef, hasUserZoomedRef, draggingLineRef,
  setCursorIdx, setMenu, setRange, tag }: {
  rangeRef: MutableRefObject<Range>; logScale: boolean;
  mouseDownRef: Flag; hasUserZoomedRef: Flag; draggingLineRef: Flag;
  setCursorIdx: (idx: number | null) => void;
  setMenu: (menu: ContextMenuState) => void;
  setRange: (tag: string, start: number | null, end: number | null) => void;
  tag: string;
}) {
  // Refs to track active interaction that must suppress uPlot's default drag-select.
  let drag: LineDrag | null = null;
  let pan: PanState | null = null;
  let cursorVisible = false;

  // Compute range-line hit-test in data coordinates for correctness regardless of DPR.
  function nearLine(clientX: number, u: uPlot): "start" | "end" | null {
    const r = rangeRef.current;
    if (r.start == null && r.end == null) return null;
    const overRect = u.over.getBoundingClientRect();
    const relX = clientX - overRect.left;
    if (relX < 0 || relX > overRect.width) return null;
    const val = u.posToVal(relX, "x");
    const xMin = (u.scales.x.min as number | undefined) ?? val;
    const xMax = (u.scales.x.max as number | undefined) ?? val;
    const tolerance = (HIT_DISTANCE_PX / overRect.width) * (xMax - xMin);
    const ds = r.start != null ? Math.abs(val - r.start) : Infinity;
    const de = r.end != null ? Math.abs(val - r.end) : Infinity;
    if (Math.min(ds, de) > tolerance) return null;
    return ds <= de ? "start" : "end";
  }

  function bind(p: uPlot) {
    const over = p.over;

    const onMouseMove = (e: MouseEvent) => {
      if (drag) {
        const overRect = over.getBoundingClientRect();
        const relX = e.clientX - overRect.left;
        const val = p.posToVal(relX, "x");
        const xMin = (p.scales.x.min as number | undefined) ?? val;
        const xMax = (p.scales.x.max as number | undefined) ?? val;
        const clamped = Math.max(xMin, Math.min(xMax, val));
        if (drag.which === "start") rangeRef.current = { ...rangeRef.current, start: clamped };
        else rangeRef.current = { ...rangeRef.current, end: clamped };
        p.redraw(false);
        return;
      }
      if (pan) {
        const dxPx = e.clientX - pan.startClientX;
        const dyPx = e.clientY - pan.startClientY;
        const overRect = over.getBoundingClientRect();
        const dataDx = (dxPx / overRect.width) * (pan.x1 - pan.x0);
        const dy = dyPx / overRect.height;
        p.setScale("x", { min: pan.x0 - dataDx, max: pan.x1 - dataDx });
        // Translate in axis space so a log pan cannot cross zero.
        const shift = logScale ? (pan.y1 / pan.y0) ** dy : (pan.y1 - pan.y0) * dy;
        const min = logScale ? pan.y0 * shift : pan.y0 + shift;
        const max = logScale ? pan.y1 * shift : pan.y1 + shift;
        if ((!logScale || min > 0) && Number.isFinite(max) && min < max) {
          p.setScale("y", { min, max });
        }
        return;
      }
      const kind = nearLine(e.clientX, p);
      over.style.cursor = kind ? "ew-resize" : "default";
      cursorVisible = true;
      p.redraw(false);
    };

    const onMouseLeave = () => {
      cursorVisible = false;
      setCursorIdx(null);
      p.redraw(false);
    };

    const onMouseDown = (e: MouseEvent) => {
      if (e.button !== 0) return;
      mouseDownRef.current = true;
      if (e.altKey) {
        const x0 = p.scales.x.min as number | undefined;
        const x1 = p.scales.x.max as number | undefined;
        const y0 = p.scales.y.min as number | undefined;
        const y1 = p.scales.y.max as number | undefined;
        if (x0 == null || x1 == null || y0 == null || y1 == null) return;
        pan = { startClientX: e.clientX, startClientY: e.clientY, x0, x1, y0, y1 };
        hasUserZoomedRef.current = true;
        over.style.cursor = "grabbing";
        e.preventDefault();
        return;
      }
      const kind = nearLine(e.clientX, p);
      if (kind) {
        drag = { which: kind };
        draggingLineRef.current = true;
        over.style.cursor = "ew-resize";
        e.preventDefault();
      }
    };

    const onMouseUp = () => {
      mouseDownRef.current = false;
      if (drag) {
        setRange(tag, rangeRef.current.start, rangeRef.current.end);
        drag = null;
        draggingLineRef.current = false;
        over.style.cursor = "default";
      }
      if (pan) {
        pan = null;
        over.style.cursor = "default";
      }
    };

    const onContextMenu = (e: MouseEvent) => {
      e.preventDefault();
      setMenu({ x: e.clientX, y: e.clientY });
    };

    // Use capture: true so our handlers see mousedown before uPlot's own cursor bindings.
    over.addEventListener("mousemove", onMouseMove);
    over.addEventListener("mouseleave", onMouseLeave);
    over.addEventListener("mousedown", onMouseDown, true);
    window.addEventListener("mouseup", onMouseUp);
    over.addEventListener("contextmenu", onContextMenu);

    return () => {
      over.removeEventListener("mousemove", onMouseMove);
      over.removeEventListener("mouseleave", onMouseLeave);
      over.removeEventListener("mousedown", onMouseDown, true);
      window.removeEventListener("mouseup", onMouseUp);
      over.removeEventListener("contextmenu", onContextMenu);
    };
  }
  return { bind, nearLine, cursorVisible: () => cursorVisible };
}
