import type uPlot from "uplot";
import { cssVar, formatStep } from "./curveFormat";

export function drawRangeOverlay(
  u: uPlot,
  r: { start: number | null; end: number | null },
  cursorIdx: number | null,
) {
  const bbox = u.bbox;
  const ctx = u.ctx;
  const strong = cssVar("--text-strong", "#0c1913");
  const border = cssVar("--border", "#2a3a4a");
  const panel = cssVar("--bg-1", "#141d29");
  const dim = cssVar("--text-dim", "#7f8ea0");
  const dpr = window.devicePixelRatio || 1;

  const drawLine = (val: number, label: string) => {
    const px = Math.round(u.valToPos(val, "x", true));
    if (px < bbox.left - 1 || px > bbox.left + bbox.width + 1) return;
    ctx.save();
    ctx.strokeStyle = strong;
    ctx.globalAlpha = 0.75;
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px + 0.5, bbox.top);
    ctx.lineTo(px + 0.5, bbox.top + bbox.height);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.font = `${Math.round(11 * dpr)}px ui-monospace, "JetBrains Mono", monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const text = `${label} ${formatStep(val)}`;
    const metrics = ctx.measureText(text);
    const padX = 6 * dpr;
    const labelH = 14 * dpr;
    const labelW = metrics.width + padX * 2;
    let cx = px;
    const minCX = bbox.left + labelW / 2;
    const maxCX = bbox.left + bbox.width - labelW / 2;
    if (cx < minCX) cx = minCX;
    if (cx > maxCX) cx = maxCX;
    const cy = bbox.top / 2 + 1;
    const bx = cx - labelW / 2;
    const by = cy - labelH / 2;
    ctx.fillStyle = panel;
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    roundRect(ctx, bx, by, labelW, labelH, 4 * dpr);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = dim;
    ctx.fillText(text, cx, cy);
    ctx.restore();
  };

  if (r.start != null && r.start === r.end) drawLine(r.start, "S/E:");
  else {
    if (r.start != null) drawLine(r.start, "S:");
    if (r.end != null) drawLine(r.end, "E:");
  }
  const cursorStep = cursorIdx != null ? (u.data[0] as number[])[cursorIdx] : null;
  if (cursorStep != null) drawLine(cursorStep, "C:");
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.lineTo(x + w - rr, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
  ctx.lineTo(x + w, y + h - rr);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
  ctx.lineTo(x + rr, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
  ctx.lineTo(x, y + rr);
  ctx.quadraticCurveTo(x, y, x + rr, y);
  ctx.closePath();
}
