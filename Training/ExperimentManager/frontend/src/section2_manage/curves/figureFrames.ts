import { useLanguage, type Message } from "../../language";
import { figureBlobUrl, type RunNode } from "../../api/rest";

export type Source = { node: RunNode; steps: number[]; error?: boolean };
export type Frame = { node: RunNode; step?: number; image?: HTMLImageElement; message?: Message };

export function nearestStep(steps: number[], target: number): number | undefined {
  return steps.reduce<number | undefined>((best, s) =>
    best == null || Math.abs(s - target) < Math.abs(best - target) ? s : best, undefined);
}

export async function loadFrame(source: Source, tag: string, target: number, exact: boolean): Promise<Frame> {
  const { node, steps } = source;
  const step = nearestStep(steps, target);
  if (source.error) return { node, message: "Figure list unavailable" };
  if (step == null) return { node, message: "No figures for this tag" };
  if (exact && step !== target) return { node, message: "No image at this step" };
  const image = new Image();
  image.src = figureBlobUrl(node.dataset, node.model, node.run_name, tag, step);
  try {
    await image.decode();
    return { node, step, image };
  } catch {
    return { node, step, message: "Image unavailable" };
  }
}

export function drawDifference(canvas: HTMLCanvasElement, a: HTMLImageElement, b: HTMLImageElement) {
  const w = canvas.width = a.naturalWidth;
  const h = canvas.height = a.naturalHeight;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  const pixels = (img: HTMLImageElement) => {
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0);
    return ctx.getImageData(0, 0, w, h);
  };
  const frame = pixels(a), x = frame.data, y = pixels(b).data;
  for (let i = 0; i < x.length; i += 4) {
    const diff = Math.max(Math.abs(x[i] - y[i]), Math.abs(x[i+1] - y[i+1]), Math.abs(x[i+2] - y[i+2]));
    x[i] = diff * 3;
    x[i+1] = diff * 2 - 100;
    x[i+2] = diff * 2 - 255;
  }
  ctx.putImageData(frame, 0, 0);
}

// A fixed canvas size across steps lets the same renderer serve PNG and video exports.
export function drawGrid(canvas: HTMLCanvasElement, frames: Frame[], tag: string, target: number) {
  const { tr, zh } = useLanguage.getState();
  const columns = Math.min(3, Math.ceil(Math.sqrt(frames.length)));
  const rows = Math.ceil(frames.length / columns);
  const w = Math.min(900, Math.floor(3200 / columns));
  const h = Math.min(640, Math.floor(3800 / rows));
  if (canvas.width !== columns * w) canvas.width = columns * w;
  if (canvas.height !== rows * h + 56) canvas.height = rows * h + 56;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#10211e";
  ctx.font = "bold 24px sans-serif";
  ctx.fillText(tag + (zh ? "   /   目标步 " : "   /   Target step ") + target, 18, 36, canvas.width - 36);
  frames.forEach(({ node, image, step, message }, i) => {
    const x = i % columns * w, y = Math.floor(i / columns) * h + 56;
    ctx.fillStyle = "#163b35";
    ctx.font = "bold 19px sans-serif";
    ctx.fillText(node.model + "   /   " + node.run_name, x + 18, y + 24, w - 36);
    ctx.font = "17px monospace";
    ctx.fillText(node.dataset + "   /   " + (message ? tr(message) : tr("Step") + " " + step), x + 18, y + 48, w - 36);
    if (image) {
      const k = Math.min((w - 36) / image.naturalWidth, (h - 72) / image.naturalHeight);
      const iw = image.naturalWidth * k, ih = image.naturalHeight * k;
      ctx.drawImage(image, x + (w - iw) / 2, y + 56 + (h - 56 - ih) / 2, iw, ih);
    }
  });
}

export function download(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
