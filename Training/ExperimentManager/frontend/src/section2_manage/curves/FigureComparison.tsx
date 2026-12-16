import { useLanguage } from "../../language";
import { figuresFor, useRevision } from "../../state/runData";
import { useEffect, useRef, useState } from "react";
import { type RunNode } from "../../api/rest";
import { keyOf } from "../../state/uiStore";
import { FigureMarker } from "../RunMarker";
import { download, drawDifference, drawGrid, loadFrame, type Frame, type Source } from "./figureFrames";
import "./figureComparison.css";

type Props = { nodes: RunNode[]; tags: string[]; close: () => void };
type Mode = "Grid" | "Wipe" | "Difference";

function Difference({ a, b }: { a: HTMLImageElement; b: HTMLImageElement }) {
  const { tr } = useLanguage();
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => { drawDifference(ref.current!, a, b); }, [a, b]);
  return <canvas ref={ref} aria-label={tr("Absolute pixel difference")} />;
}

function Caption({ frame }: { frame: Frame }) {
  const { tr } = useLanguage();
  return <div className="sync-caption" title={frame.node.path}>
    <FigureMarker node={frame.node} />
    <span>{frame.node.model} / {frame.node.run_name}</span>
    <b>{frame.step != null ? tr("Step") + " " + frame.step.toLocaleString() : "—"}</b>
  </div>;
}

export function FigureComparison({ nodes, tags, close }: Props) {
  const { tr } = useLanguage();
  const dialog = useRef<HTMLDialogElement>(null);
  const revision = useRevision(nodes.map(keyOf));
  const [tag, setTag] = useState(tags[0]);
  const previousTag = useRef(tag);
  const [sources, setSources] = useState<Source[]>([]);
  const [steps, setSteps] = useState<number[]>([]);
  const [index, setIndex] = useState(0);
  const [exact, setExact] = useState(false);
  const [decoded, setDecoded] = useState<{ tag: string; target: number; exact: boolean; frames: Frame[] } | null>(null);
  const [playing, setPlaying] = useState(false);
  const [mode, setMode] = useState<Mode>("Grid");
  const [pair, setPair] = useState([0, 1]);
  const [split, setSplit] = useState(50);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number; width: number; height: number } | null>(null);
  const [recording, setRecording] = useState(false);
  const recorder = useRef<MediaRecorder | null>(null);
  const canvas = useRef<HTMLCanvasElement | null>(null);
  const [error, setError] = useState("");
  const target = steps[index];
  const last = steps.length - 1;
  // A new target must never be recorded with images from the previous step.
  const frames = decoded?.frames ?? [];
  const loading = !sources.length || (target != null &&
    (decoded?.tag !== tag || decoded.target !== target || decoded.exact !== exact));
  const [a, b] = pair.map((i) => frames[i]);
  const canRecord = typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported("video/webm")
    && typeof HTMLCanvasElement.prototype.captureStream === "function";

  useEffect(() => {
    const el = dialog.current!;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    el.showModal();
    return () => {
      if (recorder.current?.state === "recording") recorder.current.stop();
      el.close();
      document.body.style.overflow = overflow;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const changed = previousTag.current !== tag;
    previousTag.current = tag;
    if (changed) {
      setSources([]);
      setSteps([]);
      setDecoded(null);
      setPlaying(false);
    }
    Promise.all(nodes.map(async (node): Promise<Source> => {
      try {
        const result = await figuresFor(node, tag);
        return { node, steps: result.entries.map((e) => e.step).sort((x, y) => x - y) };
      } catch { return { node, steps: [], error: true }; }
    })).then((results) => {
      if (cancelled) return;
      const timeline = [...new Set(results.flatMap((s) => s.steps))].sort((x, y) => x - y);
      setSources(results);
      setSteps(timeline);
      setIndex(current => {
        const selected = timeline.indexOf(steps[current]);
        return changed || current === steps.length - 1 || selected < 0
          ? Math.max(0, timeline.length - 1) : selected;
      });
    });
    return () => { cancelled = true; };
  }, [tag, revision]);

  useEffect(() => {
    if (target == null || !sources.length) return;
    let cancelled = false;
    // Debounce fast scrubbing and swap the entire set together when decoded.
    const timeout = setTimeout(async () => {
      const results = await Promise.all(sources.map((s) => loadFrame(s, tag, target, exact)));
      if (!cancelled) setDecoded({ tag, target, exact, frames: results });
    }, 65);
    return () => { cancelled = true; clearTimeout(timeout); };
  }, [sources, tag, target, exact]);

  useEffect(() => {
    if (loading || !playing || !frames.length) return;
    if (recording) {
      if (!canvas.current) startRecorder();
      else drawGrid(canvas.current, frames, tag, target);
    }
    const timer = setTimeout(() => {
      if (index < last) setIndex(index + 1);
      else {
        setPlaying(false);
        if (recorder.current?.state === "recording") recorder.current.stop();
      }
    }, 550);
    return () => clearTimeout(timer);
  }, [index, last, playing, loading, frames, recording, tag, target]);

  function toggleRecording() {
    if (recording) {
      if (recorder.current?.state === "recording") recorder.current.stop();
      else setRecording(false);
      setPlaying(false);
      return;
    }
    if (index === last) setIndex(0);
    setError("");
    setRecording(true);
    setPlaying(true);
  }

  function startRecorder() {
    const sheet = document.createElement("canvas");
    drawGrid(sheet, frames, tag, target);
    const stream = sheet.captureStream(12);
    const chunks: Blob[] = [];
    try {
      const writer = new MediaRecorder(stream, { mimeType: "video/webm" });
      writer.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
      writer.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        if (chunks.length) download(new Blob(chunks, { type: "video/webm" }), "figure-grid.webm");
        canvas.current = null;
        recorder.current = null;
        setRecording(false);
      };
      writer.onerror = () => { setPlaying(false); setError(tr("Video recording failed.")); };
      writer.start();
      recorder.current = writer;
      canvas.current = sheet;
    } catch {
      stream.getTracks().forEach((track) => track.stop());
      setPlaying(false);
      setRecording(false);
      setError(tr("This browser cannot record the grid."));
    }
  }

  function seek(i: number) {
    setPlaying(false);
    setIndex(i);
  }
  function changeZoom(z: number) {
    setZoom(z);
    setPan({ x: 0, y: 0 });
  }
  const transform = { transform: `translate(${pan.x}%, ${pan.y}%) scale(${zoom})` };
  const aligned = a?.image && b?.image && a.image.naturalWidth === b.image.naturalWidth && a.image.naturalHeight === b.image.naturalHeight;
  return <dialog ref={dialog} className="sync-viewer" aria-label={tr("Compare figures")} onCancel={close}>
    <header>
      <strong>{tr("Compare figures")}</strong>
      <select aria-label={tr("Figure tag")} disabled={recording} value={tag} onChange={(e) => setTag(e.target.value)}>
        {tags.map((t) => <option key={t}>{t}</option>)}
      </select>
      <button onClick={close}>{tr("Close")}</button>
    </header>
    <div className="sync-tools">
      <select aria-label={tr("Comparison mode")} disabled={recording} value={mode} onChange={(e) => { setMode(e.target.value as Mode); changeZoom(1); }}>
        <option value="Grid">{tr("Grid")}</option><option value="Wipe">{tr("Wipe")}</option><option value="Difference">{tr("Difference")}</option>
      </select>
      <label><input type="checkbox" disabled={recording} checked={exact} onChange={(e) => setExact(e.target.checked)} /> {tr("Exact steps only")}</label>
      <label>{tr("Zoom")} <input aria-label={tr("Shared zoom")} type="range" min="1" max="5" step=".25" value={zoom} onChange={(e) => changeZoom(+e.target.value)} /></label>
      <button onClick={() => changeZoom(1)}>{tr("Fit")}</button>
      {mode === "Grid" && <>
        <button disabled={loading || !frames.length} onClick={() => {
          const sheet = document.createElement("canvas");
          drawGrid(sheet, frames, tag, target);
          sheet.toBlob((blob) => { if (blob) download(blob, `figure-grid-${target}.png`); });
        }}>{tr("Save grid PNG")}</button>
        {canRecord && <button disabled={!recording && (loading || last < 1 || !frames.length)}
          title={index === last ? tr("Record the entire timeline") : tr("Record from here to the end")} onClick={toggleRecording}>{recording ? tr("Stop & save") : tr("Record grid")}</button>}
      </>}
    </div>
    {mode !== "Grid" && <div className="sync-tools">
      {pair.map((value, i) => <select key={i} aria-label={i ? tr("Second run") : tr("First run")} value={value}
        onChange={(e) => setPair(pair.map((v, j) => i === j ? +e.target.value : v))}>
        {nodes.map((n, j) => <option key={j} value={j} disabled={pair[1-i] === j}>{n.model} / {n.run_name}</option>)}
      </select>)}
      {mode === "Difference" && <small>{tr("Pixel difference for aligned images · black is equal, brighter is larger")}</small>}
    </div>}
    <div className="sync-content" data-zoomed={zoom > 1}
      onPointerDown={(e) => {
        const stage = (e.target as Element).closest(".sync-image");
        if (zoom <= 1 || !stage || e.target instanceof HTMLInputElement) return;
        const { width, height } = stage.getBoundingClientRect();
        drag.current = { width, height, x: e.clientX / width * 100 - pan.x, y: e.clientY / height * 100 - pan.y };
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!drag.current) return;
        const { width, height, x, y } = drag.current;
        const limit = (zoom - 1) * 50;
        const clamp = (n: number) => Math.min(limit, Math.max(-limit, n));
        setPan({ x: clamp(e.clientX / width * 100 - x), y: clamp(e.clientY / height * 100 - y) });
      }}
      onLostPointerCapture={() => { drag.current = null; }}>
      {mode === "Grid" ? <div className="sync-grid">
        {frames.map((f) => <article key={keyOf(f.node)}>
          <Caption frame={f} />
          <div className="sync-image">{f.image ? <img draggable={false} src={f.image.src} style={transform} alt={f.node.run_name} /> : f.message && tr(f.message)}</div>
        </article>)}
      </div> : a && b && <article className="sync-pair">
        <Caption frame={a} /><Caption frame={b} />
        <div className="sync-image">
          {!a.image || !b.image ? tr("Both runs need an image at this step.") :
            mode === "Difference" ? aligned ? <div className="sync-layer" style={transform}><Difference a={a.image} b={b.image} /></div> :
              tr("Different image sizes. Choose matching images.") :
            <>
              <img draggable={false} style={transform} src={b.image.src} alt={b.node.run_name} />
              <div className="sync-layer" style={{ clipPath: `inset(0 ${100-split}% 0 0)` }}>
                <img draggable={false} style={transform} src={a.image.src} alt={a.node.run_name} />
              </div>
              <div className="sync-divider" style={{ left: split + "%" }} />
              <input className="sync-wipe" aria-label={tr("Wipe position")} type="range" value={split} onChange={(e) => setSplit(+e.target.value)} />
            </>}
        </div>
      </article>}
      {loading && <span className="sync-loading">{tr("Loading…")}</span>}
      {!loading && !frames.length && <p>{tr("No saved images available.")}</p>}
    </div>
    <footer>
      <button disabled={last < 1 || recording} onClick={() => {
        if (!playing && index === last) setIndex(0);
        setPlaying(!playing);
      }}>{playing ? tr("Pause") : tr("Play")}</button>
      <button aria-label={tr("Previous step")} disabled={recording || !index} onClick={() => seek(index - 1)}>‹</button>
      <input aria-label={tr("Shared figure step")} type="range" min={0} max={Math.max(0, last)} disabled={recording || last < 1}
        value={index} aria-valuetext={String(target)} onChange={(e) => seek(+e.target.value)} />
      <button aria-label={tr("Next step")} disabled={recording || index >= last} onClick={() => seek(index + 1)}>›</button>
      <b>{tr("Target")} {target?.toLocaleString() ?? "—"}</b>
      <small>{error || (exact ? tr("Exact matches") : tr("Nearest saved step"))}</small>
    </footer>
  </dialog>;
}
