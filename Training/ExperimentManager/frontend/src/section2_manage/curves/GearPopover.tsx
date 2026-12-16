import { useLanguage } from "../../language";
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { useUIStore } from "../../state/uiStore";
import { SKIP_COUNTS } from "./downsample";

function CurvePopover({ kind, title, button, children }: {
  kind: "gear" | "skip";
  title: string;
  button: ReactNode;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLSpanElement | null>(null);
  const popover = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    if (!open) return;
    const place = () => {
      if (!ref.current || !popover.current) return;
      const anchor = ref.current.getBoundingClientRect();
      const menu = popover.current;
      const right = Math.min(window.innerWidth - 12, Math.max(menu.offsetWidth + 12, anchor.right));
      menu.style.right = `${anchor.right - right}px`;
      const above = anchor.bottom + menu.offsetHeight + 12 > window.innerHeight && anchor.top > menu.offsetHeight + 12;
      menu.style.top = above ? "auto" : "";
      menu.style.bottom = above ? "calc(100% + 6px)" : "";
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onDocDown = (e: PointerEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener("pointerdown", onDocDown);
    return () => window.removeEventListener("pointerdown", onDocDown);
  }, [open]);

  return (
    <span className="curve-popover-wrap" ref={ref}
      onBlur={(e) => { if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setOpen(false); }}
      onKeyDown={(e) => {
        if (open && e.key === "Escape") {
          setOpen(false);
          ref.current?.querySelector("button")?.focus();
        }
      }}>
      <button
        type="button"
        className={`curve-btn ${kind}-btn`}
        onClick={() => setOpen((v) => !v)}
        title={title}
        aria-label={kind === "gear" ? title : undefined}
        aria-expanded={open}
      >
        {button}
      </button>
      {open && (
        <div className={`curve-popover ${kind}-popover`} ref={popover}>
          {children}
        </div>
      )}
    </span>
  );
}

export function SkipPopover({ tag, count }: { tag: string; count: number }) {
  const { tr, zh } = useLanguage();
  const setSkipInitial = useUIStore((s) => s.setSkipInitial);
  const index = SKIP_COUNTS.indexOf(count);
  const last = SKIP_COUNTS.length - 1;
  const choose = (i: number) => setSkipInitial(tag, SKIP_COUNTS[i]);

  return (
    <CurvePopover kind="skip" title={tr("Skip initial plotted points per run")} button={`${tr("Skip")} ${count}`}>
      <div className="skip-heading">
        <label htmlFor={`skip-${tag}`}>{tr("Skip plotted points")}</label>
        <button type="button" aria-label={tr("Previous skip value")} disabled={index === 0}
          onClick={() => choose(index - 1)}>−</button>
        <output htmlFor={`skip-${tag}`}>{count}</output>
        <button type="button" aria-label={tr("Next skip value")} disabled={index === last}
          onClick={() => choose(index + 1)}>+</button>
      </div>
      <input
        id={`skip-${tag}`}
        type="range"
        min={0}
        max={last}
        step={1}
        value={index}
        aria-valuetext={zh ? `每次运行跳过 ${count} 个点` : `${count} ${count === 1 ? "point" : "points"} per run`}
        onChange={(e) => choose(e.currentTarget.valueAsNumber)}
      />
      <div className="skip-ticks" aria-hidden="true">
        {SKIP_COUNTS.map((n) => <span key={n} className={n === count ? "active" : ""}>
          {[0, 5, 20, 100, 200].includes(n) ? n : null}
        </span>)}
      </div>
    </CurvePopover>
  );
}

export function GearPopover({ tag }: { tag: string }) {
  const { tr } = useLanguage();
  const smoothing = useUIStore((s) => s.smoothing[tag] ?? 0);
  const setSmoothing = useUIStore((s) => s.setSmoothing);
  const xlim = useUIStore((s) => s.xlim[tag] ?? [null, null]);
  const setXlim = useUIStore((s) => s.setXlim);
  const ylim = useUIStore((s) => s.ylim[tag] ?? [null, null]);
  const setYlim = useUIStore((s) => s.setYlim);
  const logScale = useUIStore((s) => s.logScale[tag] ?? false);
  const setLogScale = useUIStore((s) => s.setLogScale);

  return (
    <CurvePopover kind="gear" title={tr("Curve settings")} button="⚙">
      <div className="gear-row">
        <label className="gear-label" htmlFor={`sm-${tag}`}>{tr("Smoothing")}</label>
        <input
          id={`sm-${tag}`}
          type="range"
          min={0}
          max={0.99}
          step={0.01}
          value={smoothing}
          onChange={(e) => setSmoothing(tag, Number(e.target.value))}
        />
        <span className="gear-value">{smoothing.toFixed(2)}</span>
      </div>

      <RangeRow
        label={tr("X range")}
        value={xlim}
        onChange={(a, b) => setXlim(tag, a, b)}
      />
      <RangeRow
        label={tr("Y range")}
        value={ylim}
        onChange={(a, b) => setYlim(tag, a, b)}
      />

      <div className="gear-row gear-row-toggle">
        <label className="gear-label" htmlFor={`log-${tag}`}>{tr("Log scale (y)")}</label>
        <input
          id={`log-${tag}`}
          type="checkbox"
          checked={logScale}
          onChange={(e) => setLogScale(tag, e.target.checked)}
        />
      </div>
    </CurvePopover>
  );
}

function RangeRow({
  label,
  value,
  onChange,
}: {
  label: string;
  value: [number | null, number | null];
  onChange: (min: number | null, max: number | null) => void;
}) {
  const { tr } = useLanguage();
  const [a, b] = value;
  const parse = (s: string): number | null => {
    const t = s.trim();
    if (t === "") return null;
    const n = Number(t);
    return isFinite(n) ? n : null;
  };
  return (
    <div className="gear-row">
      <label className="gear-label">{label}</label>
      <input
        className="gear-num"
        placeholder={tr("auto")}
        defaultValue={a == null ? "" : String(a)}
        onBlur={(e) => onChange(parse(e.target.value), b)}
        onKeyDown={(e) => { if (e.key === "Enter") (e.currentTarget as HTMLInputElement).blur(); }}
      />
      <input
        className="gear-num"
        placeholder={tr("auto")}
        defaultValue={b == null ? "" : String(b)}
        onBlur={(e) => onChange(a, parse(e.target.value))}
        onKeyDown={(e) => { if (e.key === "Enter") (e.currentTarget as HTMLInputElement).blur(); }}
      />
    </div>
  );
}
