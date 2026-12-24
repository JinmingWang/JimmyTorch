import { useLanguage } from "../../language";
import { RunActions } from "../../queue/RunActions";
import { attempt } from "../../state/saves";
import { summaryFor, useRevision } from "../../state/runData";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  deleteRun,
  getDeleteToken,
  openRunFolder,
  saveComments,
  setColor,
  setStarred,
} from "../../api/rest";
import type { RunNode, RunSummary } from "../../api/rest";
import { markers, selectRunStyles } from "../../state/runMarkers";
import { findRun, parseKey, useUIStore } from "../../state/uiStore";
import { MarkerPicker } from "./MarkerPicker";
import { infoSections, parameterRows, runDuration, type InfoSection } from "./runInfo";

function ProfileResult({ raw }: { raw?: string }) {
  const { tr } = useLanguage();
  if (!raw) return null;
  try {
    const profile = JSON.parse(raw);
    if (typeof profile?.error === "string") {
      return <div className="queue-warning">{tr("Profile failed ·")} {profile.error}</div>;
    }
    if (typeof profile?.forward_flops === "number") {
      return <div className="summary-run-sub">{tr("Forward FLOPs ·")} {profile.forward_flops.toLocaleString()}
        {typeof profile.forward_macs === "number" && <> · MACs · {profile.forward_macs.toLocaleString()}</>}
      </div>;
    }
  } catch { /* Legacy run without a structured profile. */ }
  return null;
}

export function SummaryPanel({ open }: { open: boolean }) {
  const selectedKey = useUIStore((s) => s.selectedKey);
  const [section, setSection] = useState<InfoSection>("meta");
  if (!selectedKey) return null;
  return <Details key={selectedKey} open={open} selectedKey={selectedKey} section={section} onSection={setSection} />;
}

function Details({ open, selectedKey, section, onSection }: {
  open: boolean;
  selectedKey: string;
  section: InfoSection;
  onSection: (value: InfoSection) => void;
}) {
  const { tr } = useLanguage();
  const revision = useRevision([selectedKey], true);
  const node = useUIStore((s) => findRun(s.tree, selectedKey));
  const style = useUIStore((s) => selectRunStyles(s).get(selectedKey));
  const automatic = useUIStore((s) => !markers.includes(s.markerOverrides[selectedKey]));
  const setRunMarker = useUIStore((s) => s.setRunMarker);
  const select = useUIStore((s) => s.select);
  const [summary, setSummary] = useState<RunSummary | null>(null);
  const [draft, setDraft] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [initialComments, setInitialComments] = useState("");
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const controls = useRef<HTMLDivElement>(null);
  const loaded = open && summary !== null;
  useLayoutEffect(() => {
    const header = controls.current;
    const pane = header?.parentElement;
    if (!header || !pane) return;
    // A tall comments editor or a short screen must never cover the fields.
    // Allow just enough of the header to scroll away to leave room for them.
    const observer = new ResizeObserver(() => {
      header.style.top = Math.min(0, pane.clientHeight - header.offsetHeight - 120) + "px";
    });
    observer.observe(header);
    observer.observe(pane);
    return () => observer.disconnect();
  }, [loaded]);
  useLayoutEffect(() => {
    const pane = controls.current?.parentElement;
    if (pane) pane.scrollTop = 0;
  }, [loaded, section]);

  useEffect(() => {
    if (!open) return;
    setError(null);

    let cancelled = false;
    void (async () => {
      try {
        const s = await summaryFor(selectedKey);
        if (cancelled) return;
        setSummary(s);
        const c = s.meta.comments ?? "";
        setInitialComments(c);
      } catch (e) {
        if (!cancelled) setError(String(e));
      }
    })();
    return () => { cancelled = true; };
  }, [open, selectedKey, revision]);

  if (!open) return null;
  if (!summary) return <div className="summary-empty">{error ?? tr("Loading…")}</div>;
  const comments = draft ?? initialComments;
  const current = node || summary.node;
  const protectedRun = current.writer_active ?? ["training", "evaluating"].includes(current.status);
  const dirty = comments !== initialComments;
  const k = parseKey(selectedKey);

  const header = (
    <div className="summary-panel" ref={controls}>
      {error && <div role="alert">{error}</div>}
      <div className="summary-run">
        <div className="summary-run-heading">
          <div className="summary-run-title">{k.run_name}</div>
          {style && (
            <MarkerPicker
              {...style}
              runName={k.run_name}
              automatic={automatic}
              onMarkerChange={(marker) => setRunMarker(selectedKey, marker)}
              onChange={(color) => void attempt(() => setColor(k.dataset, k.model, k.run_name, color))}
            />
          )}
        </div>
        <div className="summary-run-sub">
          <span>{k.dataset}</span>
          <span> / </span>
          <span>{k.model}</span>
        </div>
      </div>

      <div className="summary-actions">
        <button
          type="button"
          onClick={() => void attempt(() => setStarred(k.dataset, k.model, k.run_name, !current.starred))}
        >
          {current.starred ? tr("★ Unstar") : tr("☆ Star")}
        </button>
        <button
          type="button"
          onClick={() => void attempt(() => openRunFolder(k.dataset, k.model, k.run_name))}
        >
          {tr("📁 Open Folder")}
        </button>
        <button
          type="button"
          onClick={() => {
            const url = `/arch/${encodeURIComponent(k.dataset)}/${encodeURIComponent(k.model)}/${encodeURIComponent(k.run_name)}`;
            window.open(url, "_blank", "noopener");
          }}
          disabled={!current.has_arch}
        >
          {tr("🏛 Architecture")}
        </button>
        <button
          type="button"
          className="btn-danger"
          disabled={protectedRun}
          title={protectedRun ? tr("Cannot delete while the trainer owns this run") : undefined}
          onClick={() => setConfirming(true)}
        >
          {tr("🗑 Delete")}
        </button>
        {summary.meta.queue_job_id && <RunActions key={summary.meta.queue_job_id} id={summary.meta.queue_job_id} />}
      </div>

      <div className="summary-section">
        <div className="summary-section-header">
          <span>{tr("Comments")}</span>
          {dirty && (
            <span className="summary-actions-inline">
              <button
                type="button"
                disabled={saving}
                onClick={async () => {
                  setSaving(true);
                  try {
                    await saveComments(k.dataset, k.model, k.run_name, comments);
                    setInitialComments(comments);
                    setDraft(prev => prev === comments ? null : prev);
                    setError(null);
                  } catch (e) {
                    setError(String(e));
                  } finally {
                    setSaving(false);
                  }
                }}
              >
                {tr("Save")}
              </button>
              <button
                type="button"
                onClick={() => setDraft(null)}
              >
                {tr("Cancel")}
              </button>
            </span>
          )}
        </div>
        <textarea
          aria-label={tr("Comments")}
          value={comments}
          onChange={(e) => setDraft(e.target.value)}
          rows={2}
        />
      </div>

      <label className="summary-section-header summary-picker">
        {tr("Section")}
        <select value={section} onChange={(e) => onSection(e.target.value as InfoSection)}>
          {Object.entries(infoSections).map(([key, name]) => (
            <option value={key} key={key}>{tr(name)}</option>
          ))}
        </select>
      </label>
    </div>
  );

  return (
    <>
      {header}
      {section === "meta" ? (
        <div className="summary-meta">
          <Metadata node={current} active={protectedRun} />
          <ProfileResult raw={summary.meta.model_profile} />
        </div>
      ) : (
        <HparamsTable entries={parameterRows(summary, section)} />
      )}

      {confirming && !protectedRun && (
        <DeleteConfirm
          runKey={k}
          onCancel={() => setConfirming(false)}
          onDeleted={() => {
            setConfirming(false);
            select(null);
          }}
        />
      )}
    </>
  );
}

function Metadata({ node, active }: { node: RunNode; active: boolean }) {
  const { tr, serverLabel } = useLanguage();
  const ticking = active && node.closed_at == null && node.created_at != null;
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!ticking) return;
    const timer = window.setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => window.clearInterval(timer);
  }, [ticking]);
  const timestamp = (value: number | null) => value == null ? "—" : new Date(value * 1000).toLocaleString();
  return (
    <dl>
      <dt>{tr("status")}</dt><dd>{serverLabel(node.status)}</dd>
      <dt>{tr("created")}</dt><dd>{timestamp(node.created_at)}</dd>
      <dt>{tr("closed")}</dt><dd>{timestamp(node.closed_at)}</dd>
      <dt>{tr("duration")}</dt><dd>{runDuration(node, ticking ? now : null)}</dd>
      <dt>{tr("run_dir")}</dt><dd className="mono">{node.run_dir}</dd>
    </dl>
  );
}

function DeleteConfirm({
  runKey,
  onCancel,
  onDeleted,
}: {
  runKey: { dataset: string; model: string; run_name: string };
  onCancel: () => void;
  onDeleted: () => void;
}) {
  const { tr } = useLanguage();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  return createPortal(
    <div className="fullscreen-overlay" onClick={onCancel}>
      <div className="confirm-dialog" onClick={(e) => e.stopPropagation()}>
        <div className="confirm-title">{tr("Delete run?")}</div>
        <div className="confirm-body">
          {tr("This permanently removes")} <br />
          <code className="mono">{runKey.dataset}/{runKey.model}/{runKey.run_name}</code>
          <br /> {tr("and all its files (checkpoints, logs, figures).")}
        </div>
        {err && <div className="confirm-error">{err}</div>}
        <div className="confirm-actions">
          <button type="button" onClick={onCancel} disabled={busy}>{tr("Cancel")}</button>
          <button
            type="button"
            className="btn-danger"
            disabled={busy}
            onClick={async () => {
              setBusy(true); setErr(null);
              try {
                const tok = await getDeleteToken(runKey.dataset, runKey.model, runKey.run_name);
                const r = await deleteRun(runKey.dataset, runKey.model, runKey.run_name, tok);
                if (!r.ok) throw new Error(`${tr("Delete failed")} (${r.status})`);
                onDeleted();
              } catch (e) {
                setErr(String(e));
                setBusy(false);
              }
            }}
          >
            {busy ? tr("Deleting…") : tr("Delete")}
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}

function HparamsTable({ entries }: { entries: [string, unknown][] }) {
  const { tr } = useLanguage();
  if (entries.length === 0) return <div className="summary-empty-inline">{tr("No recorded fields")}</div>;
  return (
    <div className="hparams-cards">
      {entries.map(([k, v]) => (
        <div key={k} className="hparams-card">
          <div className="hparams-card-title">{k}</div>
          <div className="hparams-card-value mono">{formatValue(v)}</div>
        </div>
      ))}
    </div>
  );
}

function formatValue(v: unknown): string {
  if (v == null) return "—";
  if (typeof v === "string" || typeof v === "number" || typeof v === "boolean") return String(v);
  try { return JSON.stringify(v); } catch { return String(v); }
}
