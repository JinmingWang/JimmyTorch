import { useLanguage } from "../../language";
import { RunActions } from "../../queue/RunActions";
import { attempt } from "../../state/saves";
import { summaryFor, useRevision } from "../../state/runData";
import { useEffect, useState } from "react";
import {
  deleteRun,
  getDeleteToken,
  openRunFolder,
  saveComments,
  setStarred,
} from "../../api/rest";
import type { RunSummary } from "../../api/rest";
import { findRun, parseKey, useUIStore } from "../../state/uiStore";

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

export function SummaryPanel() {
  const { tr } = useLanguage();
  const selectedKey = useUIStore((s) => s.selectedKey);
  if (!selectedKey) return <div className="summary-empty">{tr("Select a run in the tree to see details.")}</div>;
  return <Details key={selectedKey} selectedKey={selectedKey} />;
}

function Details({selectedKey}: {selectedKey: string}) {
  const { tr, serverLabel } = useLanguage();
  const revision = useRevision([selectedKey], true);
  const node = useUIStore((s) => selectedKey && findRun(s.tree, selectedKey));
  const select = useUIStore((s) => s.select);
  const [summary, setSummary] = useState<RunSummary | null>(null);
  const [draft, setDraft] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [initialComments, setInitialComments] = useState("");
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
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
  }, [selectedKey, revision]);

  if (!summary) return <div className="summary-empty">{error ?? tr("Loading…")}</div>;
  const comments = draft ?? initialComments;
  const current = node || summary.node;
  const protectedRun = current.writer_active ?? ["training", "evaluating"].includes(current.status);
  const dirty = comments !== initialComments;
  const k = parseKey(selectedKey);

  return (
    <div className="summary-panel">
      {error && <div role="alert">{error}</div>}
      <div className="summary-run">
        <div className="summary-run-title" style={{borderLeft: current.color ? `4px solid ${current.color}` : undefined}}>
          {k.run_name}
          {current.starred && <span className="tree-star" title={tr("Starred")}>★</span>}
        </div>
        <div className="summary-run-sub">
          <span>{k.dataset}</span>
          <span> / </span>
          <span>{k.model}</span>
        </div>
        <ProfileResult raw={summary.meta.model_profile} />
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
          value={comments}
          onChange={(e) => setDraft(e.target.value)}
          rows={8}
        />
      </div>

      <div className="summary-section">
        <div className="summary-section-header">{tr("Hyperparameters")}</div>
        <HparamsTable hparams={summary.hparams} />
      </div>

      <div className="summary-section summary-meta">
        <div className="summary-section-header">{tr("Meta")}</div>
        <dl>
          <dt>{tr("status")}</dt><dd>{serverLabel(current.status)}</dd>
          <dt>{tr("run_dir")}</dt><dd className="mono">{current.run_dir}</dd>
          {current.created_at && (
            <>
              <dt>{tr("created")}</dt>
              <dd>{new Date(current.created_at * 1000).toLocaleString()}</dd>
            </>
          )}
          {current.closed_at && (
            <>
              <dt>{tr("closed")}</dt>
              <dd>{new Date(current.closed_at * 1000).toLocaleString()}</dd>
            </>
          )}
        </dl>
      </div>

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
    </div>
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
  return (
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
    </div>
  );
}

function HparamsTable({ hparams }: { hparams: RunSummary["hparams"] }) {
  if (hparams == null) return <div className="summary-empty-inline">—</div>;
  if (typeof hparams === "string") return <pre className="mono summary-code">{hparams}</pre>;
  const entries = Object.entries(hparams);
  if (entries.length === 0) return <div className="summary-empty-inline">—</div>;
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
