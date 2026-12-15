import { useEffect, useRef, useState, type ReactNode } from "react";
import { changeQueue, jobTitle, useQueue, type Entry, type Field, type Job } from "./state";
import { request } from "../api/request";

export function Dialog({ title, close, children }: { title: string; close(): void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return <dialog className="queue-dialog" ref={ref} onCancel={close} aria-label={title}>
    <div className="queue-heading"><h3>{title}</h3>
      <button type="button" aria-label="Close" onClick={close}>×</button>
    </div>
    {children}
  </dialog>;
}

export function LogViewer({ job, close }: { job: Job; close(): void }) {
  const [text, setText] = useState("Loading…");
  const [tick, setTick] = useState(0);
  const log = useRef<HTMLPreElement>(null);
  useEffect(() => {
    let cancelled = false;
    request("/api/queue/" + job.id + "/log").then(r => r.text())
      .then(t => { if (!cancelled) setText(t || "No output yet."); })
      .catch(e => { if (!cancelled) setText(String(e)); });
    return () => { cancelled = true; };
  }, [job.id, tick]);
  useEffect(() => { if (log.current) log.current.scrollTop = log.current.scrollHeight; }, [text]);
  return <Dialog title={"Log · " + jobTitle(job)} close={close}>
    {job.error && <p role="alert">{job.error}</p>}
    <pre ref={log}>{text}</pre>
    <div className="queue-footer"><small>{job.log_path}</small>
      <button onClick={() => setTick(t => t + 1)}>Refresh</button></div>
  </Dialog>;
}

function display(value: unknown): string {
  if (value == null) return "";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

function parse(field: Field, text: string) {
  if (field.nullable && text === "") return null;
  if (field.kind === "bool") return text === "true";
  if (field.kind === "int" || field.kind === "float") {
    const n = Number(text);
    if (!text.trim() || !Number.isFinite(n) || (field.kind === "int" && !Number.isSafeInteger(n))) {
      throw new Error("Check the number for " + field.name);
    }
    return n;
  }
  if (field.kind === "json" || field.kind === "tuple" || field.kind === "auto") {
    if (field.kind === "auto" && ["run_name", "dir_name", "comments"].includes(field.name)) return text;
    try { return JSON.parse(text); } catch {
      if (field.kind !== "auto") throw new Error("Use valid JSON for " + field.name);
    }
  }
  return text;
}

export type Editor = { action: "add" | "duplicate" | "update"; job?: Job };

export function JobEditor({ editor, close }: { editor: Editor; close(): void }) {
  const { data, busy } = useQueue();
  const { job, action } = editor;
  const [entryId, setEntry] = useState(job?.entry || data?.entries[0]?.id);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const entry = data?.entries.find(e => e.id === entryId);
  const title = { add: "Add training", duplicate: "Duplicate training", update: "Edit training" }[action];
  const latest = data?.jobs.find(j => j.id === job?.id);
  const stale = (action === "update" && latest?.status !== "pending") ||
    (latest && job && JSON.stringify(latest.kwargs) !== JSON.stringify(job.kwargs));

  async function save(entry: Entry) {
    setError("");
    try {
      const kwargs = Object.fromEntries(entry.fields.filter(f => Object.hasOwn(draft, f.name)).map(f => [f.name, parse(f, draft[f.name])]));
      const source = job ? { job: job.id } : { entry: entry.id };
      await changeQueue({ action, ...source, kwargs }, data!.revision);
      close();
    } catch (e) { setError(String(e)); }
  }

  const primary = (f: Field) => f.required || ["run_name", "dir_name", "comments"].includes(f.name) ||
    (job && JSON.stringify(job.kwargs[f.name]) !== JSON.stringify(f.default));
  const more = entry?.fields.filter(f => !primary(f)) ?? [];
  function input(f: Field) {
    const initial = job ? job.kwargs[f.name] : f.default;
    const value = Object.hasOwn(draft, f.name) ? draft[f.name] : display(initial);
    const set = (text: string) => setDraft({ ...draft, [f.name]: text });
    const number = f.kind === "int" || f.kind === "float";
    const props = { value, required: f.required && !f.nullable, "aria-label": f.name };
    return <label className={"queue-field" + (f.name === "comments" ? " wide" : "")} key={f.name}>
      <span>{f.name}{props.required && <b> *</b>}</span>
      {f.kind === "bool" ? <select {...props} onChange={e => set(e.target.value)}>
        {f.nullable && <option value="">Default</option>}<option value="true">True</option><option value="false">False</option>
      </select> : f.name === "comments" ?
        <textarea {...props} rows={3} onChange={e => set(e.target.value)} /> :
        <input {...props} type={number ? "number" : "text"} step={f.kind === "int" ? 1 : "any"}
          placeholder={f.nullable ? "Optional" : ""} onChange={e => set(e.target.value)} />}
    </label>;
  }

  return <Dialog title={title} close={close}>
    {!entry ? <div className="queue-empty">
      Register a training function from your project directory. Submitting your first job in Python also registers it.
      <pre>{"from Training import TrainingQueue\nfrom main import train\n\nTrainingQueue().register(train)"}</pre>
      <small>For an embedded checkout, import from JimmyTorch.Training.</small>
    </div> : <form onSubmit={e => { e.preventDefault(); void save(entry); }}>
      <label className="queue-field">Training function
        <select value={entry.id} disabled={!!job || busy} onChange={e => {
          setEntry(e.target.value); setDraft({}); setError("");
        }}>
          {data!.entries.map(e => <option key={e.id} value={e.id}>
            {e.module}.{e.function}{data!.entries.length > 1 ? " · " + e.cwd : ""}
          </option>)}
        </select>
      </label>
      <small>Project · {entry.cwd}</small>
      <div className="queue-fields">{entry.fields.filter(primary)
        .sort((a, b) => Number(a.name === "comments") - Number(b.name === "comments")).map(input)}</div>
      {!!more.length && <details key={entry.id}><summary>Optional parameters ({more.length})</summary>
        <div className="queue-fields">{more.map(input)}</div>
      </details>}
      {stale && <p role="alert">This job changed or started. Close this form and review the latest job before editing.</p>}
      {error && <p role="alert">{error}</p>}
      <div className="queue-footer"><small>{action === "update" ? "Keeps its current position" :
        data?.paused ? "Queue is paused" : "Starts automatically when available"}</small>
        <button type="submit" className="q-primary" disabled={busy || stale}>{action === "update" ? "Save changes" : "Add to queue"}</button>
      </div>
    </form>}
  </Dialog>;
}
