import { useLanguage } from "../language";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { changeQueue, findEntry, jobTitle, useQueue, type Entry, type Field, type Job, type Template } from "./state";
import { request } from "../api/request";
import { display, parse } from "./fields";
import { ExperimentForm } from "./ExperimentForm";

export function Dialog({ title, project, controls, close, children }: {
  title: string; project?: string; controls?: ReactNode; close(): void; children: ReactNode;
}) {
  const { tr } = useLanguage();
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return <dialog className="queue-dialog" ref={ref} onCancel={close} aria-label={title}>
    <div className="queue-heading">
      <h3>{title}</h3>
      {controls}
      {project && <span className="queue-project" title={project}>{project}</span>}
      <button type="button" aria-label={tr("Close")} onClick={close}>×</button>
    </div>
    {children}
  </dialog>;
}

export function LogViewer({ job, close }: { job: Job; close(): void }) {
  const { tr } = useLanguage();
  const [text, setText] = useState(tr("Loading…"));
  const [tick, setTick] = useState(0);
  const log = useRef<HTMLPreElement>(null);
  useEffect(() => {
    let cancelled = false;
    request("/api/queue/" + job.id + "/log").then(r => r.text())
      .then(t => { if (!cancelled) setText(t || tr("No output yet.")); })
      .catch(e => { if (!cancelled) setText(String(e)); });
    return () => { cancelled = true; };
  }, [job.id, tick]);
  useEffect(() => { if (log.current) log.current.scrollTop = log.current.scrollHeight; }, [text]);
  return <Dialog title={tr("Terminal Log · ") + jobTitle(job)} close={close}>
    {job.error && <p role="alert">{job.error}</p>}
    <pre ref={log}>{text}</pre>
    <div className="queue-footer"><small>{job.log_path}</small>
      <button onClick={() => setTick(t => t + 1)}>{tr("Refresh")}</button></div>
  </Dialog>;
}

export type Editor = { action: "add" | "duplicate" | "update" | "template"; job?: Job; template?: Template };

export function JobEditor({ editor, close }: { editor: Editor; close(): void }) {
  const { tr } = useLanguage();
  const { data, busy } = useQueue();
  const { job, action, template } = editor;
  const editing = action === "template";
  const [saving, setSaving] = useState(editing);
  const [name, setName] = useState(editing ? template?.name ?? "" : "");
  const [version] = useState(data?.template_version);
  const [source, setSource] = useState(template);
  const initial = job?.kwargs ?? source?.kwargs;
  const [entryId, setEntry] = useState(job?.entry || (template?.entry !== data?.experiment?.id && template?.entry) || data?.entries[0]?.id);
  const [draft, setDraft] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const entry = job ? findEntry(data, job.entry) : data?.entries.find(e => e.id === entryId);
  const [useFunction, setUseFunction] = useState(!!template && template.entry !== data?.experiment?.id);
  const [original] = useState(data?.experiment);
  const experiment = job ? (entry?.experiment ? entry : undefined) : useFunction ? undefined : original;
  const changed = (!job && !!experiment && experiment.id !== data?.experiment?.id) ||
    ((saving || !!source) && version !== data?.template_version);
  const canSave = !!version && (experiment ? experiment.id === data?.experiment?.id : entry?.id.startsWith("file-"));
  function loadTemplate(value: string) {
    const selected = data?.templates?.find(t => t.name === value);
    setSource(selected);
    const fn = !!selected && selected.entry !== original?.id;
    setUseFunction(fn);
    if (fn) setEntry(selected.entry);
    setDraft({}); setError("");
  }
  const projects = new Set(data?.entries.map(e => e.cwd));
  const title = { template: template ? tr("Edit template") : tr("New template"), add: tr("Add training"), duplicate: tr("Duplicate training"), update: tr("Edit training") }[action];
  const latest = data?.jobs.find(j => j.id === job?.id);
  const stale = (action === "update" && latest?.status !== "pending") ||
    (latest && job && JSON.stringify(latest.kwargs) !== JSON.stringify(job.kwargs));

  async function save(entry: Entry, config?: Record<string, unknown>) {
    setError("");
    try {
      const kwargs = config ?? Object.fromEntries(entry.fields
        .filter(f => (!job && f.required) || Object.hasOwn(draft, f.name) || (initial && Object.hasOwn(initial, f.name)))
        .map(f => [f.name, parse(f, draft[f.name] ?? display(initial && Object.hasOwn(initial, f.name) ? initial[f.name] : f.default))]));
      const target = job ? { job: job.id } : { entry: entry.id };
      await changeQueue(saving ? { action: "save_template", name, version, entry: entry.id,
        original: editing ? template?.name ?? null : null, kwargs } : { action, ...target, kwargs }, data!.revision);
      close();
    } catch (e) { setError(String(e)); }
  }

  const primary = (f: Field) => f.required || ["run_name", "dir_name", "comments"].includes(f.name) ||
    (initial && Object.hasOwn(initial, f.name) && JSON.stringify(initial[f.name]) !== JSON.stringify(f.default));
  const rank = (f: Field) => f.name === "comments" ? 2 : ["run_name", "dir_name"].includes(f.name) ? 0 : 1;
  const more = entry?.fields.filter(f => !primary(f)) ?? [];
  function input(f: Field) {
    const base = initial && Object.hasOwn(initial, f.name) ? initial[f.name] : f.default;
    const value = Object.hasOwn(draft, f.name) ? draft[f.name] : display(base);
    const set = (text: string) => setDraft({ ...draft, [f.name]: text });
    const number = f.kind === "int" || f.kind === "float";
    const choices = f.choices ?? (f.kind === "bool" ? [true, false] : null);
    const props = { value, required: f.required && !f.nullable && !(saving && ["comments", "dir_name", "run_name"].includes(f.name)), "aria-label": f.name };
    return <label className={"queue-field" + (f.name === "comments" ? " wide" : "")} key={f.name}>
      <span>{f.name}{props.required && <b> *</b>}</span>
      {choices ? <select {...props} onChange={e => set(e.target.value)}>
        {(f.nullable || f.required) && <option value="">{f.nullable ? tr("Default") : tr("Choose…")}</option>}
        {choices.map(v => <option key={String(v)} value={String(v)}>
          {typeof v === "boolean" ? (v ? "True" : "False") : String(v)}
        </option>)}
      </select> : f.name === "comments" ?
        <textarea {...props} rows={2} onChange={e => set(e.target.value)} /> :
        <input {...props} type={number ? "number" : "text"} step={f.kind === "int" ? 1 : "any"}
          placeholder={f.nullable ? tr("Optional") : ""} onChange={e => set(e.target.value)} />}
    </label>;
  }

  const controls = <>
    {!job && original && !!data?.entries.length &&
    <div className="queue-mode" role="group" aria-label={tr("Training entry")}>
      <button type="button" aria-pressed={!useFunction} onClick={() => { if (useFunction) loadTemplate(""); }}>
        {tr("Experiment")}
      </button>
      <button type="button" aria-pressed={useFunction} onClick={() => { if (!useFunction) { loadTemplate(""); setUseFunction(true); } }}>
        train()
      </button>
    </div>}
    {action === "add" && !saving && !!data?.templates?.length &&
      <select aria-label={tr("Training template")} className="template-picker" value={source?.name ?? ""}
        onChange={e => loadTemplate(e.target.value)}>
        <option value="">{tr("No template")}</option>
        {data.templates.map(t => <option key={t.name} disabled={!!t.error} value={t.name}>{t.name}</option>)}
      </select>}
    {saving && <label className="template-name">{tr("Template Name")}
      <input required maxLength={100} autoFocus placeholder={tr("Name this template")} aria-label={tr("Template Name")}
        value={name} onChange={e => setName(e.target.value)} /></label>}
  </>;

  const footer = <>
    {changed && <p role="alert">{tr("Settings or templates changed. Reopen the form to refresh.")}</p>}
    {stale && <p role="alert">{tr("This job changed or started. Close this form and review the latest job before editing.")}</p>}
    {error && <p role="alert">{error}</p>}
    <div className="queue-footer"><small>{saving ? tr("Saves settings only · Run name and comments optional") : action === "update" ? tr("Keeps its current position") :
      data?.paused ? tr("Queue is paused") : tr("Starts automatically when available")}</small>
      {!editing && canSave && <button type="button" onClick={() => { setSaving(!saving); setError(""); }}>
        {saving ? tr("Back to training") : tr("Save as template")}
      </button>}
      <button type="submit" className="q-primary" disabled={busy || stale || changed || (saving && (!name.trim() || !canSave))}>
        {saving ? tr("Save template") : action === "update" ? tr("Save changes") : tr("Add to queue")}
      </button>
    </div>
  </>;

  return <Dialog title={title} project={(experiment ?? entry)?.cwd} controls={controls} close={close}>
    {experiment ? <ExperimentForm key={source?.name} entry={experiment} initial={initial} template={saving} submit={values => save(experiment, values)}
      onError={setError}>{footer}</ExperimentForm> : !entry ? <div className="queue-empty">
      {entryId ? <div role="alert">{error || tr("Training function changed. Reopen the form to refresh.")}</div> : <>
        {tr("Define a top-level")} <code>train</code> {tr("in a Python file in the project root, then reopen Add training.")}
        <pre>{"def train(run_name: str, *, comments: str, epochs=10):\n    ..."}</pre>
        <small>{tr("Other entry points can use TrainingQueue().register(train) in Python.")}</small>
      </>}
    </div> : <form onSubmit={e => { e.preventDefault(); void save(entry); }}>
      <div className="queue-fields">
        <label className="queue-field">{tr("Training function")}
          {job ? <input readOnly value={job.function} title={job.function} /> :
            <select value={entry.id} disabled={busy} title={entry.module + "." + entry.function} onChange={e => {
              setEntry(e.target.value); setSource(undefined); setDraft({}); setError("");
            }}>
              {data!.entries.map(e => <option key={e.id} value={e.id}>
                {e.module}.{e.function}{projects.size > 1 ? " · " + e.cwd : ""}
              </option>)}
            </select>}
        </label>
        {entry.fields.filter(primary).sort((a, b) => rank(a) - rank(b)).map(input)}
      </div>
      {!!more.length && <details key={entry.id}><summary>{tr("Optional parameters (")}{more.length})</summary>
        <div className="queue-fields">{more.map(input)}</div>
      </details>}
      {footer}
    </form>}
  </Dialog>;
}
