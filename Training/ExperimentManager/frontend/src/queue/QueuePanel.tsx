import { useLanguage } from "../language";
import { useState } from "react";
import { useLiveStore } from "../state/liveStore";
import { changeQueue, findEntry, jobTitle, refreshQueue, useQueue, type Job, type Entry } from "./state";
import { Dialog, JobEditor, type Editor } from "./JobEditor";
import "./queue.css";

function summary(job: Job, entry?: Entry) {
  if (entry?.experiment) {
    const { optimizer_cfg, constants, train_set_cfg } = job.kwargs as {
      optimizer_cfg: { cls: string; args: { lr?: number } };
      constants: { n_epochs?: number }; train_set_cfg: { args: { batch_size?: number } };
    };
    return [optimizer_cfg.cls.split(".").pop(), optimizer_cfg.args.lr != null && "lr=" + optimizer_cfg.args.lr,
      constants.n_epochs && constants.n_epochs + " epochs", train_set_cfg.args.batch_size &&
      "batch=" + train_set_cfg.args.batch_size].filter(Boolean).join("  ·  ");
  }
  const fields = entry?.fields ?? [];
  const pairs = fields.filter(f => !["run_name", "dir_name", "comments"].includes(f.name));
  const changes = pairs.filter(f => JSON.stringify(job.kwargs[f.name]) !== JSON.stringify(f.default));
  return (changes.length ? changes : pairs.filter(f => f.default != null && f.default !== false))
    .map(({ name }) => {
      const value = job.kwargs[name];
      return name + "=" + (typeof value === "object" ? JSON.stringify(value) : value);
    }).join("  ·  ");
}

export function QueuePanel() {
  const { tr, zh, serverLabel } = useLanguage();
  const { data, busy, error } = useQueue();
  const ws = useLiveStore(s => s.wsState);
  const [problem, setProblem] = useState("");
  const [library, setLibrary] = useState(false);
  const [editor, setEditor] = useState<Editor>();
  const [drag, setDrag] = useState<{ id: string; revision: number; over?: number }>();
  if (!data) return error ? <div className="section queue-panel" role="alert">
    {error} <button onClick={() => void refreshQueue()}>{tr("Retry queue")}</button>
  </div> : null;

  const active = data.jobs.find(j => j.status !== "pending");
  const pending = data.jobs.filter(j => j.status === "pending");
  const stopping = active?.status === "stopping";
  const resume = data.paused || (!data.worker && !!pending.length && !active);
  const change = async (action: string, job?: string, index?: number, revision = data.revision) => {
    setProblem("");
    try { await changeQueue({ action, job, index }, revision); }
    catch (e) { setProblem(String(e)); }
  };

  function row(job: Job, index: number) {
    const name = jobTitle(job);
    const entry = findEntry(data, job.entry);
    const parameters = summary(job, entry);
    const target = drag?.over === index && drag.id !== job.id;
    const model = entry?.experiment ? (job.kwargs.model_cfg as { cls: string }).cls.split(".").pop()
      : job.function.replace(/^main_/, "").replace(/\.train$/, "");
    return <div className={"queue-row " + job.status + (target ? " drop" : "")} key={job.id}
      onDragOver={e => {
        if (drag) {
          e.preventDefault();
          if (drag.over !== index) setDrag({ ...drag, over: index });
        }
      }}
      onDrop={e => {
        e.preventDefault();
        if (drag && drag.id !== job.id) void change("move", drag.id, index, drag.revision);
        setDrag(undefined);
      }}>
      <div className="queue-position">
        <span className="queue-handle" title={tr("Drag to reorder")} aria-hidden="true" draggable={!busy}
          onDragStart={e => {
            e.dataTransfer.setData("text/plain", job.id);
            e.dataTransfer.effectAllowed = "move";
            setDrag({ id: job.id, revision: data!.revision });
          }} onDragEnd={() => setDrag(undefined)}>⠿</span>
        {index === 0 ? <strong>{tr("Next")}</strong> : index + 1}
      </div>
      <div className="queue-name" title={job.function + " · " + job.id}>
        <strong>{name}</strong><small>{model}</small>
      </div>
      <div className="queue-description">
        <div className="queue-values" title={parameters}>{parameters}</div>
        {!!job.kwargs.comments && <div className="queue-comment" title={String(job.kwargs.comments)}>{String(job.kwargs.comments)}</div>}
      </div>
      <div className="queue-actions">
        <button aria-label={zh ? "上移 " + name : "Move " + name + " up"} title={tr("Move up")} disabled={busy || !index}
          onClick={() => void change("move", job.id, index - 1)}>↑</button>
        <button aria-label={zh ? "下移 " + name : "Move " + name + " down"} title={tr("Move down")} disabled={busy || index === pending.length - 1}
          onClick={() => void change("move", job.id, index + 1)}>↓</button>
        <button onClick={() => setEditor({ job, action: "update" })}>{tr("Edit")}</button>
        <button onClick={() => setEditor({ job, action: "duplicate" })}>{tr("Duplicate")}</button>
        <button className="q-danger" disabled={busy} aria-label={tr("Remove") + " " + name} title={tr("Remove")}
          onClick={() => {
            if (confirm(zh ? `从队列移除「${name}」吗？` : "Remove " + name + " from the queue?")) void change("remove", job.id);
          }}>×</button>
      </div>
    </div>;
  }

  return <section className="section queue-panel" aria-label={tr("Training queue")}>
    <div className="queue-heading">
      <h2 className="section-heading">{tr("Training Queue")}</h2>
      <div className="queue-count" aria-live="polite">
        {pending.length} {tr("waiting")} {data.paused && <b>{tr("Launches paused")}</b>}
      </div>
      <div className="queue-actions">
        <button onClick={() => void change(resume ? "resume" : "pause")}
          title={resume ? tr("Continue launching jobs") : tr("Finish current training and hold pending jobs")}
          disabled={busy || stopping || (!!active && !data.worker)}>{resume ? tr("Resume") : tr("Pause")}</button>
        <button onClick={async () => {
          await refreshQueue(); setProblem(""); setLibrary(true);
        }}>{tr("Templates")}{data.templates?.length ? " · " + data.templates.length : ""}</button>
        <button className="q-primary" onClick={async () => {
          await refreshQueue();
          setEditor({ action: "add" });
        }}>{tr("+ Add training")}</button>
      </div>
    </div>
    {(error || problem) && <div role="alert">{error || problem} <button onClick={() => {
      setProblem(""); void refreshQueue();
    }}>{tr("Refresh")}</button></div>}
    {ws === "closed" && <p className="queue-warning">{tr("Offline · Changes will refresh on reconnection.")}</p>}
    {data.waiting && <p className="queue-warning">{serverLabel(data.waiting)}</p>}
    {pending.length ? pending.map(row) : <p className="queue-idle">{tr("No training jobs waiting.")}</p>}
    {library && !editor && <Dialog title={tr("Training templates")} close={() => setLibrary(false)}>
      {data.template_error && <p role="alert">{data.template_error}</p>}
      {problem && <p role="alert">{problem}</p>}
      <div className="template-list">
        {!data.templates?.length && !data.template_error &&
          <p className="queue-idle">{tr("Save a training setup here to reuse it later.")}</p>}
        {data.templates?.map(template => {
          const { name, entry, kwargs } = template;
          const model = (kwargs?.model_cfg as { cls?: string })?.cls?.split(".").pop();
          return <div key={name} className="template-row">
            <div className="queue-name"><strong title={name}>{name}</strong>
              <small title={template.error}>{template.error || model || findEntry(data, entry)?.module}</small>
            </div>
            <div className="queue-actions">
              <button disabled={!!template.error} onClick={() => {
                setLibrary(false); setEditor({ action: "add", template });
              }}>{tr("Use")}</button>
              <button disabled={!!template.error} onClick={() => setEditor({ action: "template", template })}>{tr("Edit")}</button>
              <button className="q-danger" disabled={busy} aria-label={tr("Delete template") + " " + name}
                title={tr("Delete template")} onClick={async () => {
                  if (!confirm(zh ? `删除模板「${name}」吗？已排队的任务将保留原设置。` : "Delete template “" + name + "”? Queued jobs will keep their settings.")) return;
                  setProblem("");
                  try { await changeQueue({ action: "delete_template", original: name, version: data.template_version },
                    data.revision); } catch (e) { setProblem(String(e)); }
                }}>×</button>
            </div>
          </div>;
        })}
      </div>
      <div className="queue-footer"><small>{tr("Templates never start a training job.")}</small>
        <button className="q-primary" disabled={!data.template_version} onClick={() => setEditor({ action: "template" })}>
          {tr("+ New template")}
        </button>
      </div>
    </Dialog>}
    {editor && <JobEditor editor={editor} close={() => setEditor(undefined)} />}
  </section>;
}
