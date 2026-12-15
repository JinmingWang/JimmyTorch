import { useState } from "react";
import { useLiveStore } from "../state/liveStore";
import { changeQueue, findEntry, jobTitle, refreshQueue, useQueue, type Job, type Entry } from "./state";
import { JobEditor, type Editor } from "./JobEditor";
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
  const { data, busy, error } = useQueue();
  const ws = useLiveStore(s => s.wsState);
  const [problem, setProblem] = useState("");
  const [editor, setEditor] = useState<Editor>();
  const [drag, setDrag] = useState<{ id: string; revision: number; over?: number }>();
  if (!data) return error ? <div className="section queue-panel" role="alert">
    {error} <button onClick={() => void refreshQueue()}>Retry queue</button>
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
        <span className="queue-handle" title="Drag to reorder" aria-hidden="true" draggable={!busy}
          onDragStart={e => {
            e.dataTransfer.setData("text/plain", job.id);
            e.dataTransfer.effectAllowed = "move";
            setDrag({ id: job.id, revision: data!.revision });
          }} onDragEnd={() => setDrag(undefined)}>⠿</span>
        {index === 0 ? <strong>Next</strong> : index + 1}
      </div>
      <div className="queue-name" title={job.function + " · " + job.id}>
        <strong>{name}</strong><small>{model}</small>
      </div>
      <div className="queue-description">
        <div className="queue-values" title={parameters}>{parameters}</div>
        {!!job.kwargs.comments && <div className="queue-comment" title={String(job.kwargs.comments)}>{String(job.kwargs.comments)}</div>}
      </div>
      <div className="queue-actions">
        <button aria-label={"Move " + name + " up"} title="Move up" disabled={busy || !index}
          onClick={() => void change("move", job.id, index - 1)}>↑</button>
        <button aria-label={"Move " + name + " down"} title="Move down" disabled={busy || index === pending.length - 1}
          onClick={() => void change("move", job.id, index + 1)}>↓</button>
        <button onClick={() => setEditor({ job, action: "update" })}>Edit</button>
        <button onClick={() => setEditor({ job, action: "duplicate" })}>Duplicate</button>
        <button className="q-danger" disabled={busy} aria-label={"Remove " + name} title="Remove"
          onClick={() => {
            if (confirm("Remove " + name + " from the queue?")) void change("remove", job.id);
          }}>×</button>
      </div>
    </div>;
  }

  return <section className="section queue-panel" aria-label="Training queue">
    <div className="queue-heading">
      <h2 className="section-heading">Training Queue</h2>
      <div className="queue-count" aria-live="polite">
        {pending.length} waiting {data.paused && <b>Launches paused</b>}
      </div>
      <div className="queue-actions">
        <button onClick={() => void change(resume ? "resume" : "pause")}
          title={resume ? "Continue launching jobs" : "Finish current training and hold pending jobs"}
          disabled={busy || stopping || (!!active && !data.worker)}>{resume ? "Resume" : "Pause"}</button>
        <button className="q-primary" onClick={async () => {
          await refreshQueue();
          setEditor({ action: "add" });
        }}>+ Add training</button>
      </div>
    </div>
    {(error || problem) && <div role="alert">{error || problem} <button onClick={() => {
      setProblem(""); void refreshQueue();
    }}>Refresh</button></div>}
    {ws === "closed" && <p className="queue-warning">Offline · Changes will refresh on reconnection.</p>}
    {data.waiting && <p className="queue-warning">{data.waiting}</p>}
    {pending.length ? pending.map(row) : <p className="queue-idle">No training jobs waiting.</p>}
    {editor && <JobEditor editor={editor} close={() => setEditor(undefined)} />}
  </section>;
}
