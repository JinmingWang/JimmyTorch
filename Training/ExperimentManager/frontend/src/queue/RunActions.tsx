import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { request } from "../api/request";
import { JobEditor, LogViewer } from "./JobEditor";
import { useLiveStore } from "../state/liveStore";
import { changeQueue, jobTitle, refreshQueue, useQueue, type Job } from "./state";

type OpenJob = { job: Job; log: boolean };

function JobDialog({ open, close }: { open: OpenJob; close(): void }) {
  return createPortal(<div className="queue-panel">
    {open.log ? <LogViewer job={open.job} close={close} /> :
      <JobEditor editor={{ action: "duplicate", job: open.job }} close={close} />}
  </div>, document.body);
}

export function CurrentJobActions() {
  const { data, busy, unavailable } = useQueue();
  const liveId = useLiveStore(s => s.snapshot?.run?.queue_job_id);
  const [open, setOpen] = useState<OpenJob>();
  const [error, setError] = useState("");
  if (unavailable) return null;
  const job = data?.jobs.find(j => j.status === "running" || j.status === "stopping");
  const run = job?.run;
  const url = run && "/?" + new URLSearchParams({
    dataset: run.dataset, model: run.model, run: run.run_name,
  }).toString();

  async function stop() {
    if (!job || !data || !confirm("Interrupt " + jobTitle(job) + " and pause the queue? Existing outputs will be kept.")) return;
    setError("");
    try { await changeQueue({ action: "stop", job: job.id }, data.revision); }
    catch (e) { setError(String(e)); }
  }

  return <>
    {job && <div className="queue-actions current-job">
      {job.id !== liveId && <span>Queue job · {jobTitle(job)}</span>}
      {url && <a href={url} target="_blank" rel="noreferrer">View run ↗</a>}
      <button onClick={() => setOpen({ job, log: true })}>Log</button>
      <button onClick={() => setOpen({ job, log: false })}>Duplicate</button>
      <button className="q-danger" disabled={busy || job.status === "stopping" || !data?.worker}
        onClick={() => void stop()}>{job.status === "stopping" ? "Stopping…" : "Stop"}</button>
    </div>}
    {error && <div className="launch-error" role="alert">{error}
      <button type="button" onClick={() => setError("")}>Dismiss</button>
    </div>}
    {open && <JobDialog open={open} close={() => setOpen(undefined)} />}
  </>;
}

export function RunActions({ id }: { id: string }) {
  const { data, unavailable } = useQueue();
  const [open, setOpen] = useState<OpenJob>();
  const [error, setError] = useState("");
  useEffect(() => { if (!data && !unavailable) void refreshQueue(); }, [data, unavailable]);
  if (unavailable || !data || !/^[a-f0-9]{32}$/.test(id)) return null;

  async function inspect(log: boolean) {
    setError("");
    try {
      const job: Job = await (await request("/api/queue/" + id)).json();
      setOpen({ job, log });
    } catch (e) { setError(String(e)); }
  }
  return <>
    <button type="button" onClick={() => void inspect(true)}>Training log</button>
    <button type="button" onClick={() => void inspect(false)}>Queue similar</button>
    {error && <span role="alert">{error}</span>}
    {open && <JobDialog open={open} close={() => setOpen(undefined)} />}
  </>;
}

// A launch that failed before creating its experiment has no summary to select.
export function LaunchError() {
  const failure = useQueue(s => s.data?.failure);
  const [dismissed, setDismissed] = useState<string>();
  if (!failure || failure.id === dismissed) return null;
  return <div role="alert" className="launch-error">
    Training failed before logging began. {failure.error}
    <a target="_blank" rel="noreferrer" href={"/api/queue/" + failure.id + "/log"}>Open log</a>
    <button type="button" onClick={() => setDismissed(failure.id)}>Dismiss</button>
  </div>;
}
