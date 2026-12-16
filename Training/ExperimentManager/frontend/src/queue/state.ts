import { useLanguage } from "../language";
import { create } from "zustand";
import { HttpError, request } from "../api/request";
import type { RunKey } from "../state/runTree";

export interface Field {
  name: string;
  kind: "str" | "int" | "float" | "bool" | "path" | "tuple" | "json" | "auto" | "code";
  default: unknown;
  nullable: boolean;
  required: boolean;
  choices?: (string | boolean | number)[];
}
export interface ExperimentLayout {
  constants: Field[];
  groups: Record<string, { selected: string; choices: Record<string, Field[]> }>;
}
export interface Entry {
  id: string;
  module: string;
  function: string;
  cwd: string;
  fields: Field[];
  experiment?: ExperimentLayout;
}
export interface Job {
  id: string;
  status: "running" | "stopping" | "pending" | "done" | "failed" | "stopped" | "interrupted";
  entry: string;
  function: string;
  kwargs: Record<string, unknown>;
  run?: RunKey;
  error: string | null;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  log_path: string;
}
export interface Template {
  name: string;
  entry: string;
  kwargs: Record<string, unknown>;
  error?: string;
}
interface Snapshot {
  templates?: Template[];
  template_version?: string;
  template_error?: string;
  jobs: Job[];
  failure: { id: string; error: string } | null;
  entries: Entry[];
  experiment?: Entry;
  saved_entries?: Entry[];
  revision: number;
  paused: boolean;
  worker: boolean;
  waiting: string | null;
}
interface QueueState {
  data?: Snapshot;
  error?: string;
  unavailable?: boolean;
  busy: boolean;
}

export const useQueue = create<QueueState>(() => ({ busy: false }));
let requestId = 0;

async function sync(change?: object) {
  const id = ++requestId;
  try {
    const response = await request("/api/queue", change ? {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(change),
    } : {});
    const data: Snapshot = await response.json();
    const current = useQueue.getState().data;
    if (!current || data.revision > current.revision || (id === requestId && data.revision === current.revision)) {
      useQueue.setState({ data, error: undefined, unavailable: false });
    }
  } catch (e) {
    if (change) throw e;
    if (id !== requestId) return;
    if (e instanceof HttpError && (e.status === 403 || e.status === 404)) {
      useQueue.setState({ unavailable: true });
    } else {
      useQueue.setState({ error: String(e) });
    }
  }
}

export const refreshQueue = () => sync();

export function findEntry(data: Snapshot | undefined, id?: string) {
  if (data?.experiment?.id === id) return data?.experiment;
  return data?.entries.find(e => e.id === id) ?? data?.saved_entries?.find(e => e.id === id);
}

export async function changeQueue(change: object, revision: number) {
  if (useQueue.getState().busy) throw new Error(useLanguage.getState().tr("Another queue change is in progress."));
  useQueue.setState({ busy: true });
  try {
    await sync({ ...change, revision });
  } catch (e) {
    await refreshQueue();
    throw e;
  } finally {
    useQueue.setState({ busy: false });
  }
}

export function jobTitle(job: Job) {
  return String(job.run?.run_name || job.kwargs.run_name || job.kwargs.dir_name || job.function);
}
