import { create } from "zustand";
import { fetchGlobalSettings, writeSettings } from "../api/rest";

type Settings = Record<string, unknown>;
type Problem = { persistent: boolean; message: string; retry: () => Promise<void> };
export const useSaveProblem = create<{ problem: Problem | null }>(() => ({ problem: null }));

export async function attempt(action: () => Promise<void>) {
  try {
    await action();
    if (useSaveProblem.getState().problem?.retry === action) useSaveProblem.setState({ problem: null });
  } catch (e) {
    useSaveProblem.setState({ problem: { message: String(e), retry: action, persistent: action === retry } });
  }
}

let saved: Settings = {};
let pending: Settings = {};
let flushing: Promise<void> | undefined;
let failed = false;
let loading: Promise<Settings> | undefined;

export function readSettings() {
  return loading ??= fetchGlobalSettings().then(data => (saved = data)).catch(error => {
    loading = undefined;
    throw error;
  });
}

async function flush() {
  failed = false;
  try {
    await readSettings();
    while (Object.keys(pending).length) {
      const patch = pending;
      pending = {};
      try {
        const expected = Object.fromEntries(Object.keys(patch).map(k => [k, saved[k] ?? null]));
        await writeSettings(patch, expected);
        saved = { ...saved, ...patch };
      } catch (error) {
        pending = { ...patch, ...pending };
        throw error;
      }
    }
  } catch (error) {
    failed = true;
    throw error;
  } finally {
    flushing = undefined;
  }
}

function retry() {
  return flushing ??= flush();
}

export function saveGlobalSettings(patch: Settings) {
  pending = { ...pending, ...patch };
  if (!failed && !flushing) return attempt(retry);
  return flushing?.catch(() => {});
}

window.addEventListener("beforeunload", event => {
  if (flushing || Object.keys(pending).length) {
    event.preventDefault();
    event.returnValue = true;
  }
});
