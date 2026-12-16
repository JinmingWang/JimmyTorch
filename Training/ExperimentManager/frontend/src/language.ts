import { create } from "zustand";
import { chinese } from "./zh";

export type Message = keyof typeof chinese;

const preference = "jimmytorch-monitor-language";
function readPreference() {
  try { return window.localStorage.getItem(preference) === "zh-CN"; }
  catch { return false; }
}

function messages(zh: boolean) {
  return {
    zh,
    tr: (text: Message) => zh ? chinese[text] : text,
    // Newer servers may send statuses and queue notices not yet in the catalog.
    serverLabel: (text: string) => zh && Object.hasOwn(chinese, text)
      ? chinese[text as Message] : text,
  };
}

// Keep language local to this browser, separate from shared experiment settings.
export const useLanguage = create(() => messages(readPreference()));

export function toggleLanguage() {
  const zh = !useLanguage.getState().zh;
  useLanguage.setState(messages(zh));
  try { window.localStorage.setItem(preference, zh ? "zh-CN" : "en"); }
  catch { /* Switching still works without browser storage. */ }
}
