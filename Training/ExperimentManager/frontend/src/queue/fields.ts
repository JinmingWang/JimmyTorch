import { useLanguage } from "../language";
import type { Field } from "./state";

export function display(value: unknown): string {
  if (value == null) return "";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

export function parse(field: Field, text: string) {
  if (field.nullable && text === "") return null;
  if (field.kind === "bool") return text === "true";
  if (field.kind === "int" || field.kind === "float") {
    const n = Number(text);
    if (!text.trim() || !Number.isFinite(n) || (field.kind === "int" && !Number.isSafeInteger(n))) {
      throw new Error(useLanguage.getState().tr("Check the number for ") + field.name);
    }
    return n;
  }
  if (field.kind === "json" || field.kind === "tuple" || field.kind === "auto") {
    if (field.kind === "auto" && ["run_name", "dir_name", "comments"].includes(field.name)) return text;
    try { return JSON.parse(text); } catch {
      if (field.kind !== "auto") throw new Error(useLanguage.getState().tr("Use valid JSON for ") + field.name);
    }
  }
  return text;
}
