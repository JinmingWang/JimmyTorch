import type { RunNode, RunSummary } from "../../api/rest";
import { formatDuration } from "../../utils/format";

const parameterSections = {
  train_set: "Training set",
  eval_set: "Validation set",
  test_set: "Test set",
  model: "Model",
  lr_scheduler: "LR Scheduler",
} as const;

export const infoSections = { ...parameterSections, meta: "META", other: "Other" } as const;
export type InfoSection = keyof typeof infoSections;

function isRecord(value: unknown): value is Record<string, unknown> {
  return value != null && typeof value === "object" && !Array.isArray(value);
}

export function parameterRows(
  summary: Pick<RunSummary, "normalized_hparams" | "hparams">,
  section: Exclude<InfoSection, "meta">,
): [string, unknown][] {
  const params = summary.normalized_hparams ?? summary.hparams;
  if (!isRecord(params)) {
    return section === "other" && params != null ? [["hparams", params]] : [];
  }
  // Older and distributed runs log only dataset. New runs also log its train_set alias.
  if (section === "other") {
    return Object.entries(params).filter(([name, value]) => {
      if (name === "dataset") {
        return params.train_set != null && JSON.stringify(value) !== JSON.stringify(params.train_set);
      }
      return !Object.hasOwn(parameterSections, name);
    });
  }
  const value = section === "train_set" ? params.train_set ?? params.dataset : params[section];
  if (isRecord(value)) return Object.entries(value);
  return value === undefined ? [] : [[section, value]];
}

export function runDuration(node: Pick<RunNode, "created_at" | "closed_at">, activeNow: number | null) {
  // Run timestamps are Unix seconds. A resumed run keeps its original creation time.
  const end = node.closed_at ?? activeNow;
  return formatDuration(node.created_at == null || end == null ? null : end - node.created_at);
}
