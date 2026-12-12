export function labelForKey(runKey: string): string {
  const [, model, run] = runKey.split("\u0000");
  return `${model}/${run}`;
}

export function formatStep(n: number): string {
  if (!isFinite(n)) return "—";
  if (Math.abs(n) >= 1000) return n.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return String(Math.round(n));
}

export function formatXAxisStep(n: number): string {
  if (!isFinite(n)) return "—";
  const abs = Math.abs(n);
  if (abs < 1000) return String(Math.round(n));
  return `${(n / 1000).toFixed(abs < 10_000 ? 1 : 0).replace(/\.0$/, "")}k`;
}

export function formatY(n: number): string {
  if (!isFinite(n)) return "—";
  return n.toExponential(3);
}

export function formatRatio(n: number): string {
  if (!isFinite(n)) return "—";
  return `${(n * 100).toFixed(4)}%`;
}

export function cssVar(name: string, fallback: string): string {
  if (typeof window === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}
