import type { ScalarPoint } from "../../api/rest";

export const SKIP_COUNTS = [0, 1, 2, 3, 4, 5, 10, 15, 20, 40, 60, 80, 100, 125, 150, 175, 200];

/** Keep short and epoch histories intact. Anchor dense batch intervals to step zero
 * so a changing retention window never shifts all subsequent bucket boundaries. */
export function bucketDownsample(points: ScalarPoint[], bucketSize = 500): ScalarPoint[] {
  const sorted = points.slice().sort((a, b) => a.step - b.step);
  if (sorted.length <= 500) return sorted;
  const first = sorted[0];
  const last = sorted[sorted.length - 1];
  // The tail is retained exactly even when the earlier samples have been evicted.
  // Sparse logs have no consecutive batch steps and need no 500-step grouping.
  const tail = sorted.slice(-100);
  const adjacent = tail.slice(1).filter((p, i) => p.step - tail[i].step === 1);
  if (adjacent.length < 50) return sorted;
  const buckets = new Map<number, ScalarPoint>();
  for (const point of sorted) buckets.set(Math.floor(point.step / bucketSize), point);
  const result = Array.from(buckets.values());
  if (result.length < 2) return [first, last];
  result[0] = first;
  return result;
}
