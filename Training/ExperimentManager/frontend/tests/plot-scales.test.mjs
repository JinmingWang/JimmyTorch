import assert from "node:assert/strict";
import { test } from "node:test";
import { buildSync } from "esbuild";
import { fileURLToPath } from "node:url";

const bundle = buildSync({
  entryPoints: [fileURLToPath(new URL("../src/section2_manage/curves/plotScales.ts", import.meta.url))],
  bundle: true, platform: "node", format: "esm", write: false,
});
const { applyView, logLimits, logYScale } = await import(
  "data:text/javascript;base64," + Buffer.from(bundle.outputFiles[0].contents).toString("base64")
);

test("log reset restores X and lets uPlot refit Y after a drag zoom", () => {
  const calls = [];
  const plot = { scales: { y: { distr: 3 } }, setScale: (...args) => calls.push(args) };
  applyView(plot, { x: [1000, 5000], y: [0.0001, 0.001] });
  assert.deepEqual(calls.pop(), ["y", { min: 0.0001, max: 0.001 }]);
  calls.length = 0;
  applyView(plot, { x: [332, 73500], y: null });
  assert.deepEqual(calls, [["x", { min: 332, max: 73500 }]]);
  calls.length = 0;
  applyView(plot, { x: [332, 73500], y: [-0.001, 0.028] });
  assert.deepEqual(calls, [["x", { min: 332, max: 73500 }]]);
});

test("linear reset keeps its padded range even when it crosses zero", () => {
  const calls = [];
  applyView({ scales: { y: { distr: 1 } }, setScale: (...args) => calls.push(args) }, { x: [0, 100], y: [-0.001, 0.028] });
  assert.deepEqual(calls[1], ["y", { min: -0.001, max: 0.028 }]);
});

test("log limits keep valid manual bounds and ignore nonpositive or reversed limits", () => {
  const scale = (lo, hi) => logYScale(logLimits([lo, hi]));
  assert.deepEqual(scale(0, -1), { distr: 3 });
  assert.deepEqual(scale(10, 1), { distr: 3 });
  assert.deepEqual(scale(2, 2), { distr: 3 });
  assert.deepEqual(scale(0.001, 1).range(null, 0.02, 0.2), [0.001, 1]);
  const partial = scale(-1, 2).range;
  const [lo, hi] = partial(null, 0.0001, 0.027);
  assert(lo > 0 && lo <= 0.0001);
  assert.equal(hi, 2);
  assert.deepEqual(partial(null, null, null), [null, null]);
});
