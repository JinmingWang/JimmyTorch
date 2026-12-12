import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { buildSync } from "esbuild";

const bundle = buildSync({
  stdin: {
    contents: 'export * from "./downsample"; export * from "./smooth";',
    resolveDir: fileURLToPath(new URL("../src/section2_manage/curves/", import.meta.url)),
  },
  bundle: true, platform: "node", format: "esm", write: false,
});
const { bucketDownsample, computeRange, smoothSeries, visibleCurve, SKIP_COUNTS } = await import(
  "data:text/javascript;base64," + Buffer.from(bundle.outputFiles[0].contents).toString("base64")
);
const samples = (steps) => steps.map((step, i) => ({ step, wall_time: i, value: i < 3 ? 1e6 : i }));

test("the slider maps every position to the requested number of samples", () => {
  assert.deepEqual(SKIP_COUNTS, [0, 1, 2, 3, 4, 5, 10, 15, 20, 40, 60, 80, 100, 125, 150, 175, 200]);
  const points = samples(Array.from({ length: 204 }, (_, i) => i * 500));
  for (const count of SKIP_COUNTS) {
    assert.deepEqual(visibleCurve(bucketDownsample(points), count, 0).points, points.slice(count));
  }
});

test("Skip removes plotted points before smoothing and fitting either axis", () => {
  const first = samples([3, 7, 11, 510, 1010, 1500]);
  const second = samples([15, 1100, 1300, 4000, 7000]);
  const a = visibleCurve(bucketDownsample(first), 2, 0).points;
  const b = visibleCurve(bucketDownsample(second), 2, 0).points;
  assert.deepEqual(a, first.slice(2));
  assert.deepEqual(b, second.slice(2));
  assert.deepEqual(visibleCurve(bucketDownsample(first), 2, .6).points, smoothSeries(first.slice(2), .6));
  assert.deepEqual(computeRange([a, b], [null, null], "x"), [11, 7000]);
  assert.deepEqual(computeRange([a, b], [null, null], "y"), [3 - (1e6 - 3) * .05, 1e6 + (1e6 - 3) * .05]);
  assert.deepEqual(computeRange([a, b], [0, 10], "y"), [0, 10]);
  assert.deepEqual(visibleCurve(bucketDownsample(second), 0, 0).points, second);
});

test("Skip 40 treats a dense live history like its sparse equivalent", () => {
  const live = samples(Array.from({ length: 21000 }, (_, i) => i + 1));
  const dense = bucketDownsample(live);
  const sparse = bucketDownsample(dense.slice().reverse());
  assert.equal(dense.length, 43);
  const result = visibleCurve(dense, 40, 0);
  assert.deepEqual(result.points.map(p => p.step), [20499, 20999, 21000]);
  assert.deepEqual(result, visibleCurve(sparse, 40, 0));
  assert.deepEqual(visibleCurve(dense, 0, 0).points, dense);
});

test("short runs stay hidden until a new plotted point passes the skip count", () => {
  const points = samples(Array.from({ length: 10000 }, (_, i) => i + 1));
  const chart = bucketDownsample(points);
  assert.deepEqual(visibleCurve(chart, 40, .9), { skipped: 21, points: [] });
  assert.deepEqual(visibleCurve(chart, 21, .9).points, []);
  const one = visibleCurve(chart, 20, 0).points;
  assert.deepEqual(one, [points.at(-1)]);
  assert.deepEqual(computeRange([[], one], [null, null], "x"), [9999, 10001]);
  assert.equal(points.length, 10000);
});

test("short and sparse logs preserve every point, including two in one bucket", () => {
  for (const [n, stride] of [[2, 1],[100,1],[500,1],[900,50],[1000,500]]) {
    const input = samples(Array.from({length:n}, (_,i) => (i+1)*stride));
    assert.deepEqual(bucketDownsample(input.slice().reverse()),input);
  }
});

test("live history keeps endpoints, then Skip 40 recovers at the next occupied interval", () => {
  const input = samples(Array.from({length:21000}, (_,i)=>i+1));
  for (const n of [499,500,501,999,1000,19999,20000,20001]) {
    const chart = bucketDownsample(input.slice(0,n));
    assert.equal(chart[0],input[0]);
    assert.equal(chart.at(-1),input[n-1]);
    const visible = visibleCurve(chart,40,.8);
    if (n === 19999) assert.equal(visible.points.length,0);
    if (n >= 20000) assert.equal(visible.points[0].step,n);
  }
});

test("a delayed final step cannot switch the sampling cadence", () => {
  const input = samples(Array.from({length:10000}, (_,i)=>i+1));
  const previous = bucketDownsample(input);
  assert.deepEqual(bucketDownsample([...input,...samples([11000])]).slice(0,-1),previous);
});
