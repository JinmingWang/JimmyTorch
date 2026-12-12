import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { buildSync } from "esbuild";

const bundle = buildSync({
  entryPoints: [fileURLToPath(new URL("../src/comparison/plotGeometry.ts", import.meta.url))],
  bundle: true, platform: "node", format: "esm", write: false,
});
const { barLayout, scale } = await import(
  "data:text/javascript;base64," + Buffer.from(bundle.outputFiles[0].contents).toString("base64")
);

const runs = ["A", "B", "A", "C", "B"].map((model, id) => ({ model, id }));

for (const horizontal of [false, true]) {
  const axis = horizontal ? "Y" : "X";
  test(`Runs on ${axis} keeps input order with equal gaps in No Group`, () => {
    const { bands, width, gap } = barLayout(runs, "none", 950, horizontal);
    assert.deepEqual(bands.flatMap((b) => b.members), runs);
    assert.equal(bands.length, runs.length);
    assert(gap > 0);
    bands.forEach((band, i) => assert(Math.abs(band.start - gap / 2 - i * (width + gap)) < 1e-8));
  });

  test(`Runs on ${axis} groups interleaved models with no inner spacing`, () => {
    const { bands, width, length } = barLayout(runs, "model", 320, horizontal);
    assert.deepEqual(bands.map((b) => b.members.map((r) => r.id)), [[0, 2], [1, 4], [3]]);
    bands.forEach((band, i) => {
      assert.equal(band.length, band.members.length * width);
      assert(band.start + band.length < (bands[i + 1]?.start ?? length));
    });
  });
}

test("bar scales include a zero baseline for signed, constant and tiny values", () => {
  for (const values of [[0], [4], [-4], [-3, 7], [1e-9, 2e-9]]) {
    const axis = scale(values, 6, true);
    assert(axis.ticks.some((t) => t.at === axis.position(0)));
    for (const v of [0, ...values]) assert(axis.position(v) >= 0 && axis.position(v) <= 1);
  }
  assert.equal(scale([1, 2], 6, true).position(0), 0);
  assert.equal(scale([-2, -1], 6, true).position(0), 1);
  assert(scale([100, 101], 6).position(0) < 0);
});
