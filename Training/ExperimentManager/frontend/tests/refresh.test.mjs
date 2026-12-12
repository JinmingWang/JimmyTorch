import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { buildSync } from "esbuild";

const bundle = buildSync({
  stdin: {
    contents: `export * from "./state/runData"; export * from "./state/uiStore";
               export {fetchGlobalSettings,writeSettings} from "./api/rest";`,
    resolveDir: fileURLToPath(new URL("../src/", import.meta.url)),
  }, bundle: true, platform: "node", format: "esm", write: false,
});
globalThis.window = {addEventListener() {}};
const {historyFor, summaryFor, useUIStore, fetchGlobalSettings, writeSettings} =
  await import("data:text/javascript;base64," + Buffer.from(bundle.outputFiles[0].contents).toString("base64"));

test("shared requests expire on changes, eviction and manual refresh", async () => {
  let reads = 0;
  const run = {dataset:"d",model:"m",run_name:"r",created_at:1,status:"training"};
  const update = patch => useUIStore.getState().applyTreeUpdate({
    datasets: {d:{m:{r:{...run,...patch}}}},
  });
  globalThis.fetch = async () => Response.json({request:++reads});
  const load = () => historyFor(run,"loss");
  update({});
  const first = load();
  assert.equal(first,load());
  await first;
  useUIStore.getState().poll();
  assert.equal((await load()).request,2);
  update({closed_at:10, status:"done"});
  assert.equal((await load()).request,3);
  const summary = await summaryFor("d\0m\0r");
  useUIStore.getState().poll();
  update({closed_at:10,status:"done",profile_revision:"profile"});
  assert.equal((await load()).request,3);
  assert.notEqual(await summaryFor("d\0m\0r"),summary);
  useUIStore.getState().bumpRefresh();
  assert.equal((await load()).request,6);
  for (let i=0;i<200;i++) await historyFor(run,"other"+i);
  assert.equal((await load()).request,207);
  update({created_at:20,status:"training"});
  assert.equal((await load()).request,208);
  globalThis.fetch = async () => new Response("",{status:500});
  await assert.rejects(historyFor(run,"failed"),/500/);
  globalThis.fetch = async () => Response.json({request:++reads});
  assert.equal((await historyFor(run,"failed")).request,209);
});

test("the upgraded SPA sends flat settings to pre-upgrade servers",async () => {
  for (const conditional of [true,false]) {
    const patch = {"notes.cards":["test"]};
    const expected = {"notes.cards":null};
    globalThis.fetch = async (_,init) => {
      if (init.method==="POST") assert.deepEqual(JSON.parse(init.body),conditional ? {patch,expected} : patch);
      return Response.json({}, {headers:conditional ? {"X-Settings-Check":"1"} : {}});
    };
    await fetchGlobalSettings();
    await writeSettings(patch,expected);
  }
});
