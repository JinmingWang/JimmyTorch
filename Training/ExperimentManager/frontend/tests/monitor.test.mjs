import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { buildSync } from "esbuild";

const bundle = buildSync({
  stdin: {
    contents: `export * from "./comparison/analysis";
      export * from "./state/telemetry";
      export {smoothSeries} from "./section2_manage/curves/smooth";
      export {nearestStep} from "./section2_manage/curves/figureFrames";`,
    resolveDir: fileURLToPath(new URL("../src/", import.meta.url)),
  }, bundle: true, platform: "node", format: "esm", write: false,
});
const { smoothSeries, frontier, staircase, makeTrace, measure, latestCommon, flattenSettings,
  appendSample, nearestStep } = await import("data:text/javascript;base64," +
  Buffer.from(bundle.outputFiles[0].contents).toString("base64"));

test("bias-corrected EMA preserves constants and starts at the first visible observation", () => {
  const points = [1,1,1,1,1,1].map((value,step) => ({step, value}));
  for (const f of [0,.5,.9,.99]) assert.deepEqual(smoothSeries(points, f), points);
  const filtered = smoothSeries([{value: 2}, {value: 8}], .5);
  assert.deepEqual(filtered.map(p => p.value), [2,6]);
});
for (const x of ["min","max"]) for (const y of ["min","max"]) {
  test(`Pareto X ${x}, Y ${y} handles ties and only uses horizontal and vertical edges`, () => {
    const points = [[3,4],[3,2],[3,2],[4,2],[5,0],[2,3],[1,5],[2,7],[6,8]].map(([x,y])=>({x,y,cx:x,cy:10-y}));
    const result = frontier(points,{x,y});
    const better = (a,b,dir) => dir === "min" ? a <= b : a >= b;
    const expected = points.filter(p=>!points.some(q=>(p.x!==q.x||p.y!==q.y) &&
      better(q.x,p.x,x) && better(q.y,p.y,y)));
    assert.deepEqual(new Set(result.map(p => JSON.stringify(p))),new Set(expected.map(p => JSON.stringify(p))));
    const wx=x==="min"?10:0, wy=y==="min"?0:10;
    const path=staircase(result,wx,wy);
    assert.equal(path, "M"+result[0].cx+","+wy+result.map((p,i)=> "V"+p.cy+"H"+(result[i+1]?.cx??wx)).join(""));
    if (x==="min" && y==="min") assert.equal(path,"M1,0V5H2V7H3V8H5V10H10");
  });
}
test("statistics use exact saved steps, shared intersection, last N and nonuniform trapezoids", () => {
  const a = makeTrace([{step:2,value:5},{step:5,value:0},{step:5,value:3},{step:10,value:1}]);
  assert.equal(measure(a,"step",4),undefined);
  assert.equal(measure(a,"step",5),3);
  assert.equal(latestCommon([a,new Map([[2,1],[5,3],[9,8]])]),5);
  assert.equal(latestCommon([a,new Map([[4,1]])]),undefined);
  assert.equal(measure(a,"mean",2),2);
  assert.equal(measure(a,"mean",4),undefined);
  assert.equal(measure(a,"auc"),22);
  assert.equal(measure(new Map([[4,1]]),"auc"),undefined);
});
test("configuration parser separates nested and dotted keys and keeps multiline text", () => {
  const c=flattenSettings({model:"-- PointConvVAE Config --\nlatent_dim: 256\noptimizer: Adam (\n  lr: 0.001\n)", "a.b":true, a:{b:null}, flags:["x",2]});
  assert.equal(c.get("model.(type)"),"PointConvVAE");
  assert.equal(c.get("model.optimizer"),"Adam (\n  lr: 0.001\n)");
  assert.equal(c.get("a.b"),"null");
  assert.equal(c.get("a\\.b"),"true");
  assert.equal(c.get("flags"),'["x",2]');
});
test("nearest figure step uses earlier image on ties and handles empty histories",()=>{
  assert.equal(nearestStep([10,30],20),10);
  assert.equal(nearestStep([10,30],29),30);
  assert.equal(nearestStep([],1),undefined);
});
test("history caps samples, isolates runs and nodes, and leaves stale readings blank",()=>{
  const s={run:{id:"x"},progress:{rate:5},learning_rate:{applied:.001,pending:.003},system:{gpu_util:60},nodes:[
    {node_id:"a",connected:true,system:{gpus:[{index:0,utilization:10}]}},
    {node_id:"b",connected:false,system:{gpus:[{index:0,utilization:20}]}}
  ],status:"training",connected:true};
  let history;
  for(let i=0;i<700;i++) history=appendSample(history,{...s,server_time:i/2});
  assert.equal(history.samples.length,300);
  assert.deepEqual(history.samples.at(-1).values,{"0/util":60,"a/0/util":10,rate:5,lr:.001});
  history=appendSample(history,{...s,server_time:360,run:{id:"y"},connected:false});
  assert.equal(history.samples.length,1);
  assert.deepEqual(history.samples[0].values,{});
});
