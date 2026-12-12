const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const [url, out, mode] = process.argv.slice(2);

async function exercise(browser) {
  const page = await browser.newPage({viewport:{width:1440,height:920}});
  page.setDefaultTimeout(8000);
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  const el = s => page.locator(s);
  const pause = ms => page.waitForTimeout(ms);
  const shot = async name => {
    await page.mouse.move(1,1);
    await pause(200);
    await page.screenshot({path:out+"/"+name+".png"});
  };
  const address = url+"/?dataset=Dataset&model=Model&run=D";
  await page.goto(address);
  await el(".curve-card canvas").nth(3).waitFor();
  await el(".summary-panel textarea").waitFor();
  if (mode==="bench") {
    await shot("desktop");
    const mark = await page.evaluate(()=>{performance.setResourceTimingBufferSize(5000);return performance.now();});
    const delays = await page.evaluate(async () => {
      const delays = [];
      const end = performance.now()+11000;
      const compare = setInterval(()=>fetch("/api/comparison"),1000);
      while (performance.now()<end) {
        const start = performance.now();
        await fetch("/api/status").then(r=>r.json());
        delays.push(performance.now()-start);
        await new Promise(resolve=>setTimeout(resolve,25));
      }
      clearInterval(compare);
      return delays.sort((a,b)=>a-b);
    });
    const responses = await page.evaluate(t=>performance.getEntriesByType("resource")
      .filter(e=>e.startTime>=t && e.name.includes("/scalars?")).map(e=>[e.name,e.encodedBodySize]),mark);
    console.log("Scalar requests",responses.length,"completed",responses.filter(([name])=>!name.includes("/D/")).length,
      "bytes",responses.reduce((a,b)=>a+b[1],0),"status latency ms p95",delays[Math.floor(delays.length*.95)],"max",delays.at(-1));
    await el(".manage-tree").scrollIntoViewIfNeeded();
    await shot("desktop-tree");
    await page.setViewportSize({width:390,height:840});
    await el(".manage-tree").scrollIntoViewIfNeeded();
    await shot("mobile-tree");
  }
  if (mode==="failure") {
    const comments = el(".summary-panel textarea");
    await comments.fill("recoverable");
    // Simulate a caller that receives no HTTP response at all.
    await page.route("**/comments", () => {}, {times:1});
    const save = el(".summary-actions-inline button").first();
    await save.click();
    assert((await page.request.post(url+"/test-finish",{data:{run_id:"active",status:"error"}})).ok());
    await el('.figure-card img[alt$="11000"]').waitFor();
    await el(".summary-meta dd").filter({hasText:"error"}).waitFor();
    await el(".curve-live-pill").first().waitFor({state:"detached"});
    await el(".summary-panel [role=alert]").waitFor({timeout:16000});
    assert.equal(await comments.inputValue(),"recoverable");
    await save.click();
    await save.waitFor({state:"detached"});
    console.log("Error completion and timed-out comment retry passed");
  }
  if (mode==="regression") {
    const button = name => page.getByRole("button",{name,exact:true});
    const wait = async (fn, label) => {
      for (let i=0;i<80;i++) { if (await fn()) return; await pause(100); }
      throw new Error(label);
    };
    const fail = path => page.route("**/"+path, route=>route.fulfill({status:500,body:"Simulated failure"}),{times:1});
    const del = el(".summary-actions .btn-danger");
    assert(await del.isDisabled());
    assert.match(await del.getAttribute("title"), /trainer/);
    await el(".history-line svg").first().waitFor();
    await fail("learning-rate");
    await el(".lr-form input").fill(".012");
    await button("Apply").click();
    await el(".lr-error").waitFor();
    assert.equal(await el(".lr-form input").inputValue(),".012");
    await button("Apply").click();
    await wait(async()=> (await el(".lr-values-value").last().innerText()).includes("0.012"),"missing pending rate");
    assert.equal(await el(".lr-values-value").first().innerText(),"—");
    await fail("star");
    await button("☆ Star").click();
    await el(".save-problem").waitFor();
    await button("Retry").click();
    await el(".tree-run.selected .tree-star-btn.on").waitFor();
    await button("★ Unstar").click();
    await el(".tree-run.selected .tree-star-btn:not(.on)").waitFor();
    await el(".tree-run.selected .color-circle-btn").click();
    await el(".color-picker-preset").first().click();
    await wait(async()=> (await el(".summary-run-title").getAttribute("style"))?.includes("border"),"color update");
    await fail("comments");
    const comments = el(".summary-panel textarea");
    await comments.fill("save me");
    await button("Save").click();
    await el(".summary-panel [role=alert]").waitFor();
    assert.equal(await comments.inputValue(),"save me");
    await button("Save").click();
    await button("Save").waitFor({state:"detached"});
    await comments.fill("unsaved");
    console.log("Controls passed");

    const card = el(".curve-card").filter({hasText:"Train/Main"}).first();
    await card.locator(".skip-btn").click();
    const skip = card.locator(".skip-popover input");
    await skip.fill("9");
    await card.locator(".curve-empty").waitFor();
    await skip.fill("3");
    await card.locator(".curve-legend").waitFor();
    assert.match(await card.locator("th").nth(5).getAttribute("title"), /1,?999/);
    assert.equal(await card.locator("tbody tr").first().locator("td").nth(5).innerText(), "5.000e-4");
    await card.locator(".gear-btn").click();
    await card.locator(".gear-row-toggle input").check();
    await card.locator(".gear-btn").click();
    await card.evaluate(e=>e.scrollIntoView({block:"center"}));
    await pause(300);
    const over = card.locator(".u-over");
    const zoom = async () => {
      const r=await over.boundingBox();
      await page.mouse.move(r.x+r.width*.25,r.y+r.height*.15);
      await page.mouse.down();
      await page.mouse.move(r.x+r.width*.85,r.y+r.height*.8,{steps:10});
      await page.mouse.up();
      await page.mouse.move(1,1);
      await pause(300);
    };
    const canvas = () => card.locator("canvas").evaluate(canvas=>canvas.toDataURL());
    await page.mouse.move(1,1);
    await pause(200);
    const initial = await canvas();
    await zoom();
    assert((await canvas())!==initial,"zoom did not affect chart");
    await card.locator('[aria-label="Reset zoom to fit data"]').click();
    await page.mouse.move(1,1);
    await pause(350);
    assert((await canvas())===initial,"reset did not restore chart");
    await zoom();
    const zoomed = await canvas();
    const curveSave = page.waitForEvent("download");
    await over.click({button:"right"});
    await button("💾 Save as Image").click();
    assert.equal((await curveSave).suggestedFilename(),"Train_Main.png");
    await page.mouse.move(1,1);
    const markers = await card.locator("th").evaluateAll(a=>a.slice(5,7).map(e=>e.title));
    await page.evaluate(()=>window.scrollTo(0,document.body.scrollHeight));
    await el(".training-strip").waitFor();
    console.log("Skip, markers, log zoom and reset passed");

    const other = await browser.newPage();
    other.on("pageerror", e => errors.push(e.message));
    other.setDefaultTimeout(8000);
    const cmp = s => other.locator(s);
    await other.goto(url+"/compare");
    await cmp(".scatter-dot").nth(3).waitFor();
    await cmp(".parameter-panel tr.changed").first().waitFor();
    assert.equal(await cmp('[aria-label="Runs to compare"]').count(),0);
    const leaf = cmp('.tree-row-leaf input[type="checkbox"]').first();
    const group = cmp('.tree-model .tree-row-group input[type="checkbox"]').first();
    await leaf.uncheck();
    await wait(async()=>await cmp(".scatter-dot").count()===3 &&
      await cmp(".parameter-panel thead button").count()===3,"tree selection did not update comparison");
    await group.check();
    await group.uncheck();
    await cmp(".comparison-empty").filter({hasText:"Check runs"}).waitFor();
    await cmp(".parameter-panel").getByText("Check runs in the tree to compare their settings.").waitFor();
    await group.check();
    await cmp(".scatter-dot").nth(3).waitFor();
    await cmp(".frontier-controls input").check();
    await cmp(".pareto path").first().waitFor();
    assert.equal(Number(await cmp(".pareto path").first().getAttribute("opacity")),.06);
    await other.getByLabel("X source").selectOption("runs");
    await other.getByLabel("X grouping").selectOption("model");
    assert(await cmp('[aria-label="Y source"] option[value=runs]').isDisabled());
    await other.getByLabel("Y field").selectOption("Train/Main");
    await cmp(".run-bar").nth(3).waitFor();
    await leaf.uncheck();
    await wait(async()=>await cmp(".run-bar").count()===3,"tree selection did not update bars");
    await leaf.check();
    await cmp(".run-bar").nth(3).waitFor();
    const bars=await cmp(".run-bar").evaluateAll(a=>a.map(b=>b.getBBox()).map(({x,width})=>[x,width]));
    assert(Math.abs(bars[0][0]+bars[0][1]-bars[1][0])<.1);
    await pause(250);
    const reads = [], comparisons = [];
    page.on("request", r=>{if(r.url().includes("/api/runs/")) reads.push(r.url());});
    other.on("response", async r=>{if(r.url().endsWith("/api/comparison")) comparisons.push(await r.json());});
    assert((await page.request.post(url+"/test-finish",{data:{run_id:"active",status:"done"}})).ok());
    await el('.figure-card img[alt$="11000"]').waitFor();
    await wait(async()=>await del.isEnabled() && comparisons.length,"terminal state");
    await pause(400);
    assert.equal(await el(".curve-live-pill").count(),0);
    assert.equal(await comments.inputValue(),"unsaved");
    assert.deepEqual(await card.locator("th").evaluateAll(a=>a.slice(5,7).map(e=>e.title)),markers);
    assert((await canvas())===zoomed,"terminal refresh changed zoom");
    assert.equal(comparisons[0].find(r=>r.run_name==="D").metrics["Train/Main"].last,.00001);
    assert.equal(reads.filter(r=>r.includes("/scalars?")).length,4);
    assert.equal(reads.filter(r=>r.includes("/figures?")).length,1);
    assert.equal(reads.filter(r=>r.endsWith("/summary")).length,1);
    assert(reads.every(r=>r.includes("/D/")));
    assert((await page.request.post(url+"/test-profile")).ok());
    await wait(()=>comparisons.length>=2,"late profile");
    await pause(300);
    assert.equal(comparisons.length,2);
    assert.equal(comparisons[1].find(r=>r.run_name==="D").measurements.forward_flops,9876);
    assert.equal(reads.filter(r=>r.includes("/scalars?")).length,4);
    await other.getByLabel("Y statistic").selectOption("auc");
    await cmp(".axis-picker small").filter({hasText:"11000"}).waitFor();
    await other.getByLabel("X source").selectOption("hparams");
    await other.getByLabel("Y source").selectOption("runs");
    assert(await cmp('[aria-label="X source"] option[value=runs]').isDisabled());
    console.log("Completion, comparison and late profile passed");

    await button("Compare figures").click();
    await el(".sync-viewer img").nth(3).waitFor();
    await button("Previous step").click();
    await page.getByLabel("Comparison mode").selectOption("Difference");
    await el(".sync-viewer canvas").waitFor();
    await page.getByLabel("Comparison mode").selectOption("Grid");
    const save = page.waitForEvent("download");
    await button("Save grid PNG").click();
    const download=await save;
    assert.match(download.suggestedFilename(),/\.png$/);
    assert.equal(await download.failure(),null);
    await button("Close").click();
    await el(".figure-card").first().click();
    await el(".figure-popup img").waitFor();
    await button("Close").click();
    console.log("Synchronized figures and PNG export passed");

    await page.route("**/api/global_settings",async route=>{
      const response = await route.fetch();
      await pause(300);
      await route.fulfill({response});
    },{times:1});
    await el(".note-add-card").click();
    await page.getByLabel("Note content").pressSequentially("last edit");
    const saved = async()=> (await (await page.request.get(url+"/api/global_settings")).json())["notes.cards"]?.[0]?.content;
    await wait(async()=>await saved()==="last edit","delayed edit lost");
    await other.locator(".comparison-link").click();
    await cmp(".note-add-card").click();
    await cmp(".save-problem").filter({hasText:"another tab"}).waitFor();
    assert.equal(await saved(),"last edit");
    await other.close();
    await page.reload();
    await el(".note-card-title").first().click();
    assert.equal(await page.getByLabel("Note content").inputValue(),"last edit");
    assert.equal(await comments.inputValue(),"save me");
    await el(".curves-toolbar button").click();
    await wait(()=>reads.filter(r=>r.includes("/scalars?")).length>=36,"manual refresh");
    console.log("Delayed edits, two tabs, reload and manual refresh passed");
    for(const dark of [false,true]) {
      if(dark) await el(".theme-toggle").click();
      for(const width of [1440,390]) {
        await page.setViewportSize({width,height:920});
        await el(".manage-tree").scrollIntoViewIfNeeded();
        await shot((dark?"dark":"light")+"-"+width);
        const bounds=await el(".tree-row-leaf").evaluateAll(rows=>rows.map(row=>{
          const box=s=>row.querySelector(s).getBoundingClientRect();
          return [box(".tree-star-btn").right,box(".color-circle-btn").right,row.closest(".manage-tree").getBoundingClientRect().right];
        }));
        assert.equal(bounds.length,4);
        assert(bounds.every(([star,color,end])=>color<=end&&star<color&&Math.abs(star-bounds[0][0])<1));
      }
    }
    console.log("Responsive layouts passed");
  }
  assert.deepEqual(errors,[]);
}
(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROME_BIN});
  try { await exercise(browser); } finally { await browser.close(); }
})().catch(e=>{console.error(e); process.exitCode=1;});
