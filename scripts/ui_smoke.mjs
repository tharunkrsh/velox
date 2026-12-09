// End-to-end check of the VELOX web UI in headless Chrome. No dependencies:
// Node >= 22 (built-in WebSocket) and a local Chrome or Edge.
//
//   uv run velox serve --no-open        # terminal 1
//   node scripts/ui_smoke.mjs           # terminal 2
//
// Env: VELOX_URL (default http://127.0.0.1:8765), CHROME (browser path),
// OUT_DIR (screenshots; default the OS temp dir). Exit code 1 on any failure.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const BASE = (process.env.VELOX_URL || "http://127.0.0.1:8765").replace(/\/$/, "");
const FIXTURE = join(ROOT, "tests", "fixtures", "futures_journal.csv");
const OUT_DIR = process.env.OUT_DIR || tmpdir();
const PORT = 9333 + Math.floor(Math.random() * 500);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ── browser ───────────────────────────────────────────────────────────────────
const chromePath = [
  process.env.CHROME,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
].find((p) => p && existsSync(p));
if (!chromePath) { console.error("no Chrome/Edge found; set CHROME"); process.exit(2); }
try { await fetch(BASE + "/api/health"); } catch {
  console.error(`VELOX is not running at ${BASE}; start it with: uv run velox serve --no-open`);
  process.exit(2);
}
const profile = mkdtempSync(join(tmpdir(), "velox-ui-"));
const chrome = spawn(chromePath, ["--headless=new", `--remote-debugging-port=${PORT}`,
  `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check", "about:blank"],
  { stdio: "ignore" });
async function cleanup() {
  chrome.kill();
  await sleep(500);
  try { rmSync(profile, { recursive: true, force: true }); } catch { /* Chrome may hold it */ }
}
let target;
for (let i = 0; i < 50 && !target; i++) {
  try {
    target = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`,
                                { method: "PUT" })).json();
  } catch { await sleep(200); }
}
if (!target) { await cleanup(); console.error("Chrome did not start"); process.exit(2); }

// ── DevTools protocol ─────────────────────────────────────────────────────────
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
const problems = [];
const pending = new Map();
let id = 0;
ws.addEventListener("message", (m) => {
  const msg = JSON.parse(m.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); return; }
  const p = msg.params;
  if (msg.method === "Runtime.exceptionThrown") {
    problems.push("exception: " + (p.exceptionDetails.exception?.description || p.exceptionDetails.text));
  }
  if (msg.method === "Log.entryAdded" && p.entry.level === "error") {
    problems.push(`log: ${p.entry.text} ${p.entry.url || ""}`);
  }
  if (msg.method === "Runtime.consoleAPICalled" && p.type === "error") {
    problems.push("console: " + p.args.map((a) => a.value ?? a.description).join(" "));
  }
});
const send = (method, params = {}) => new Promise((ok, fail) => {
  const i = ++id;
  pending.set(i, (msg) => (msg.error ? fail(new Error(`${method}: ${msg.error.message}`)) : ok(msg.result)));
  ws.send(JSON.stringify({ id: i, method, params }));
});
async function evaluate(expression) {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(`eval failed: ${expression}\n${JSON.stringify(r.exceptionDetails)}`);
  return r.result.value;
}
async function waitFor(expression, timeout = 15000) {
  for (const t0 = Date.now(); Date.now() - t0 < timeout; await sleep(150)) {
    if (await evaluate(expression)) return true;
  }
  return false;
}
async function viewport(width, height = 900) {
  await send("Emulation.setDeviceMetricsOverride",
             { width, height, deviceScaleFactor: 1, mobile: width < 500 });
}
async function screenshot(name, width) {
  await viewport(width);
  await sleep(300);
  const { contentSize } = await send("Page.getLayoutMetrics");
  await viewport(width, Math.min(Math.ceil(contentSize.height), 6000));
  await sleep(300);
  const { data } = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(OUT_DIR, name), Buffer.from(data, "base64"));
}
const set = (elId, value, event = "change") => evaluate(`(() => {
  const e = document.getElementById(${JSON.stringify(elId)});
  e.value = ${JSON.stringify(value)}; e.dispatchEvent(new Event(${JSON.stringify(event)})); })()`);
const text = (elId) => evaluate(`document.getElementById(${JSON.stringify(elId)}).textContent`);
const hidden = (elId) => evaluate(`document.getElementById(${JSON.stringify(elId)}).hidden`);
// capture what a download button saves, without saving it
const download = (elId) => evaluate(`new Promise((resolve) => {
  const orig = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () {
    HTMLAnchorElement.prototype.click = orig; resolve(this.download + "|" + this.href.slice(0, 5)); };
  document.getElementById(${JSON.stringify(elId)}).click();
  setTimeout(() => resolve("timeout"), 15000); })`);

// ── checks ────────────────────────────────────────────────────────────────────
const results = [];
const check = (name, ok, extra = "") => results.push([ok ? "PASS" : "FAIL", name, extra]);
const INSPECTED = `/trades over/.test(document.getElementById('inspect').textContent)`;

for (const d of ["Runtime", "Log", "Page", "DOM"]) await send(d + ".enable");
await viewport(1280);
await send("Page.navigate", { url: BASE + "/" });

if (!(await waitFor(`!!document.querySelector('#preset option')`))) {
  console.error(`FAIL the UI at ${BASE}/ did not load its presets (is that really VELOX?)`);
  ws.close();
  await cleanup();
  process.exit(1);
}
check("meta loaded", true);
check("default paths", (await evaluate(`document.forms[0].elements.n_paths.value`)) === "10000");
check("default haircuts", (await evaluate(`document.forms[0].elements.haircuts.value`)) === "0.25, 0.5");
check("intra-trade models", (await evaluate(`document.querySelectorAll('#intratrade option').length`)) >= 4);
check("presets grouped by firm",
  (await evaluate(`[...document.querySelectorAll('#preset optgroup')].map((g) => g.label).join("|")`))
    .includes("Samuel & Co Trading"));

await set("preset", "topstep-50k");
await set("tz", "America/Chicago", "input");
check("preset hint", (await text("preset-hint")).includes("17:00 America/Chicago"));
const { root } = await send("DOM.getDocument");
const { nodeId } = await send("DOM.querySelector", { nodeId: root.nodeId, selector: "#file" });
await send("DOM.setFileInputFiles", { nodeId, files: [FIXTURE] });
await evaluate(`document.getElementById('file').dispatchEvent(new Event('change'))`);
check("data-quality preview",
      (await waitFor(INSPECTED)) && !(await evaluate(`document.getElementById('inspect').classList.contains('bad')`)),
      (await text("inspect")).slice(0, 120));

await set("tz", "Mars/Olympus");
check("preview shows server errors", await waitFor(
  `document.getElementById('inspect').classList.contains('bad') && /unknown timezone/.test(document.getElementById('inspect').textContent)`));
await set("tz", "America/Chicago");
await waitFor(INSPECTED);

await evaluate(`document.getElementById('run').click()`);
check("fee is required", await waitFor(
  `!document.getElementById('error').hidden && /fee/i.test(document.getElementById('error').textContent)`, 3000));

await set("format", "tradovate");
check("commission shown for gross-P&L formats", !(await hidden("commission-field")));
await set("format", "generic");
check("commission hidden otherwise", await hidden("commission-field"));
await waitFor(INSPECTED);

await evaluate(`(() => { document.getElementById('fee').value = '49';
  document.forms[0].elements.n_paths.value = '2000'; document.getElementById('run').click(); })()`);
check("run button disabled while running", await waitFor(`document.getElementById('run').disabled`, 3000));
check("simulation finished", await waitFor(`/^Done in/.test(document.getElementById('status').textContent)`, 120000),
      `${await text("status")} ${await text("error")}`);
check("report rendered", await evaluate(`!document.getElementById('results').hidden
  && document.querySelectorAll('#velox-root .tile').length === 5
  && document.querySelectorAll('#velox-root svg.chart').length >= 3`));
check("error cleared", await hidden("error"));
check("run button re-enabled", !(await evaluate(`document.getElementById('run').disabled`)));
check("report endpoint rejects a bad body", (await evaluate(`fetch('/api/report', { method: 'POST',
  headers: {'Content-Type': 'application/json'}, body: 'null' }).then((r) => r.status)`)) === 422);
const html = await download("dl-html");
check("tearsheet download", html === "velox-topstep-50k-tearsheet.html|blob:", html);
const json = await download("dl-json");
check("JSON download", json === "velox-topstep-50k-result.json|blob:", json);

// funded-account mode: an instant-funded preset resumed from the dashboard numbers
await set("preset", "samuel-instant-100k");
check("instant-funded preset opens the funded section",
      await evaluate(`document.getElementById('funded-start').open`));
const fillStart = (floor) => evaluate(`(() => { const f = document.forms[0].elements;
  document.getElementById('fee').value = '0'; f.monthly_fee.value = '150';
  f.start_balance.value = '102000'; f.start_max_loss_floor.value = ${JSON.stringify(floor)};
  document.getElementById('status').textContent = ''; document.getElementById('run').click(); })()`);
await fillStart("95000");
check("a floor the rules cannot produce is rejected", await waitFor(
  `!document.getElementById('error').hidden && /does not fit the rules/.test(document.getElementById('error').textContent)`, 60000),
  await text("error"));
await fillStart("97500");
check("funded simulation finished", await waitFor(`/^Done in/.test(document.getElementById('status').textContent)`, 120000),
      `${await text("status")} ${await text("error")}`);
check("funded outlook rendered", await evaluate(`(() => {
  const t = document.getElementById('velox-root').textContent;
  return /Reach your first payout/.test(t) && /Breach before that payout/.test(t)
    && /When your first payout arrives/.test(t) && !/Pass probability by position size/.test(t)
    && document.querySelectorAll('#velox-root svg.chart').length >= 4; })()`));
await evaluate(`window.scrollTo(0, 0)`);
await screenshot("ui_funded.png", 1280);

await evaluate(`window.scrollTo(0, 0)`);
await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }] });
await screenshot("ui_light.png", 1280);
await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
await screenshot("ui_dark.png", 1280);
await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }] });
await viewport(390);
await sleep(400);
const [scrollW, innerW] = await evaluate(`[document.documentElement.scrollWidth, window.innerWidth]`);
check("no horizontal scroll at 390px", scrollW <= innerW + 1, `${scrollW} vs ${innerW}`);
await screenshot("ui_mobile.png", 390);

// the deliberate error checks above produce expected HTTP 422s
const unexpected = problems.filter((p) => !/status of 422/.test(p));
check("no unexpected console errors", unexpected.length === 0, unexpected.join(" | "));

ws.close();
await cleanup();
for (const [status, name, extra] of results) console.log(status, name, extra ? `-- ${extra}` : "");
console.log("screenshots in", OUT_DIR, "(ui_light.png, ui_dark.png, ui_mobile.png)");
process.exit(results.some((r) => r[0] === "FAIL") ? 1 : 0);
