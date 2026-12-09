/* VELOX web simulator: the form, the data-quality preview and the result view.
 *
 * The server is stateless: every call uploads the trade log again. The result is
 * drawn by renderVelox() from renderer.js, the same code as the offline tearsheet.
 * Strings from the server are inserted with textContent, never innerHTML.
 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const form = $("sim-form");
  const state = { meta: null, resultText: null, result: null, inspectSeq: 0, timer: null };
  // per-browser convenience only: the last firm/preset and costs, never results
  const STORE_KEY = "velox.form.v1";
  const REMEMBERED = ["preset", "format", "tz", "fee", "monthly-fee", "balance", "commission"];

  const money = (v) => (v == null || !isFinite(v) ? "–" :
    (v < 0 ? "−$" : "$") + Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 0 }));
  const pct = (p) => (p == null ? "–" : (p * 100).toFixed(1) + "%");

  function el(tag, text, cls) {
    const n = document.createElement(tag);
    if (text != null) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }

  function errorText(body, status) {
    const d = body && body.detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) {  // FastAPI's own validation errors
      return d.map((e) => `${(e.loc || []).filter((x) => x !== "body").join(".")}: ${e.msg}`).join("; ");
    }
    if (status === 413) return "The file is too large for the simulator.";
    return `request failed (HTTP ${status})`;
  }

  async function call(url, opts) {
    let res;
    try {
      res = await fetch(url, opts);
    } catch (_) {
      throw new Error("Could not reach the VELOX server. Is `velox serve` still running?");
    }
    const text = await res.text();
    let body = null;
    try { body = JSON.parse(text); } catch (_) { /* HTML or empty */ }
    if (!res.ok) throw new Error(errorText(body, res.status));
    return { res, text, body };
  }

  function remember() {
    try {
      const saved = {};
      for (const id of REMEMBERED) saved[id] = $(id).value;
      localStorage.setItem(STORE_KEY, JSON.stringify(saved));
    } catch (_) { /* storage blocked: nothing to remember */ }
  }

  function recall() {
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(STORE_KEY) || "null"); } catch (_) { return; }
    if (!saved || typeof saved !== "object") return;
    for (const id of REMEMBERED) {
      const v = saved[id];
      if (typeof v !== "string") continue;
      const input = $(id);
      if (input.tagName === "SELECT" && ![...input.options].some((o) => o.value === v)) continue;
      input.value = v;
    }
  }

  // ── inline validation ─────────────────────────────────────────────────────
  // Each number field shows its own message under it; the run is blocked until
  // every message is cleared. The server validates again (the API is public).
  function fieldError(input, message) {
    const label = input.closest(".field") || input.parentElement;
    let msg = label.querySelector(".field-error");
    if (!message) {
      input.removeAttribute("aria-invalid");
      if (msg) msg.remove();
      return;
    }
    input.setAttribute("aria-invalid", "true");
    if (!msg) {
      msg = el("span", null, "field-error");
      msg.id = `${input.name || input.id}-error`;
      input.setAttribute("aria-describedby", msg.id);
      label.append(msg);
    }
    msg.textContent = message;
  }

  const fmtNum = (v) => Number(v).toLocaleString("en-US", { maximumFractionDigits: 2 });

  function checkInput(input) {
    if (input.type !== "number") return "";
    const v = input.validity;
    if (v.badInput) return "Enter a number (digits only, no commas or currency signs).";
    if (input.value === "") return input.required ? requiredMessage(input) : "";
    const x = Number(input.value);
    if (!isFinite(x)) return "Enter a finite number.";
    if (input.min !== "" && x < Number(input.min)) return `Must be at least ${fmtNum(input.min)}.`;
    if (input.max !== "" && x > Number(input.max)) return `Must be at most ${fmtNum(input.max)}.`;
    if ("int" in input.dataset && !Number.isInteger(x)) return "Enter a whole number.";
    return "";
  }

  function requiredMessage(input) {
    return input.id === "fee" ? "Enter the fee you pay (0 if none)." : "Required.";
  }

  // rules that involve two fields
  function crossChecks() {
    const f = form.elements, out = [];
    const kmin = f.k_min.value === "" ? null : Number(f.k_min.value);
    const kmax = f.k_max.value === "" ? null : Number(f.k_max.value);
    if (kmin != null && kmax != null && kmax < kmin) {
      out.push([f.k_max, "Must be at least the smallest size."]);
    }
    const bal = f.start_balance.value === "" ? null : Number(f.start_balance.value);
    const floor = f.start_max_loss_floor.value === "" ? null : Number(f.start_max_loss_floor.value);
    if (bal == null && [...form.querySelectorAll("[data-start]")].some((i) => i.value !== "")) {
      out.push([f.start_balance, "Enter your current balance, or clear this section."]);
    }
    if (bal != null && floor != null && floor >= bal) {
      out.push([f.start_max_loss_floor, "At or above your balance: the account would already " +
                                        "be breached. Check both numbers."]);
    }
    return out;
  }

  // returns the first invalid input (null when the form is valid)
  function validate(only) {
    let first = null;
    const inputs = [...form.querySelectorAll("input[type=number]")];
    const messages = new Map(inputs.map((i) => [i, checkInput(i)]));
    for (const [input, m] of crossChecks()) if (!messages.get(input)) messages.set(input, m);
    for (const [input, m] of messages) {
      if (only && input !== only && !input.hasAttribute("aria-invalid")) continue;
      fieldError(input, m);
      if (m && !first) first = input;
    }
    return first;
  }

  // ── form setup from /api/meta ─────────────────────────────────────────────
  function fillDefaults(defaults) {
    for (const input of form.querySelectorAll("[data-req]")) {
      const v = defaults[input.name];
      if (v == null) continue;
      input.value = Array.isArray(v) ? v.join(", ") : String(v);
    }
  }

  // "Samuel & Co Get Funded 100K" under "Samuel & Co Trading" -> "Get Funded 100K":
  // drop the longest leading run of the firm's words (case-insensitive)
  function withoutFirm(name, firm) {
    const words = firm.split(/\s+/);
    for (let n = words.length; n > 0; n--) {
      const prefix = words.slice(0, n).join(" ") + " ";
      if (name.toLowerCase().startsWith(prefix.toLowerCase()) && name.length > prefix.length) {
        return name.slice(prefix.length);
      }
    }
    return name;
  }

  function setupMeta(meta) {
    state.meta = meta;
    const preset = $("preset");
    // one option group per firm, in the order the API lists them
    const groups = new Map();
    for (const p of meta.presets) {
      const firm = p.firm || "Other";
      if (!groups.has(firm)) {
        const g = document.createElement("optgroup");
        g.label = firm;
        groups.set(firm, g);
        preset.append(g);
      }
      // the group already names the firm, so drop it from the start of the name
      const name = withoutFirm(p.name, firm);
      const o = el("option", `${name} · ${money(p.initial_balance)}`);
      o.value = p.id;
      o.title = p.name;
      groups.get(firm).append(o);
    }
    const intra = $("intratrade");
    for (const m of meta.intratrade_models) {
      const o = el("option", m);
      o.value = m;
      intra.append(o);
    }
    fillDefaults(meta.defaults);
    const paths = form.elements.n_paths;
    paths.max = meta.limits.max_paths;
    if (meta.limits.max_balance) $("balance").max = meta.limits.max_balance;
    recall();
    onPreset();
    onFormat();
  }

  function currentPreset() {
    return state.meta.presets.find((p) => p.id === $("preset").value);
  }

  function onPreset() {
    const p = currentPreset();
    if (!p) return;
    const parts = [
      [...p.phases, p.funded].filter(Boolean).join(" → "),
      `trading day rolls at ${p.rollover} ${p.timezone}`,
      `rules verified ${p.verified_at}`,
    ];
    $("preset-hint").textContent = parts.join(" · ");
    const q = $("preset-questions");
    q.hidden = !p.needs_verification.length;
    q.querySelector("summary").textContent =
      `${p.needs_verification.length} open rule question${p.needs_verification.length === 1 ? "" : "s"}` +
      " (check these with the firm)";
    q.querySelector("ul").replaceChildren(...p.needs_verification.map((t) => el("li", t)));
    $("balance").placeholder = String(p.initial_balance);
    form.elements.activation_fee.placeholder = String(p.activation_fee);
    const instant = !p.phases.length;
    $("funded-start-hint").textContent = instant
      ? "This is a funded account from day one. Leave this blank to simulate a brand-new " +
        "account, or enter your dashboard numbers to simulate what comes next for yours. " +
        "Amounts are in the account's own units."
      : "Already funded? Enter where your account stands today to simulate only what comes " +
        "next: the evaluation is skipped, and the results show your chance of reaching the " +
        "next payout before a breach. The challenge and activation fees count as already paid " +
        "and are not charged (a fee the firm refunds with the first payout is still counted). " +
        "Amounts are in the funded account's own units.";
    // instant-funded presets have no evaluation: the funded-account section is the main input
    if (instant) $("funded-start").open = true;
  }

  function onFormat() {
    const f = state.meta.formats.find((x) => x.id === $("format").value);
    $("commission-field").hidden = !f.gross_pnl;
    if (!f.gross_pnl) $("commission").value = "0";
    $("tz-hint").textContent = f.needs_timezone
      ? "Required: this export has no UTC offset. Use the broker server's or report's timezone."
      : "Needed when timestamps have no UTC offset. Broker server time is rarely UTC.";
  }

  // ── multipart body shared by /api/inspect and /api/simulate ───────────────
  function logForm() {
    const fd = new FormData();
    fd.append("file", $("file").files[0]);
    fd.append("format", $("format").value);
    fd.append("preset", $("preset").value);
    const pf = $("preset-file").files[0];
    if (pf) fd.append("preset_file", pf);
    if ($("tz").value.trim()) fd.append("tz", $("tz").value.trim());
    if (!$("commission-field").hidden && $("commission").value) {
      fd.append("commission_per_unit", $("commission").value);
    }
    if ($("balance").value) fd.append("balance", $("balance").value);
    return fd;
  }

  function settings() {
    const req = { challenge_fee: Number($("fee").value) };
    for (const input of form.querySelectorAll("[data-req]")) {
      const raw = input.value.trim();
      if (raw === "") continue;  // blank = server default
      if (input.tagName === "SELECT") req[input.name] = raw;
      else if ("list" in input.dataset) {
        const xs = raw.split(",").map((x) => x.trim()).filter(Boolean).map(Number);
        if (xs.some((x) => !isFinite(x) || x < 0 || x > 1)) {
          fieldError(input, "Comma-separated shares from 0 to 1, e.g. 0.25, 0.5.");
          throw Object.assign(new Error("Fix the highlighted field."), { input });
        }
        fieldError(input, "");
        req[input.name] = xs;
      } else if ("int" in input.dataset) req[input.name] = parseInt(raw, 10);
      else req[input.name] = Number(raw);
    }
    const start = fundedStart();
    if (start) req.start = start;
    return req;
  }

  // existing funded account: only sent when a field is filled in (validate() has
  // already required the current balance then)
  function fundedStart() {
    const start = {};
    for (const input of form.querySelectorAll("[data-start]")) {
      const raw = input.value.trim();
      if (raw === "") continue;
      start[input.name.replace(/^start_/, "")] = "int" in input.dataset ? parseInt(raw, 10) : Number(raw);
    }
    return Object.keys(start).length ? start : null;
  }

  // ── data-quality preview ──────────────────────────────────────────────────
  let inspectDebounce = null;
  function scheduleInspect() {
    clearTimeout(inspectDebounce);
    inspectDebounce = setTimeout(inspect, 250);
  }

  function formatSwitch(message) {
    // the server names the format a mis-chosen file looks like
    const m = /choose that format \((\w+)\)/.exec(message);
    if (!m || !state.meta.formats.some((f) => f.id === m[1])) return null;
    const b = el("button", `Switch to ${$("format").querySelector(`option[value="${m[1]}"]`).textContent}`);
    b.type = "button";
    b.addEventListener("click", () => { $("format").value = m[1]; onFormat(); changed(); scheduleInspect(); });
    return b;
  }

  async function inspect() {
    const box = $("inspect");
    if (!$("file").files[0]) { box.hidden = true; return; }
    const seq = ++state.inspectSeq;
    const fd = logForm();
    fd.append("intratrade", form.elements.intratrade.value || "auto");
    box.hidden = false;
    box.className = "inspect";
    box.replaceChildren(el("p", "Checking the trade log…"));
    try {
      const { body } = await call("/api/inspect", { method: "POST", body: fd });
      if (seq !== state.inspectSeq) return;  // a newer check is running
      const q = body.quality, t = body.trades, d = body.days;
      const first = q.first_trade.slice(0, 10), last = q.last_trade.slice(0, 10);
      const facts = [
        ["Trades", q.n_trades.toLocaleString()],
        ["Trading days", `${q.n_trading_days} (${first} to ${last})`],
        ["Total P&L", money(t.total)],
        ["Win rate", pct(t.win_rate)],
        ["Best / worst day", `${money(d.best)} / ${money(d.worst)}`],
        ["Intra-trade model", q.intratrade_model],
      ];
      const dl = el("dl", null, "facts");
      for (const [k, v] of facts) {
        const pair = el("div");
        pair.append(el("dt", k), el("dd", v));
        dl.append(pair);
      }
      fieldError($("tz"), "");
      box.replaceChildren(el("p", `Trade log read OK (days counted on the ${body.ruleset.name} calendar).`, "ok"), dl);
      if (q.warnings.length) {
        const ul = el("ul");
        q.warnings.forEach((w) => ul.append(el("li", w)));
        box.append(ul);
      }
    } catch (e) {
      if (seq !== state.inspectSeq) return;
      box.className = "inspect bad";
      box.replaceChildren(el("p", e.message));
      const sw = formatSwitch(e.message);
      if (sw) box.append(sw);
      if (/no UTC offset/.test(e.message)) fieldError($("tz"), "Choose the timezone of the timestamps.");
    }
  }

  // ── simulate ──────────────────────────────────────────────────────────────
  function busy(on, what) {
    $("run").disabled = on;
    $("spinner").hidden = !on;
    $("results").setAttribute("aria-busy", on ? "true" : "false");
    clearInterval(state.timer);
    if (!on) return;
    const t0 = performance.now();
    const tick = () => {
      $("status").textContent = `Simulating ${what}… ${((performance.now() - t0) / 1000).toFixed(0)} s`;
    };
    tick();
    state.timer = setInterval(tick, 500);
  }

  function showError(message, focus) {
    const box = $("error");
    box.textContent = message;
    box.hidden = !message;
    if (message) {
      box.scrollIntoView({ behavior: "smooth", block: "nearest" });
      if (focus) focus.focus();
    }
  }

  // results stay on screen after an input changes or a run fails, but are marked
  // as no longer matching the form
  function changed() {
    if (!$("results").hidden) $("stale").hidden = false;
  }

  function gridSize(req) {
    const d = state.meta.defaults;
    const kmin = req.k_min ?? d.k_min, kmax = req.k_max ?? d.k_max, step = req.k_step ?? d.k_step;
    const n = Math.round((kmax - kmin) / step) + 1;
    return `${n} sizes × ${(req.n_paths ?? d.n_paths).toLocaleString()} paths`;
  }

  async function run(ev) {
    ev.preventDefault();
    showError("");
    if (!$("file").files[0]) { showError("Choose a trade log file first.", $("file")); return; }
    const bad = validate();
    if (bad) {
      const det = bad.closest("details");
      if (det) det.open = true;
      const label = (bad.closest(".field")?.querySelector(".label")?.textContent || bad.name).trim();
      const where = det ? ` (in “${det.querySelector("summary").textContent}”)` : "";
      showError(`${label}${where}: ${checkInput(bad) || crossChecks().find(([i]) => i === bad)?.[1] || "check this value."}`, bad);
      return;
    }
    let req;
    try { req = settings(); } catch (e) { showError(e.message, e.input); return; }
    remember();
    const fd = logForm();
    fd.append("request", JSON.stringify(req));
    busy(true, gridSize(req));
    const t0 = performance.now();
    try {
      const { text, body } = await call("/api/simulate", { method: "POST", body: fd });
      state.resultText = text;
      state.result = body;
      $("results").hidden = false;
      $("stale").hidden = true;
      renderVelox($("velox-root"), body);
      $("status").textContent =
        `Done in ${((performance.now() - t0) / 1000).toFixed(1)} s · ` +
        `${body.grid.length} sizes × ${body.config.n_paths.toLocaleString()} paths`;
      $("results").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (e) {
      $("status").textContent = "";
      changed();
      showError(e.message);
    } finally {
      busy(false);
    }
  }

  // ── downloads ─────────────────────────────────────────────────────────────
  function save(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = Object.assign(document.createElement("a"), { href: url, download: filename });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function downloadHtml() {
    if (!state.resultText) return;
    showError("");
    try {
      const res = await fetch("/api/report", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: state.resultText });
      if (!res.ok) throw new Error(errorText(await res.json().catch(() => null), res.status));
      const cd = res.headers.get("Content-Disposition") || "";
      const name = (cd.match(/filename="([^"]+)"/) || [])[1] || "velox-tearsheet.html";
      save(await res.blob(), name);
    } catch (e) {
      showError(e.message);
    }
  }

  function downloadJson() {
    if (!state.resultText) return;
    save(new Blob([state.resultText], { type: "application/json" }),
         `velox-${state.result.ruleset.id}-result.json`);
  }

  // ── wiring ────────────────────────────────────────────────────────────────
  form.addEventListener("submit", run);
  form.addEventListener("input", (e) => { changed(); if (e.target.type === "number") validate(e.target); });
  form.addEventListener("change", (e) => {
    changed();
    if (e.target.type === "number") validate(e.target);
    if (e.target.id === "tz") fieldError($("tz"), "");
    if (e.target.id === "file" && $("file").files[0]) showError("");
  });
  $("preset").addEventListener("change", () => { onPreset(); scheduleInspect(); });
  $("format").addEventListener("change", () => { onFormat(); scheduleInspect(); });
  for (const id of ["file", "tz", "commission", "balance", "preset-file", "intratrade"]) {
    $(id).addEventListener("change", scheduleInspect);
  }
  $("dl-html").addEventListener("click", downloadHtml);
  $("dl-json").addEventListener("click", downloadJson);

  call("/api/meta")
    .then(({ body }) => setupMeta(body))
    .catch((e) => showError(`Could not load the simulator settings: ${e.message}`));
})();
