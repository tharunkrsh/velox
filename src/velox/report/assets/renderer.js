/* VELOX tearsheet renderer.
 *
 * renderVelox(root, result) draws a SimulationResult (schema 1.0-1.4) into `root`.
 * Runs that start funded (result.funded set) get a funded-account outlook instead of
 * the evaluation pass/fail views.
 * Pure DOM + inline SVG, no dependencies and no network access. The HTML report embeds
 * this file next to the result JSON; the Phase 3 web UI reuses it unchanged.
 * All strings from the payload are inserted with textContent, never innerHTML.
 */
(function (global) {
  "use strict";
  const SVG = "http://www.w3.org/2000/svg";

  // ── formatting ──────────────────────────────────────────────────────────────
  const pct = (p, d = 1) => (p == null ? "–" : (p * 100).toFixed(d) + "%");
  const money = (v, signed = false) => {
    if (v == null || !isFinite(v)) return "–";
    const s = Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 0 });
    const sign = v < 0 ? "−" : signed && v > 0 ? "+" : "";
    return sign + "$" + s;
  };
  const compact = (v) => {
    const a = Math.abs(v);
    const sign = v < 0 ? "−" : "";
    if (a >= 1e6) return sign + "$" + (a / 1e6).toFixed(a % 1e6 ? 1 : 0) + "M";
    if (a >= 1e4) return sign + "$" + (a / 1e3).toFixed(0) + "K";
    return sign + "$" + a.toLocaleString("en-US", { maximumFractionDigits: 0 });
  };
  const kfmt = (k) => "×" + (+k).toFixed(2).replace(/\.?0+$/, "");

  // ── dom helpers ─────────────────────────────────────────────────────────────
  function el(tag, attrs = {}, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v;
      else if (k === "text") n.textContent = v;
      else n.setAttribute(k, v);
    }
    for (const c of kids) if (c != null) n.append(c);
    return n;
  }
  function s(tag, attrs = {}) {
    const n = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  }
  function niceTicks(lo, hi, count = 5) {
    if (lo === hi) { lo -= 1; hi += 1; }
    const span = hi - lo;
    const step0 = span / count;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => span / x <= count) || 10 * mag;
    const t = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) t.push(+v.toFixed(10));
    return t;
  }

  // ── chart frame with crosshair tooltip ──────────────────────────────────────
  const W = 640, H = 240, M = { l: 64, r: 92, t: 12, b: 34 };

  function frame({ xs, xDomain, yDomain, yFmt, xFmt, xTicks, yZero }) {
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img" });
    const [x0, x1] = xDomain, [y0, y1] = yDomain;
    const X = (v) => M.l + ((v - x0) / (x1 - x0 || 1)) * (W - M.l - M.r);
    const Y = (v) => H - M.b - ((v - y0) / (y1 - y0 || 1)) * (H - M.t - M.b);
    const g = s("g", { class: "axes" });
    for (const t of niceTicks(y0, y1)) {
      if (t < y0 - 1e-9 || t > y1 + 1e-9) continue;
      g.append(s("line", { x1: M.l, x2: W - M.r, y1: Y(t), y2: Y(t), class: "grid" }));
      const lab = s("text", { x: M.l - 8, y: Y(t) + 4, "text-anchor": "end", class: "tick" });
      lab.textContent = yFmt(t);
      g.append(lab);
    }
    if (yZero && y0 < 0 && y1 > 0)
      g.append(s("line", { x1: M.l, x2: W - M.r, y1: Y(0), y2: Y(0), class: "baseline" }));
    g.append(s("line", { x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b, class: "baseline" }));
    for (const t of xTicks) {
      const lab = s("text", { x: X(t), y: H - M.b + 18, "text-anchor": "middle", class: "tick" });
      lab.textContent = xFmt(t);
      g.append(lab);
    }
    svg.append(g);
    return { svg, X, Y };
  }

  function attachCrosshair(wrap, svg, X, xs, rowsAt) {
    const tip = el("div", { class: "tip", role: "status" });
    tip.hidden = true;
    const cross = s("line", { y1: M.t, y2: H - M.b, class: "cross" });
    cross.style.display = "none";
    svg.append(cross);
    const hit = s("rect", { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b,
                            fill: "transparent", tabindex: "0" });
    svg.append(hit);
    let idx = 0;
    function show(i) {
      idx = Math.max(0, Math.min(xs.length - 1, i));
      const x = X(xs[idx]);
      cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.style.display = "";
      tip.replaceChildren(...rowsAt(idx));
      tip.hidden = false;
      const box = svg.getBoundingClientRect(), scale = box.width / W;
      const left = x * scale;
      tip.style.left = Math.min(Math.max(left + 12, 0), box.width - 190) + "px";
      tip.style.top = "8px";
    }
    function nearest(evt) {
      const box = svg.getBoundingClientRect();
      const vx = ((evt.clientX - box.left) / box.width) * W;
      let best = 0, bd = Infinity;
      xs.forEach((v, i) => { const d = Math.abs(X(v) - vx); if (d < bd) { bd = d; best = i; } });
      return best;
    }
    hit.addEventListener("pointermove", (e) => show(nearest(e)));
    hit.addEventListener("pointerleave", () => { tip.hidden = true; cross.style.display = "none"; });
    hit.addEventListener("focus", () => show(idx));
    hit.addEventListener("blur", () => { tip.hidden = true; cross.style.display = "none"; });
    hit.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") { show(idx + 1); e.preventDefault(); }
      if (e.key === "ArrowLeft") { show(idx - 1); e.preventDefault(); }
    });
    wrap.append(tip);
  }

  function tipRow(value, label, cssVar) {
    const key = el("span", { class: "key" });
    if (cssVar) key.style.background = `var(${cssVar})`;
    return el("div", { class: "tip-row" }, key, el("strong", { text: value }), el("span", { text: label }));
  }

  function legend(items) {
    return el("div", { class: "legend" }, ...items.map(([name, cssVar, kind]) =>
      el("span", { class: "legend-item" },
         el("span", { class: kind === "band" ? "swatch band" : "swatch line" ,
                      style: `--c: var(${cssVar})` }),
         el("span", { text: name }))));
  }

  function card(title, subtitle, ...body) {
    return el("section", { class: "card" },
      el("h2", { text: title }), subtitle ? el("p", { class: "sub", text: subtitle }) : null, ...body);
  }

  // ── line chart over the multiplier grid, with CI bands and markers ─────────
  function kChart({ grid, series, yFmt, yZero, markers, xFmt = kfmt,
                    head = (g) => "Size " + kfmt(g.k) }) {
    const xs = grid.map((g) => g.k);
    const all = series.flatMap((sr) => grid.flatMap((g) => [sr.lo ? sr.lo(g) : sr.v(g), sr.hi ? sr.hi(g) : sr.v(g)]));
    let y0 = Math.min(...all), y1 = Math.max(...all);
    if (yZero) { y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
    const pad = (y1 - y0) * 0.06 || 1;
    const ticks = niceTicks(y0 - pad, y1 + pad);
    y0 = Math.min(ticks[0], y0); y1 = Math.max(ticks[ticks.length - 1], y1);
    const xTicks = niceTicks(xs[0], xs[xs.length - 1], 7).filter((t) => t >= xs[0] - 1e-9);
    const { svg, X, Y } = frame({ xs, xDomain: [xs[0], xs[xs.length - 1]], yDomain: [y0, y1],
                                  yFmt, xFmt, xTicks, yZero });
    const wrap = el("div", { class: "chart-wrap" });
    for (const sr of series) {
      if (sr.lo) {
        const up = grid.map((g) => `${X(g.k)},${Y(sr.hi(g))}`);
        const dn = grid.map((g) => `${X(g.k)},${Y(sr.lo(g))}`).reverse();
        svg.append(s("polygon", { points: up.concat(dn).join(" "), class: "ci-band",
                                  style: `fill: var(${sr.color})` }));
      }
      svg.append(s("polyline", { points: grid.map((g) => `${X(g.k)},${Y(sr.v(g))}`).join(" "),
                                 class: "line", style: `stroke: var(${sr.color})` }));
      const last = grid[grid.length - 1];
      if (sr.endLabel) {
        const t = s("text", { x: X(last.k) + 8, y: Y(sr.v(last)) + 4, class: "end-label" });
        t.textContent = sr.endLabel;
        svg.append(t);
      }
    }
    for (const m of markers || []) {
      const g = grid.find((x) => x.k === m.k);
      if (!g) continue;
      const sr = series[0];
      svg.append(s("circle", { cx: X(g.k), cy: Y(sr.v(g)), r: 5, class: "dot",
                               style: `fill: var(${sr.color})` }));
      const t = s("text", { x: X(g.k), y: Y(sr.v(g)) - 12, "text-anchor": "middle", class: "mark-label" });
      t.textContent = m.label;
      svg.append(t);
    }
    attachCrosshair(wrap, svg, X, xs, (i) => [
      el("div", { class: "tip-head", text: head(grid[i]) }),
      ...series.map((sr) => tipRow(sr.tip(grid[i]), sr.name, sr.color)),
    ]);
    wrap.prepend(svg);
    return wrap;
  }

  // ── fan chart: balance quantiles by simulated day ───────────────────────────
  function fanChart(fan, initial, target, yDomain) {
    const q = fan.quantiles, xs = fan.days;
    const xTicks = niceTicks(0, xs[xs.length - 1], 6);
    const { svg, X, Y } = frame({ xs, xDomain: [0, xs[xs.length - 1]], yDomain, yFmt: compact,
                                  xFmt: (d) => String(d), xTicks });
    const wrap = el("div", { class: "chart-wrap" });
    const band = (lo, hi, cls) => {
      const up = xs.map((d, i) => `${X(d)},${Y(hi[i])}`);
      const dn = xs.map((d, i) => `${X(d)},${Y(lo[i])}`).reverse();
      svg.append(s("polygon", { points: up.concat(dn).join(" "), class: cls }));
    };
    for (const p of fan.samples) {
      svg.append(s("polyline", { points: xs.map((d, i) => `${X(d)},${Y(p[i])}`).join(" "),
                                 class: "sample" }));
    }
    band(q.p5, q.p95, "fan-outer");
    band(q.p25, q.p75, "fan-inner");
    svg.append(s("polyline", { points: xs.map((d, i) => `${X(d)},${Y(q.p50[i])}`).join(" "),
                               class: "line", style: "stroke: var(--series-1)" }));
    const ref = (v, label) => {
      if (v == null || v < yDomain[0] || v > yDomain[1]) return;
      svg.append(s("line", { x1: M.l, x2: W - M.r, y1: Y(v), y2: Y(v), class: "ref" }));
      const t = s("text", { x: W - M.r + 6, y: Y(v) + 4, class: "end-label" });
      t.textContent = label;
      svg.append(t);
    };
    ref(initial, "start");
    ref(target, "target");
    attachCrosshair(wrap, svg, X, xs, (i) => [
      el("div", { class: "tip-head", text: "Day " + xs[i] }),
      tipRow(compact(q.p95[i]), "95th percentile", null),
      tipRow(compact(q.p75[i]), "75th percentile", null),
      tipRow(compact(q.p50[i]), "median", "--series-1"),
      tipRow(compact(q.p25[i]), "25th percentile", null),
      tipRow(compact(q.p5[i]), "5th percentile", null),
    ]);
    wrap.prepend(svg);
    return wrap;
  }

  // ── 100% segmented bars: how paths end ──────────────────────────────────────
  const OUTCOME_PARTS = [
    ["Passed", "--good", (g) => g.p_pass.p],
    ["Daily loss breach", "--bad", (g) => g.p_fail_daily_loss.p],
    ["Max loss breach", "--series-2", (g) => g.p_fail_max_loss.p],
    ["Still running at cap", "--open", (g) => g.p_timeout.p],
  ];
  function outcomeBars(rows) {
    const wrap = el("div", { class: "bars" });
    const tip = el("div", { class: "tip" }); tip.hidden = true;
    for (const [label, g] of rows) {
      const bar = el("div", { class: "seg-bar" });
      for (const [name, cssVar, f] of OUTCOME_PARTS) {
        const v = f(g);
        if (v <= 0) continue;
        const seg = el("div", { class: "seg", tabindex: "0", style: `flex-basis:${v * 100}%; background: var(${cssVar})` });
        const showTip = () => {
          tip.replaceChildren(el("div", { class: "tip-head", text: label }), tipRow(pct(v), name, cssVar));
          tip.hidden = false;
          const r = seg.getBoundingClientRect(), w = wrap.getBoundingClientRect();
          tip.style.left = Math.min(r.left - w.left, w.width - 190) + "px";
          tip.style.top = (r.bottom - w.top + 6) + "px";
        };
        seg.addEventListener("pointerenter", showTip);
        seg.addEventListener("focus", showTip);
        seg.addEventListener("pointerleave", () => (tip.hidden = true));
        seg.addEventListener("blur", () => (tip.hidden = true));
        if (v >= 0.12) seg.append(el("span", { class: "seg-label", text: pct(v, 0) }));
        bar.append(seg);
      }
      wrap.append(el("div", { class: "bar-row" }, el("div", { class: "bar-label", text: label }), bar));
    }
    wrap.append(tip);
    return wrap;
  }

  function table(head, rows, highlight) {
    const t = el("table");
    t.append(el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { text: h })))));
    const tb = el("tbody");
    rows.forEach((r, i) => tb.append(el("tr", highlight && highlight(i) ? { class: "hl" } : {},
      ...r.map((c) => el("td", { text: c })))));
    t.append(tb);
    return el("div", { class: "table-wrap" }, t);
  }

  // ── explanation helpers ─────────────────────────────────────────────────────
  const per100 = (p) => Math.round(p * 100);
  const horizon = (d) => d === 252 ? "year (252 trading days)"
    : d % 21 === 0 ? `${d / 21} months (${d} trading days)` : `${d} trading days`;
  const INTRATRADE = {
    mae: "dips during each trade count, using the trade's worst open loss (MAE)",
    realized: "only closed results count; dips while a trade is open are ignored",
    stop_bound: "dips during each trade count, capped at the trade's stop",
  };

  // split 100 squares between shares that sum to at most 1 (largest remainder)
  function allocate(shares) {
    const raw = shares.map((v) => Math.max(0, v) * 100);
    const base = raw.map(Math.floor);
    let left = Math.min(100, Math.round(raw.reduce((a, b) => a + b, 0))) - base.reduce((a, b) => a + b, 0);
    raw.map((v, i) => [v - base[i], i]).sort((a, b) => b[0] - a[0])
      .forEach(([, i]) => { if (left > 0) { base[i]++; left--; } });
    return base;
  }

  // the hero: one square per simulated future, coloured by how it ends
  function hero(title, intro, parts, verdict) {
    const counts = allocate(parts.map((p) => p[1]));
    const grid = el("div", { class: "futures", role: "img",
      "aria-label": parts.map((p, j) => `${counts[j]} of 100 ${p[0]}`).join("; ") });
    let i = 0;
    parts.forEach((p, j) => {
      for (let c = 0; c < counts[j]; c++) grid.append(el("span", { style: `--c: var(${p[2]}); --i: ${i++}` }));
    });
    return el("section", { class: "hero" }, grid,
      el("div", {}, el("h2", { text: title }), el("p", { class: "how", text: intro }),
        el("ul", { class: "counts" }, ...parts.map((p, j) => el("li", {},
          el("span", { class: "sw", style: `--c: var(${p[2]})` }),
          el("strong", { text: String(counts[j]) }), el("span", { text: p[0] })))),
        el("p", { class: "verdict", text: verdict })));
  }

  // a report section: the question, how to read the visual, the visual, what it says
  function explained(title, how, says, ...body) {
    return el("section", { class: "card" }, el("h2", { text: title }),
      how ? el("p", { class: "how", text: how }) : null, ...body,
      says ? el("p", { class: "says", text: says }) : null);
  }

  // the commonest way paths end badly, as a tile: [[name, share], ...]
  function mainCause(label, causes, none, explain) {
    const ranked = causes.filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
    if (!ranked.length) return tile(label, "none", none, explain);
    const [name, share] = ranked[0];
    const rest = ranked.slice(1).map(([n, v]) => `${n} ${pct(v)}`).join(", ");
    const t = tile(label, name, `${pct(share)} of all futures` + (rest ? `; then ${rest}` : ""), explain);
    t.querySelector(".tile-value").classList.add("tile-value-text");
    return t;
  }

  function tile(label, value, note, explain) {
    return el("div", { class: "tile" }, el("div", { class: "tile-label", text: label }),
      el("div", { class: "tile-value", text: value }), note ? el("div", { class: "tile-note", text: note }) : null,
      explain ? el("p", { class: "tile-explain", text: explain }) : null);
  }

  function glossary(funded, r) {
    const split = r.ruleset.profit_split ? pct(r.ruleset.profit_split, 0) : "your";
    const terms = [
      ["Size (×1, ×0.5, ×2)", "A multiplier on every trade in your log. ×1 is the trades exactly as you took them, " +
        "×0.5 is half the lots on every trade, ×2 is double. Profits and losses scale with it."],
      ["Simulated future", "One made-up run of trading days, built by drawing whole days from your history at " +
        "random, in short runs so that streaks stay together. Thousands of them show the range of what could happen."],
      ["Breach", "Hitting one of the firm's loss limits. The account is closed and the profit in it is lost."],
      ["Max loss / trailing drawdown", "The lowest the account may fall. A trailing limit follows the highest " +
        "balance up, so after a good run the floor is closer than it was at the start."],
      ["Daily loss limit", "The most the account may lose within one trading day."],
    ];
    if (funded) terms.push(
      ["Payout", `A withdrawal of profit from the funded account. You keep ${split} of it; the firm keeps the rest.`]);
    else terms.push(
      ["Pass", "Reaching every phase's profit target without breaking a rule. A pass leads to the funded account."],
      ["Still running", "An attempt that neither passed nor failed before the time limit."]);
    terms.push(
      ["Expected value (EV)", "The average money result over all simulated futures, the ones that pay nothing " +
        "included: payouts after the split, minus fees. Negative means the account costs more than it returns on average."],
      ["95% CI (interval)", "The range the true figure very likely sits in. It reflects only the limited number " +
        "of simulated futures, not whether your past trades represent the future."],
      ["Percentile", "The 5th percentile is the level only 5 in 100 futures end below; the median (50th) is the middle."],
      ["Edge haircut", "Cutting the average profit per trade by a share, to see what happens if the future is " +
        "less kind than the past."],
      ["Intraday dips", "How far a trade went against you before it closed. A trade that dips through a loss " +
        "limit breaches the account even if it would have recovered."]);
    return explained("Words used in this report", null, null,
      el("dl", { class: "glossary" }, ...terms.flatMap(([t, d]) => [el("dt", { text: t }), el("dd", { text: d })])));
  }

  // ── funded-account outlook (runs that start funded) ─────────────────────────
  const RULE_NAMES = {
    daily_loss_limit: "Daily loss limit",
    static_max_loss: "Max loss (static)",
    eod_trailing_max_loss: "Max loss (end-of-day trailing)",
    intraday_trailing_max_loss: "Max loss (trailing)",
  };
  const ci = (pr) => `${pct(pr.lo)}–${pct(pr.hi)}`;

  function fundedSections(root, r) {
    const o = r.funded, cfg = r.config, rec = r.recommendation, days = cfg.funded_days;
    const nxt = o.payouts_taken_before ? "next" : "first";
    const cur = r.grid.find((g) => g.k === rec.k_current);
    const top = r.grid[r.grid.length - 1];
    const risk = new Map(o.by_size.map((x) => [x.k, x]));
    const safe = (lvl) => o.safe_sizes.find((x) => Math.abs(x.max_breach_risk - lvl) < 1e-9);
    const safe5 = safe(0.05), safe10 = safe(0.1);
    const split = r.ruleset.profit_split ? pct(r.ruleset.profit_split, 0) : "your";
    const pay = o.p_next_payout.p, brk = o.p_breach_before_payout.p;
    const n = cfg.n_paths.toLocaleString();

    root.append(hero("100 possible futures at your current size",
      `Each square is one simulated ${horizon(days)} of trading, with every trade at the size you logged it ` +
      `(${kfmt(rec.k_current)}), coloured by how it ends.`,
      [[`reach your ${nxt} payout`, pay, "--good"],
       ["breach before any payout", brk, "--bad"],
       ["neither yet: no payout, account still open", Math.max(0, 1 - pay - brk), "--open"]],
      `${per100(pay)} in 100 get paid and ${per100(brk)} in 100 lose the account first. Averaged over all of ` +
      `them, the ones that pay nothing included, you would receive ${money(o.mean_trader_payouts)}` +
      (o.mean_monthly_fees ? ` and pay ${money(o.mean_monthly_fees)} in fees` : "") +
      `: ${cur.ev >= 0 ? "a gain" : "a loss"} of ${money(Math.abs(cur.ev))} over the period.`));

    root.append(el("div", { class: "tiles" },
      tile(`Reach your ${nxt} payout`, pct(pay),
           `95% CI ${ci(o.p_next_payout)}, within ${days} trading days at your size`,
           `Share of simulated futures that withdraw profit at least once. The 95% range shows how precisely ` +
           `${n} futures pin the number down.`),
      tile("Breach before that payout", pct(brk),
           `95% CI ${ci(o.p_breach_before_payout)}; any breach in the horizon ${pct(o.p_breach.p)}`,
           "Share that hit a loss limit, which closes the account, before any withdrawal."),
      tile(`Expected to you in ${days} trading days`, money(o.mean_trader_payouts),
           `${o.mean_payouts.toFixed(2)} payouts on average` +
           (o.mean_monthly_fees ? `; ${money(o.mean_monthly_fees)} in monthly fees` : ""),
           `Your ${split} share of payouts, averaged over every future. Fees are not taken off this figure.`),
      tile("Largest size at ≤10% breach risk",
           safe10 && safe10.k != null ? kfmt(safe10.k) : "none simulated",
           (safe10 && safe10.risk_per_trade != null
             ? `≈ ${money(safe10.risk_per_trade)} risk per trade`
             : "of your historical position size") +
           (safe10 && safe10.at_grid_edge ? "; top of the range simulated, larger may also qualify" : ""),
           "The biggest multiplier on your trades that keeps the chance of losing the account before a payout at " +
           "1 in 10 or less."),
      mainCause("Main breach cause at your size",
        Object.entries(o.breach_reasons).map(([k, v]) => [RULE_NAMES[k] || k, v]),
        "no simulated path breached", "Which loss limit ends most of the futures that breach.")));

    root.append(card("The simulator's summary", "The same findings as sentences, worked out from the numbers below.",
      el("ul", { class: "rationale" }, ...rec.rationale.map((t) => el("li", { text: t })))));

    const pTop = risk.get(top.k), pCur = risk.get(cur.k);
    root.append(explained(`Risk of breaching before your ${nxt} payout, by position size`,
      "Left to right is position size. The red line is the chance of losing the account before getting paid; " +
      "the green line is the chance of getting paid. Shaded bands are the 95% ranges, and “you” marks your " +
      "current size. Hover, or focus the chart and use the arrow keys, for exact values.",
      `Going from ${kfmt(cur.k)} to ${kfmt(top.k)} moves the chance of a payout from ${pct(cur.p_payout.p)} to ` +
      `${pct(top.p_payout.p)}, and the chance of breaching first from ${pct(pCur.p_breach_before_payout.p)} to ` +
      `${pct(pTop.p_breach_before_payout.p)}. ` +
      (safe5 && safe5.k != null ? `The largest size that keeps that risk under 5% is ${kfmt(safe5.k)}.`
                                : "No size simulated keeps that risk under 5%."),
      legend([["breach before payout", "--bad", "line"], ["reach payout", "--good", "line"]]),
      kChart({ grid: o.by_size, yFmt: (v) => pct(v, 0),
        series: [
          { name: "breach before payout", color: "--bad", v: (g) => g.p_breach_before_payout.p,
            lo: (g) => g.p_breach_before_payout.lo, hi: (g) => g.p_breach_before_payout.hi,
            tip: (g) => `${pct(g.p_breach_before_payout.p)} (${ci(g.p_breach_before_payout)})` },
          { name: "reach payout", color: "--good", v: (g) => g.p_payout.p,
            lo: (g) => g.p_payout.lo, hi: (g) => g.p_payout.hi,
            tip: (g) => `${pct(g.p_payout.p)} (${ci(g.p_payout)})` }],
        markers: [{ k: rec.k_current, label: "you" }] }),
      table(["Breach-before-payout risk at most", "Largest size", "Risk per trade"],
        o.safe_sizes.map((x) => [pct(x.max_breach_risk, 0),
          x.k == null ? "none simulated" : kfmt(x.k) + (x.at_grid_edge ? " (largest simulated)" : ""),
          x.risk_per_trade != null ? money(x.risk_per_trade) : "–"])),
      el("p", { class: "note", text: "Read a row as: to keep the chance of breaching before your payout at or " +
        "below this level, trade no larger than this size. A size counts only when the top of its 95% range is " +
        "within the level, so the table leans towards smaller sizes. It comes from your past trades and is not a " +
        "guarantee." })));

    if (o.p_paid_by_day.length) {
      const d = o.days_to_next_payout;
      const months = d ? Math.max(1, Math.round(d.p50 / 21)) : 0;
      root.append(explained(`When your ${nxt} payout arrives`,
        "Left to right is trading days from the start. The line is the share of all futures that have been paid " +
        "by that day, at your size. Its height at the right edge is the share paid at all within the horizon.",
        d ? `Of the futures that do get paid, half are paid within ${Math.round(d.p50)} trading days (about ${months} ` +
            `month${months > 1 ? "s" : ""}), and 8 in 10 between day ${Math.round(d.p10)} and day ${Math.round(d.p90)}. The typical ` +
            `payout is ${money(o.next_payout_gross_p50)} before the ${split} split.`
          : "No simulated future reached a payout at your size.",
        kChart({ grid: o.p_paid_by_day.map((v, i) => ({ k: i + 1, v })), yFmt: (v) => pct(v, 0),
          xFmt: (x) => String(x), head: (g) => "Trading day " + g.k,
          series: [{ name: "paid by this day", color: "--good", v: (g) => g.v,
                     tip: (g) => pct(g.v) }] })));
    }

    const outcomes = [["Still open and intact", o.p_survive], ["Breached", o.p_breach]];
    if (o.p_retired.p > 0) outcomes.push(["Retired (last allowed payout taken)", o.p_retired]);
    const reasons = Object.entries(o.breach_reasons);
    root.append(explained("How the horizon ends",
      `Where each future stands after ${days} trading days at your size. Futures still open may also have ` +
      "taken payouts along the way; breaches here include those that happen after a payout.",
      `${per100(o.p_survive.p)} in 100 futures still have a live account at the end; ` +
      `${per100(o.p_breach.p)} in 100 have breached at some point.`,
      table(["Outcome", "Share", "95% CI"], outcomes.map(([nm, pr]) => [nm, pct(pr.p), ci(pr)])),
      reasons.length ? el("h3", { text: "Breaches by rule" }) : null,
      reasons.length ? table(["Rule", "Share of all futures"],
        reasons.map(([k, v]) => [RULE_NAMES[k] || k, pct(v)])) : null));
  }

  // ── page ────────────────────────────────────────────────────────────────────
  function renderVelox(root, r) {
    root.replaceChildren();
    const rec = r.recommendation, cfg = r.config, rs = r.ruleset;
    const byK = new Map(r.grid.map((g) => [g.k, g]));
    const cur = byK.get(rec.k_current), best = byK.get(rec.k);
    const kTop = r.grid[r.grid.length - 1].k;
    const q = r.inputs.quality, t = r.inputs.trades;
    const funded = r.funded != null;
    const startBal = cfg.start ? cfg.start.balance : null;
    const split = rs.profit_split ? pct(rs.profit_split, 0) : "your";
    const n = cfg.n_paths.toLocaleString();

    const fees = [cfg.challenge_fee ? `${money(cfg.challenge_fee)} once` : null,
                  cfg.monthly_fee ? `${money(cfg.monthly_fee)} a month` : null,
                  cfg.activation_fee ? `${money(cfg.activation_fee)} activation` : null].filter(Boolean);
    const setup = funded
      ? [["Account size", money(rs.initial_balance)],
         ["Starting balance", money(startBal != null ? startBal : (rs.funded_start_balance ?? rs.initial_balance))],
         ["Fees", fees.length ? fees.join(", ") : "none"],
         ["Looking ahead", `${cfg.funded_days} trading days`],
         ["Futures per size", n],
         ["Rules checked on", rs.verified_at]]
      : [["Account size", money(rs.initial_balance)],
         ["Fees", fees.length ? fees.join(", ") : "none"],
         ["Time limit", `${cfg.max_eval_days} trading days`],
         ["Attempts per size", n],
         ["Rules checked on", rs.verified_at]];
    const lede = `VELOX took your ${q.n_trades.toLocaleString()} past trades from ${q.n_trading_days.toLocaleString()} ` +
      `trading days and replayed them in ${n} random orders, keeping whole days and short runs of days together ` +
      "so winning and losing streaks survive. " +
      (funded
        ? `Each replay runs a ${horizon(cfg.funded_days)} forward from your current balance under ${rs.name}'s ` +
          "rules, checked day by day. "
        : `Each replay is an attempt at the ${rs.name} challenge under its rules, checked day by day until it ` +
          `passes, fails or reaches ${cfg.max_eval_days} trading days. `) +
      "Then it repeats everything with every trade scaled smaller and larger, to find a size that balances " +
      (funded ? "getting paid against losing the account." : "passing against the cost of failing.");
    root.append(el("header", { class: "head" },
      el("div", { class: "eyebrow", text: funded ? "VELOX funded-account simulation"
                                                 : "VELOX challenge simulation" }),
      el("h1", { text: rs.name }),
      el("p", { class: "lede", text: lede }),
      el("dl", { class: "setup" }, ...setup.map(([k, v]) => el("div", {}, el("dt", { text: k }), el("dd", { text: v }))))));

    if (funded) fundedSections(root, r);
    if (!funded) {
      root.append(hero("100 possible attempts at your current size",
        `Each square is one simulated attempt at the challenge with every trade at the size you logged it ` +
        `(${kfmt(rec.k_current)}), coloured by how it ends.`,
        [["pass", cur.p_pass.p, "--good"], ["break the daily loss limit", cur.p_fail_daily_loss.p, "--bad"],
         ["break the max loss limit", cur.p_fail_max_loss.p, "--series-2"],
         ["run out of time", cur.p_timeout.p, "--open"]],
        `${per100(cur.p_pass.p)} in 100 attempts pass. On average one attempt is worth ${money(cur.ev, true)} ` +
        `after fees at this size` + (rec.k !== rec.k_current ? `, against ${money(best.ev, true)} at ${kfmt(rec.k)}.` : ".")));
      root.append(el("div", { class: "tiles" },
        tile("Pass probability at your size", pct(cur.p_pass.p),
             `95% CI ${pct(cur.p_pass.lo)}–${pct(cur.p_pass.hi)}`,
             "Share of simulated attempts that pass every phase of the challenge."),
        tile("Recommended size", kfmt(rec.k),
             (rec.risk_per_trade_recommended != null
               ? `≈ ${money(rec.risk_per_trade_recommended)} risk per trade (now ${money(rec.risk_per_trade_current)})`
               : `of your historical position size`) +
             (rec.k >= kTop ? "; top of the range simulated, larger may be better" : ""),
             "The size with the best average result per attempt. ×1 is your trades as logged, ×0.5 half the lots."),
        tile("Expected value per attempt", money(best.ev, true),
             `at ${kfmt(rec.k)}; ${money(cur.ev, true)} at your size`,
             `Average money result of one attempt: your ${split} of payouts minus fees.`),
        tile("Break-even funded payout", money(cur.breakeven_funded_payout),
             "needed on average to recoup fees at your size",
             "What the funded account must pay you on average just to cover the cost of attempts."),
        mainCause("Main way attempts fail at your size",
          [["Max loss", cur.p_fail_max_loss.p], ["Daily loss", cur.p_fail_daily_loss.p],
           [`Out of time (${cfg.max_eval_days} days)`, cur.p_timeout.p]],
          "no simulated attempt failed", "The most common way an attempt ends without a pass.")));

      root.append(card("Why this size", "The simulator's findings as sentences, worked out from the numbers below.",
        el("ul", { class: "rationale" }, ...rec.rationale.map((x) => el("li", { text: x })))));

      const peak = r.grid.reduce((a, g) => (g.p_pass.p > a.p_pass.p ? g : a), r.grid[0]);
      root.append(explained("Pass probability by position size",
        "Left to right is position size; the line is the share of attempts that pass, with its 95% range " +
        "shaded. Too small and attempts run out of time; too large and they hit a loss limit.",
        `The pass rate peaks at ${pct(peak.p_pass.p)} at ${kfmt(peak.k)}; at your size it is ${pct(cur.p_pass.p)}.`,
        kChart({ grid: r.grid, yFmt: (v) => pct(v, 0),
          series: [{ name: "pass probability", color: "--good", v: (g) => g.p_pass.p,
                     lo: (g) => g.p_pass.lo, hi: (g) => g.p_pass.hi,
                     tip: (g) => `${pct(g.p_pass.p)} (${pct(g.p_pass.lo)}–${pct(g.p_pass.hi)})` }],
          markers: [{ k: rec.k_current, label: "you" }, ...(rec.k !== rec.k_current ? [{ k: rec.k, label: "best EV" }] : [])] })));
    }

    const evBest = r.grid.reduce((a, g) => (g.ev > a.ev ? g : a), r.grid[0]);
    const edge = evBest.k === kTop ? ", the largest size tested" : "";
    root.append(explained(funded ? "Expected value by position size" : "Expected value per attempt by position size",
      `Expected value is the average money result across all futures: your ${split} of payouts minus ` +
      (funded ? "fees" : "challenge, activation and monthly fees") + ". Above the zero line, the account returns " +
      "more than it costs on average. Profit still in the account at the end is not counted, because it has not " +
      "been withdrawn. Shading is the 95% range.",
      evBest.ev < 0
        ? `Every size simulated loses money on average after fees. The least bad is ${kfmt(evBest.k)} ` +
          `(${money(evBest.ev, true)})${edge}. A better average at a bigger size comes with a higher chance of ` +
          "losing the account, so read it together with the breach risk before acting on it."
        : `The best average result is ${money(evBest.ev, true)} at ${kfmt(evBest.k)}${edge}; at your size it is ` +
          `${money(cur.ev, true)}.`,
      kChart({ grid: r.grid, yFmt: compact, yZero: true,
        series: [{ name: "expected value", color: "--series-1", v: (g) => g.ev,
                   lo: (g) => g.ev_lo, hi: (g) => g.ev_hi,
                   tip: (g) => `${money(g.ev, true)} · break-even payout ${money(g.breakeven_funded_payout)}` }],
        markers: [{ k: rec.k, label: funded ? "best average" : "best" }] })));

    // fans share one y-domain so current vs recommended compare honestly
    const allQ = r.fans.flatMap((f) => [...f.quantiles.p5, ...f.quantiles.p95, ...f.samples.flat()]);
    const target = !funded && rs.phase_targets.length ? rs.initial_balance + rs.phase_targets[0] : null;
    const fanStart = startBal != null ? startBal
      : (funded && rs.funded_start_balance != null ? rs.funded_start_balance : rs.initial_balance);
    const yd = [Math.min(...allQ), Math.max(...allQ)];
    const fanName = (f) => funded && f.label === "recommended size" ? "best-average size" : f.label;
    const fanGrid = el("div", { class: "fans" }, ...r.fans.map((f) =>
      el("div", {}, el("h3", { text: `${fanName(f)} (${kfmt(f.k)})` }),
        fanChart(f, fanStart, target, yd))));
    const f0 = r.fans[0].quantiles, last = f0.p50.length - 1;
    root.append(explained(funded ? "Funded account balance" : "Evaluation account balance",
      "Each chart follows the account balance day by day across all futures. The dark line is the middle " +
      "outcome: half the futures are above it. The darker band holds the middle half of futures, the lighter " +
      "band 9 in 10, and the thin grey lines are a few single futures. " +
      (funded ? "Withdrawals lower the balance, so a drop can be a payout rather than a loss; breached futures " +
                "stay at their final balance."
              : "The balance resets when a phase is passed; attempts that end stay at their final balance."),
      `At ${fanName(r.fans[0])} the middle future ends near ${compact(f0.p50[last])}; 1 in 20 ends below ` +
      `${compact(f0.p5[last])} and 1 in 20 above ${compact(f0.p95[last])}.`,
      legend([["median", "--series-1", "line"], ["middle half", "--fan-inner", "band"], ["9 in 10", "--fan-outer", "band"]]),
      fanGrid));

    const rows = [["your size " + kfmt(cur.k), cur]];
    if (best.k !== cur.k) rows.push(["recommended " + kfmt(best.k), best]);
    if (!funded) root.append(explained("How attempts end",
      `Each bar splits all attempts at one size by outcome. "Still running" means neither passed nor failed ` +
      `within ${cfg.max_eval_days} trading days.`,
      `Consistency or minimum-days rules delayed ${pct(cur.p_consistency_delay.p)} of attempts at your size` +
        (cur.mean_delay_days != null ? `, by ${cur.mean_delay_days.toFixed(1)} trading days on average.` : "."),
      legend(OUTCOME_PARTS.map(([nm, c]) => [nm, c, "band"])), outcomeBars(rows)));

    const stressSeries = [
      { name: "no haircut", color: "--series-1", data: r.grid.map((g) => ({ k: g.k, ev: g.ev })) },
      ...r.stress.map((sc, i) => ({ name: `${pct(sc.haircut, 0)} edge haircut`, color: `--series-${i + 2}`,
                                    data: sc.grid.map((p) => ({ k: p.k, ev: p.ev })) })),
    ];
    const ks = r.stress.length ? r.stress[0].grid.map((p) => p.k) : r.grid.map((g) => g.k);
    const stressGrid = ks.map((k) => {
      const o = { k };
      stressSeries.forEach((sr, i) => { const p = sr.data.find((d) => d.k === k); o["s" + i] = p ? p.ev : null; });
      return o;
    }).filter((o) => stressSeries.every((_, i) => o["s" + i] != null));
    const worst = r.stress[r.stress.length - 1];
    root.append(explained("Edge-haircut stress test",
      "Past results usually flatter the future: costs rise, markets change, and some of the past edge was luck. " +
      "These lines redo expected value after cutting the average profit per trade by the share shown. The " +
      "futures and rules stay the same.",
      worst ? `At your size, expected value moves from ${money(cur.ev, true)} to ${money(worst.at_current.ev, true)} ` +
              `if ${pct(worst.haircut, 0)} of the edge disappears.` : null,
      legend(stressSeries.map((sr) => [sr.name, sr.color, "line"])),
      kChart({ grid: stressGrid, yFmt: compact, yZero: true,
        series: stressSeries.map((sr, i) => ({ name: sr.name, color: sr.color, v: (o) => o["s" + i],
          tip: (o) => money(o["s" + i], true), endLabel: i === 0 ? null : pct(r.stress[i - 1].haircut, 0) })) }),
      funded
        ? table(["Edge haircut", "Best size", `EV at ${kfmt(rec.k)}`, `EV at ${kfmt(rec.k_current)}`],
            r.stress.map((sc) => [pct(sc.haircut, 0), kfmt(sc.recommended_k),
              money(sc.at_base_recommendation.ev, true), money(sc.at_current.ev, true)]))
        : table(["Edge haircut", "Best size", `Pass at ${kfmt(rec.k)}`, `EV at ${kfmt(rec.k)}`,
             `Pass at ${kfmt(rec.k_current)}`, `EV at ${kfmt(rec.k_current)}`],
        r.stress.map((sc) => [pct(sc.haircut, 0), kfmt(sc.recommended_k),
          pct(sc.at_base_recommendation.p_pass.p), money(sc.at_base_recommendation.ev, true),
          pct(sc.at_current.p_pass.p), money(sc.at_current.ev, true)]))));

    if (funded) {
      const risk = new Map(r.funded.by_size.map((x) => [x.k, x]));
      root.append(explained("Every size, in full",
        `One row per size, over ${cfg.funded_days} funded trading days; bold rows are your size and the ` +
        "best-average size. Payouts is the average number of withdrawals, Net payouts your share after the " +
        "split, and EV net payouts minus fees. Brackets hold 95% ranges.", null,
        table(["Size", "Reach payout", "Breach before payout", "Any breach", "Payouts", "Net payouts", "EV"],
          r.grid.map((g) => [kfmt(g.k), `${pct(g.p_payout.p)} (${ci(g.p_payout)})`,
            `${pct(risk.get(g.k).p_breach_before_payout.p)} (${ci(risk.get(g.k).p_breach_before_payout)})`,
            pct(g.p_funded_breach.p), g.mean_payouts.toFixed(2), money(g.mean_net_payout),
            money(g.ev, true)]),
          (i) => r.grid[i].k === rec.k || r.grid[i].k === rec.k_current)));
    } else root.append(explained("Every size, in full",
      "One row per size; bold rows are your size and the recommended size. Probabilities are over all " +
      "simulated attempts. Break-even payout = fee ÷ pass probability + activation fee.", null,
      table(["Size", "Pass", "Pass 95% CI", "Daily loss", "Max loss", "Still running", "Delayed",
             "Median days", "Any payout", "Funded breach", "Net payouts", "EV", "Break-even payout"],
        r.grid.map((g) => [kfmt(g.k), pct(g.p_pass.p), `${pct(g.p_pass.lo)}–${pct(g.p_pass.hi)}`,
          pct(g.p_fail_daily_loss.p), pct(g.p_fail_max_loss.p), pct(g.p_timeout.p),
          pct(g.p_consistency_delay.p), g.days_to_pass_p50 ?? "–",
          `${pct(g.p_payout.p)} (${pct(g.p_payout.lo)}–${pct(g.p_payout.hi)})`,
          pct(g.p_funded_breach.p), money(g.mean_net_payout), money(g.ev, true),
          money(g.breakeven_funded_payout)]),
        (i) => r.grid[i].k === rec.k || r.grid[i].k === rec.k_current)));

    root.append(explained("Inputs and assumptions",
      "What went into the simulation, and the parts of the firm's rules it could not model or had to interpret.",
      null,
      el("p", { text: `${q.n_trades.toLocaleString()} trades over ${q.n_trading_days.toLocaleString()} trading days; ` +
        `win rate ${pct(t.win_rate)}, average trade ${money(t.mean)}, worst losing streak ` +
        `${t.longest_losing_streak} trades. Intraday dips: ${INTRATRADE[cfg.intratrade] || cfg.intratrade}. ` +
        (funded ? "" : `Evaluation time limit ${cfg.max_eval_days} trading days; `) +
        `${funded ? "H" : "funded h"}orizon ${cfg.funded_days} trading days` +
        `${cfg.payout_cap ? `, payout cap ${money(cfg.payout_cap)}` : ""}` +
        `${rs.profit_split ? `, ${pct(rs.profit_split, 0)} profit split` : ""}` +
        `${cfg.fee_refund_on_first_payout ? ", fee refunded with first payout" : ""}. ` +
        `Resampling: ${cfg.resampler} bootstrap, seed ${cfg.seed}; the same seed reproduces these numbers.` }),
      r.warnings.length ? el("ul", { class: "warn" }, ...r.warnings.map((w) => el("li", { text: w }))) : null,
      rs.needs_verification.length ? el("h3", { text: "Rule questions still open" }) : null,
      rs.needs_verification.length ? el("ul", {}, ...rs.needs_verification.map((w) => el("li", { text: w }))) : null,
      el("h3", { text: "Rule notes" }), el("ul", {}, ...rs.notes.map((w) => el("li", { text: w }))),
      el("h3", { text: "Sources" }), el("ul", {}, ...rs.source_urls.map((u) => el("li", { text: u })))));

    root.append(glossary(funded, r));

    root.append(el("footer", {}, ...r.disclaimers.map((d) => el("p", { text: d })),
      el("p", { text: `VELOX ${r.velox_version}, result schema ${r.schema_version}` })));
  }

  global.renderVelox = renderVelox;
})(typeof window !== "undefined" ? window : globalThis);
