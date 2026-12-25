(function () {
  const DATA = window.WE_DATA;
  const SIM = window.WESim;

  // ---------- Helpers ----------
  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Two decimals, rounding half away from zero. toFixed alone turns 0.0949999999999997 into 0.09.
  function cents(v) {
    return (Math.floor(Math.abs(v) * 100 + 0.5 + 1e-6) / 100).toFixed(2);
  }

  function fmtSigned(v, unit = "") {
    return `${v < -1e-9 ? "−" : "+"}${unit}${cents(v)}`;
  }

  function fmtSignedUsd(v) {
    return fmtSigned(v, "$");
  }

  function fmtInterval(d) {
    return `[${fmtSigned(d.lo)}, ${fmtSigned(d.hi)}]`;
  }

  // Game labels in the replay packs carry the taste weight as "(α=0.25)".
  function plainLabel(text) {
    return String(text ?? "").replace("(α=0.25)", "(tastes differ)").replace("(α=0.75)", "(tastes agree)");
  }

  // A section the page leaves out gets a detached element, so its render call does nothing.
  function byId(id) {
    return document.getElementById(id) || document.createElement("div");
  }

  function hasAll(ids) {
    return ids.every((id) => document.getElementById(id));
  }

  // Draw a chart at its container's real pixel width, and again when that width changes
  // (a tab opening, a phone rotating), so text keeps its size on small screens.
  // Calling it again for the same box replaces the drawing.
  const drawn = new Map();
  function drawAtWidth(id, draw) {
    const box = byId(id);
    const paint = (force) => {
      const w = box.clientWidth || 540;
      const state = drawn.get(id);
      if (!force && w === state.width) return;
      state.width = w;
      box.innerHTML = state.draw(w);
    };
    const first = !drawn.has(id);
    drawn.set(id, { draw, width: 0 });
    paint(true);
    if (first && window.ResizeObserver) new ResizeObserver(() => paint(false)).observe(box);
  }

  // A chart key above the plot. It wraps on phones, so it never sits on bars or labels.
  function legendHtml(items) {
    const key = (it) =>
      it.dash
        ? `<svg width="20" height="10" aria-hidden="true"><line x1="0" y1="5" x2="20" y2="5" stroke="${it.color}" stroke-width="2" stroke-dasharray="${it.dash}"/></svg>`
        : `<svg width="10" height="10" aria-hidden="true"><rect width="10" height="10" rx="2" fill="${it.color}"/></svg>`;
    return `<div class="chart-legend">${items.map((it) => `<span>${key(it)}${esc(it.label)}</span>`).join("")}</div>`;
  }

  // Baseline for a value label above a bar, moved up past any reference line that would cross it.
  function labelAbove(barTop, lineYs) {
    let y = barTop - 5;
    [...lineYs].sort((a, b) => b - a).forEach((line) => {
      if (line > y - 12 && line < y + 5) y = line - 5;
    });
    return y;
  }

  // On-chart value label: a white edge keeps gridlines from running through it.
  function valueLabel(x, y, text) {
    return `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" text-anchor="middle" font-size="11" font-weight="600" fill="#18181b" stroke="#ffffff" stroke-width="3" stroke-linejoin="round" paint-order="stroke">${text}</text>`;
  }

  // Put each table in its own scroller, so notes around it stay put. Show a cue above the table,
  // and fade its cut-off edge, only while it scrolls sideways.
  function cueSidewaysScroll(wrap) {
    let sizes = null;
    let left = 0; // kept across redraws, so stepping through a game doesn't reset the view
    const setUp = () => {
      const table = [...wrap.children].find((el) => el.tagName === "TABLE");
      if (!table) return;
      const cue = document.createElement("div");
      cue.className = "scroll-cue";
      cue.textContent = "Scroll sideways for more columns →";
      const scroller = document.createElement("div");
      scroller.className = "table-scroll";
      table.replaceWith(cue, scroller);
      scroller.append(table);
      const update = () => {
        const hidden = scroller.scrollWidth - scroller.clientWidth;
        cue.hidden = hidden <= 1;
        scroller.classList.toggle("fade-edge", hidden > 1 && scroller.scrollLeft < hidden - 2);
      };
      scroller.addEventListener("scroll", () => { left = scroller.scrollLeft; update(); }, { passive: true });
      sizes?.disconnect();
      if (window.ResizeObserver) {
        sizes = new ResizeObserver(update);
        sizes.observe(scroller);
      }
      scroller.scrollLeft = left;
      update();
    };
    new MutationObserver(setUp).observe(wrap, { childList: true });
    setUp();
  }

  // ---------- Tabs (with URL hash support) ----------
  function activateTab(tabId, updateHash = true) {
    const btn = document.querySelector(`.tab-btn[data-tab="${tabId}"]`);
    const panel = byId(`tab-${tabId}`);
    if (!btn || !panel) return;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    panel.classList.add("active");
    if (updateHash && window.location.hash !== `#${tabId}`) {
      history.replaceState(null, "", `#${tabId}`);
    }
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab, true));
  });
  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace(/^#/, "");
    if (h) activateTab(h, false);
  });
  if (window.location.hash) {
    activateTab(window.location.hash.replace(/^#/, ""), false);
  }

  // ==========================================================
  // TAB 1: 2013 BUG AUDIT
  // ==========================================================
  let auditScenario = "fixed_2013";
  let auditMetric = "pct_fav";

  function initAudit() {
    const scenarios = DATA.audit_2013.scenarios;
    const seg = byId("audit-scenario-seg");
    seg.innerHTML = Object.entries(scenarios)
      .map(
        ([k, s]) =>
          `<button class="seg-btn ${k === auditScenario ? "active" : ""}" data-scen="${k}">${esc(s.label)}</button>`
      )
      .join("");

    seg.querySelectorAll(".seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        auditScenario = b.dataset.scen;
        seg.querySelectorAll(".seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        renderAudit();
      });
    });

    document.querySelectorAll("#audit-metric-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        auditMetric = b.dataset.metric;
        document.querySelectorAll("#audit-metric-seg .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        renderAudit();
      });
    });

    renderAudit();
  }

  function renderAudit() {
    const scen = DATA.audit_2013.scenarios[auditScenario];
    const buggy = DATA.audit_2013.scenarios.buggy_2013;
    const seats = scen.seats;

    const yMax = auditMetric === "mean_u" ? 0.8 : auditMetric === "pct_fav" ? 80 : 24;
    const fmt = (v) => (auditMetric === "mean_u" ? v.toFixed(2) : `${v.toFixed(0)}%`);
    const fmtBar = (v) => (auditMetric === "mean_u" ? v.toFixed(3) : `${v.toFixed(1)}%`);
    const refVal = auditMetric === "mean_u" ? 0.5 : 100 / 6;
    const showBuggy = auditScenario !== "buggy_2013";

    drawAtWidth("audit-chart", (W) => {
      const H = 270;
      const pad = { l: 38, r: 4, t: 18, b: 40 };
      const cw = W - pad.l - pad.r;
      const ch = H - pad.t - pad.b;
      const sy = (v) => pad.t + ch * (1 - v / yMax);
      const gap = cw / seats.length;
      const bw = gap * 0.64;

      let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}">`;
      for (let i = 0; i <= 4; i++) {
        const v = (yMax * i) / 4;
        svg += `<line x1="${pad.l}" y1="${sy(v)}" x2="${W - pad.r}" y2="${sy(v)}" stroke="#e4e1d8"/>`;
        svg += `<text x="${pad.l - 6}" y="${sy(v) + 4}" text-anchor="end" font-size="11" fill="#78716c">${fmt(v)}</text>`;
      }
      const refY = sy(refVal);
      svg += `<line x1="${pad.l}" y1="${refY}" x2="${W - pad.r}" y2="${refY}" stroke="#78716c" stroke-width="1.2" stroke-dasharray="5 4"/>`;

      let marks = "", labels = "";
      seats.forEach((s, idx) => {
        const val = s[auditMetric];
        const cx = pad.l + gap * idx + gap / 2;
        const y = Math.min(sy(val), pad.t + ch - 2);
        const fill =
          auditScenario === "casselman_p1"
            ? ["#0f766e", "#c2410c"][idx] || "#1e3a5f"
            : idx === 5
            ? "#0f766e"
            : "#1e3a5f";
        const lines = [refY];
        let tip = `Player ${s.seat}: ${fmtBar(val)}`;
        if (showBuggy) {
          const bVal = buggy.seats[idx][auditMetric];
          const by = sy(bVal);
          lines.push(by);
          tip += `. 2013 code: ${fmtBar(bVal)}`;
          const at = `x1="${cx - bw / 2 - 3}" y1="${by}" x2="${cx + bw / 2 + 3}" y2="${by}"`;
          marks += `<line ${at} stroke="#ffffff" stroke-width="4"/><line ${at} stroke="#c2410c" stroke-width="2" stroke-dasharray="4 2"/>`;
        }
        svg += `<rect x="${cx - bw / 2}" y="${y}" width="${bw}" height="${pad.t + ch - y}" rx="4" fill="${fill}"><title>${esc(tip)}</title></rect>`;
        labels += valueLabel(cx, labelAbove(y, lines), fmtBar(val));
        labels += `<text x="${cx}" y="${H - 23}" text-anchor="middle" font-size="12" fill="#52525b">${s.seat}</text>`;
      });
      svg += marks + labels;
      svg += `<text x="${pad.l + cw / 2}" y="${H - 5}" text-anchor="middle" font-size="11.5" fill="#78716c">Player</text></svg>`;

      const key = [{ label: `Random gifts (${fmt(refVal)})`, color: "#78716c", dash: "5 4" }];
      if (showBuggy) key.push({ label: "2013 code", color: "#c2410c", dash: "4 2" });
      return legendHtml(key) + svg;
    });

    byId("audit-summary-kpis").innerHTML = `
      <div class="kpi"><div class="kpi-label">Average gift value</div><div class="kpi-value">${scen.mean_u.toFixed(4)}</div><div class="kpi-sub">${scen.surplus_pct}% of the possible gain over chance</div></div>
      <div class="kpi teal"><div class="kpi-label">Last player's favorite-gift edge</div><div class="kpi-value">${scen.p6_fav_pp >= 0 ? "+" : ""}${scen.p6_fav_pp.toFixed(1)}</div><div class="kpi-sub">percentage points (least favorite: ${scen.p6_worst_pp >= 0 ? "+" : ""}${scen.p6_worst_pp.toFixed(1)})</div></div>
      <div class="kpi navy"><div class="kpi-label">Player 1 average</div><div class="kpi-value">${seats[0].mean_u.toFixed(4)}</div><div class="kpi-sub">Favorite: ${seats[0].pct_fav.toFixed(1)}% · least favorite: ${seats[0].pct_worst.toFixed(1)}%</div></div>
      <div class="kpi coral"><div class="kpi-label">Player 2 average</div><div class="kpi-value">${seats[1].mean_u.toFixed(4)}</div><div class="kpi-sub">Favorite: ${seats[1].pct_fav.toFixed(1)}% · least favorite: ${seats[1].pct_worst.toFixed(1)}%</div></div>
    `;

    const insights = {
      buggy_2013: "The last player looks only 2.1 percentage points more likely than the others to get their favorite gift. (My 2013 post reported 3.2%, from a different random draw.)",
      rank_fixed_2013: "Matching each rank to the right gift lifts the last player's edge from 2.1 to 26.4 percentage points. The second bug still blocks some of their steals.",
      fixed_2013: "The last player gets their favorite gift 70.0% of the time, 50.1 percentage points more than the others, and their least favorite only 2.9% of the time.",
      casselman_std: "Stealing whenever the best open gift beats the average open gift raises everyone's average value. The last player gets their favorite 59.3% of the time.",
      casselman_p1: "One last swap lifts player 1 from near the bottom to the top. Player 2 finishes lowest.",
    };
    byId("audit-insight").innerHTML = `<strong>${esc(scen.label)}:</strong> ${insights[auditScenario]}`;
  }

  // ==========================================================
  // TAB 2: LIVE MONTE CARLO LAB
  // ==========================================================
  let labSeed = 2026;

  function runLab() {
    const nPlayers = parseInt(byId("lab-n").value, 10);
    const alpha = parseFloat(byId("lab-alpha").value);
    const strategy = byId("lab-strategy").value;
    const socialCost = parseFloat(byId("lab-tau").value);
    const maxSteals = parseInt(byId("lab-maxs").value, 10);
    const stealRestriction = byId("lab-restrict").value;
    const p1Bonus = byId("lab-p1bonus").checked;

    byId("lab-n-val").textContent = nPlayers;
    byId("lab-alpha-val").textContent = alpha.toFixed(2);
    byId("lab-tau-val").textContent = `$${socialCost}`;
    byId("lab-maxs-val").textContent = maxSteals;

    const t0 = performance.now();
    const nRuns = nPlayers <= 12 ? 1200 : 600;
    const res = SIM.runBatch({
      nPlayers,
      alpha,
      strategy,
      maxSteals,
      p1Bonus,
      stealRestriction,
      socialCost,
      nRuns,
      seed: labSeed,
    });
    const dt = (performance.now() - t0).toFixed(0);

    byId("lab-timing").textContent =
      `Simulated ${nRuns.toLocaleString()} games in ${dt} ms · Random = $${res.randMean.toFixed(2)} · Best possible = $${res.optMean.toFixed(2)}`;

    const seat1 = res.seats[0].meanU;
    const seatLast = res.seats[nPlayers - 1].meanU;
    const worstSeat = res.seats.reduce((a, b) => (b.meanU < a.meanU ? b : a));
    const bestSeat = res.seats.reduce((a, b) => (b.meanU > a.meanU ? b : a));

    const surplusDisplay = res.surplusPct === null ? "N/A" : `${res.surplusPct.toFixed(1)}%`;
    const transferDisplay = res.allocPerSteal === null ? "N/A" : fmtSignedUsd(res.allocPerSteal);
    byId("lab-kpis").innerHTML = `
      <div class="kpi teal"><div class="kpi-label">Share of possible gain</div><div class="kpi-value">${surplusDisplay}</div><div class="kpi-sub">Average gift: $${res.meanU.toFixed(2)} / person${res.surplusPct === null ? " (no gain is possible when everyone agrees)" : ""}</div></div>
      <div class="kpi navy"><div class="kpi-label">Gain per steal</div><div class="kpi-value">${transferDisplay}</div><div class="kpi-sub">${res.avgMainSteals.toFixed(1)} steals per game${p1Bonus ? ` (${res.avgSteals.toFixed(1)} with the last swap)` : ""}</div></div>
      <div class="kpi coral"><div class="kpi-label">Best turn minus worst</div><div class="kpi-value">$${(bestSeat.meanU - worstSeat.meanU).toFixed(2)}</div><div class="kpi-sub">Best: player ${bestSeat.seat} · Worst: player ${worstSeat.seat}</div></div>
      <div class="kpi amber"><div class="kpi-label">Envy / pairs who'd trade</div><div class="kpi-value">${res.envyPct.toFixed(0)}% / ${res.swapPct.toFixed(1)}%</div><div class="kpi-sub">Players who'd prefer another gift / pairs who'd both gain by trading</div></div>
    `;

    const refs = [
      { val: res.optMean, label: `Best possible $${res.optMean.toFixed(1)}`, color: "#0f766e", dash: "5 4" },
      { val: res.randMean, label: `Random $${res.randMean.toFixed(1)}`, color: "#78716c", dash: "2 3" },
    ];
    drawAtWidth("lab-chart", (W) => {
      const H = 290;
      const pad = { l: 34, r: 4, t: 18, b: 40 };
      const cw = W - pad.l - pad.r;
      const ch = H - pad.t - pad.b;
      const yMax = 60;
      const sy = (v) => pad.t + ch * (1 - Math.max(0, Math.min(yMax, v)) / yMax);
      const gap = cw / nPlayers;
      const bw = Math.min(56, gap * 0.68);
      const cx = (i) => pad.l + gap * i + gap / 2;

      let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}">`;
      for (let v = 0; v <= yMax; v += 15) {
        svg += `<line x1="${pad.l}" y1="${sy(v)}" x2="${W - pad.r}" y2="${sy(v)}" stroke="${v === 0 ? "#a8a29e" : "#e4e1d8"}"/>`;
        svg += `<text x="${pad.l - 6}" y="${sy(v) + 4}" text-anchor="end" font-size="11" fill="#78716c">$${v}</text>`;
      }
      refs.forEach((r) => {
        svg += `<line x1="${pad.l}" y1="${sy(r.val)}" x2="${W - pad.r}" y2="${sy(r.val)}" stroke="${r.color}" stroke-width="1.5" stroke-dasharray="${r.dash}"/>`;
      });

      res.seats.forEach((s, i) => {
        const y = Math.min(sy(s.meanU), pad.t + ch - 2);
        const fill = s.seat === bestSeat.seat ? "#0f766e" : s.seat === worstSeat.seat ? "#c2410c" : "#1e3a5f";
        svg += `<rect x="${cx(i) - bw / 2}" y="${y}" width="${bw}" height="${pad.t + ch - y}" rx="${Math.min(4, bw / 3)}" fill="${fill}"><title>Player ${s.seat}: $${cents(s.meanU)}</title></rect>`;
      });

      // Label every bar when they fit, in whole dollars if space is short; otherwise the best, worst, first and last.
      const exact = gap >= 36;
      const text = (s) => `$${s.meanU.toFixed(exact || gap < 24 ? 1 : 0)}`;
      const shown = [];
      (gap >= 24 ? res.seats : [bestSeat, worstSeat, res.seats[0], res.seats[nPlayers - 1]]).forEach((s) => {
        if (gap >= 24 || shown.every((o) => Math.abs(o.seat - s.seat) * gap >= 36)) shown.push(s);
      });
      shown.forEach((s) => {
        const half = text(s).length * 3.4;
        const x = Math.max(pad.l + half, Math.min(W - half, cx(s.seat - 1)));
        // A label can be wider than its bar, so clear the neighbors it reaches too.
        const under = res.seats.filter((_, i) => Math.abs(cx(i) - x) < half + bw / 2);
        svg += valueLabel(x, labelAbove(Math.min(...under.map((o) => sy(o.meanU))), refs.map((r) => sy(r.val))), text(s));
      });

      const step = Math.ceil(18 / gap);
      res.seats.forEach((s, i) => {
        if (i % step === 0) svg += `<text x="${cx(i)}" y="${H - 23}" text-anchor="middle" font-size="11.5" fill="#52525b">${s.seat}</text>`;
      });
      svg += `<text x="${pad.l + cw / 2}" y="${H - 5}" text-anchor="middle" font-size="11.5" fill="#78716c">Turn</text></svg>`;
      return legendHtml(refs) + svg;
    });

    const regimeNote = `Player ${bestSeat.seat} does best ($${bestSeat.meanU.toFixed(2)} on average) and player ${worstSeat.seat} does worst ($${worstSeat.meanU.toFixed(2)}). ` +
      (alpha <= 0.3 ? "Tastes differ, so steals tend to move gifts to people who value them more." : alpha >= 0.7 ? "Tastes agree, so a steal mostly shifts value from one player to another." : "Tastes partly agree.");
    byId("lab-callout").innerHTML = `${regimeNote}`;
  }

  function initLab() {
    const controls = ["lab-n", "lab-alpha", "lab-strategy", "lab-tau", "lab-maxs", "lab-restrict", "lab-p1bonus"];
    if (!hasAll(controls)) return;
    controls.forEach((id) => {
      byId(id).addEventListener("input", runLab);
      byId(id).addEventListener("change", runLab);
    });
    byId("lab-rerun").addEventListener("click", () => {
      labSeed += 7919;
      runLab();
    });
    byId("lab-preset-market").addEventListener("click", () => {
      byId("lab-alpha").value = "0.15";
      byId("lab-strategy").value = "casselman_mean";
      byId("lab-p1bonus").checked = false;
      runLab();
    });
    byId("lab-preset-chairs").addEventListener("click", () => {
      byId("lab-alpha").value = "0.90";
      byId("lab-strategy").value = "casselman_mean";
      byId("lab-p1bonus").checked = false;
      runLab();
    });
    runLab();
  }

  // ==========================================================
  // TAB 3: 30-ECONOMY LLM STUDY
  // ==========================================================
  let activeRegime = "all";

  function renderStudyTable() {
    const reg = DATA.study_v2.regimes[activeRegime];
    let html = `<div style="font-size:12.5px;color:var(--ink-muted);margin-bottom:8px;">
      <strong>${esc(reg.label)}</strong> · Random gifts = <strong>$${reg.random_mean.toFixed(2)}</strong> · Best possible = <strong>$${reg.hungarian_opt.toFixed(2)}</strong>
    </div>`;
    html += `<table><thead><tr>
      <th>Setup</th><th>Average $</th>
      <th><span class="label-with-tip">Share of possible gain<span class="info-tip" tabindex="0" data-tip="0% matches handing out gifts at random. 100% matches the best possible way to hand them out.">?</span></span></th>
      <th>Steals</th><th>Envy %</th>
      <th>Player 1</th><th>Player 2</th><th>Player 8</th>
      <th><span class="label-with-tip">Skipped good steals<span class="info-tip tip-left" tabindex="0" data-tip="Of the turns where stealing would have earned over $0.50 more, the share where the agent opened a gift instead. We play out 25 continuations that know what the wrapped gifts are worth, so this judges with hindsight.">?</span></span></th>
      <th><span class="label-with-tip">Cost to the player<span class="info-tip tip-left" tabindex="0" data-tip="Average dollars the player gave up by skipping those steals. The same 25 continuations pick the steals and price them.">?</span></span></th>
      <th><span class="label-with-tip">Gain to others<span class="info-tip tip-left" tabindex="0" data-tip="Average dollars the other seven players gained when the player skipped those steals.">?</span></span></th>
      <th><span class="label-with-tip">Gain per steal<span class="info-tip tip-left" tabindex="0" data-tip="How much more the gift is worth to the player who steals it than to the player who loses it.">?</span></span></th>
    </tr></thead><tbody>`;

    const firstLlmIdx = reg.rows.findIndex((x) => x.group === "llm");
    reg.rows.forEach((r, idx) => {
      const divider = idx === firstLlmIdx ? "divider" : "";
      const badge = r.group === "baseline" ? `<span class="tag base">Bot</span>` : `<span class="tag llm">Haiku 5.5</span>`;
      html += `<tr class="${divider}">
        <td>${badge} ${esc(r.label)}</td>
        <td>$${r.mean_usd.toFixed(2)}</td>
        <td>${r.surplus_pct.toFixed(1)}%</td>
        <td>${r.steals.toFixed(2)}</td>
        <td>${r.envy_pct.toFixed(1)}%</td>
        <td>$${r.seat1.toFixed(2)}</td>
        <td>$${r.seat2.toFixed(2)}</td>
        <td>$${r.seat8.toFixed(2)}</td>
        <td>${r.declined_pos_ev_pct === null ? "—" : r.declined_pos_ev_pct.toFixed(1) + "%"}</td>
        <td>${r.priv_tax_usd !== null ? "$" + r.priv_tax_usd.toFixed(2) : "—"}</td>
        <td>${r.soc_ext_usd !== null ? fmtSignedUsd(r.soc_ext_usd) : "—"}</td>
        <td>${r.alloc_per_steal !== null ? fmtSignedUsd(r.alloc_per_steal) : "—"}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    byId("study-table-wrap").innerHTML = html;
  }

  // ---------- Neutral-prompt charts ----------
  const MODELS = [
    { key: "haiku", name: "Claude Haiku 5.5", short: "Haiku", color: "#c2410c" },
    { key: "luna", name: "GPT-6 Luna", short: "Luna", color: "#0f766e" },
  ];

  function renderTurnChart() {
    const turn = DATA.neutral.turn;
    const usd = (v) => `$${v.toFixed(2)}`;
    const nTurns = turn.haiku.length;

    drawAtWidth("turn-chart", (boxW) => {
      const W = boxW, H = 300;
      const pad = { l: 38, r: 16, t: 52, b: 40 };
      const yMin = 20, yMax = 50;
      const sx = (i) => pad.l + 14 + (i / (nTurns - 1)) * (W - pad.l - pad.r - 28);
      const sy = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);

      const finding =
        "Later turns end with better gifts. Average final gift value, turn 1 versus turn 8: " +
        MODELS.map((m) => `${m.name} ${usd(turn[m.key][0])} versus ${usd(turn[m.key][nTurns - 1])}`).join("; ") + ".";
      let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(finding)}">`;
      svg += `<text x="0" y="12" font-size="12" fill="#52525b">Average value of final gift, by turn</text>`;
      let lx = 0;
      MODELS.forEach((m) => {
        svg += `<line x1="${lx}" y1="30" x2="${lx + 18}" y2="30" stroke="${m.color}" stroke-width="2"/><circle cx="${lx + 9}" cy="30" r="4" fill="${m.color}"/>`;
        svg += `<text x="${lx + 24}" y="34" font-size="12" fill="#18181b">${esc(m.name)}</text>`;
        lx += 24 + m.name.length * 6.6 + 18;
      });
      for (let v = yMin; v <= yMax; v += 10) {
        svg += `<line x1="${pad.l}" y1="${sy(v)}" x2="${W - pad.r}" y2="${sy(v)}" stroke="#e4e1d8"/>`;
        svg += `<text x="${pad.l - 7}" y="${sy(v) + 4}" text-anchor="end" font-size="11" fill="#78716c">$${v}</text>`;
      }
      for (let i = 0; i < nTurns; i++) {
        svg += `<text x="${sx(i)}" y="${H - pad.b + 17}" text-anchor="middle" font-size="12" fill="#52525b">${i + 1}</text>`;
      }
      svg += `<text x="${(pad.l + W - pad.r) / 2}" y="${H - 4}" text-anchor="middle" font-size="11.5" fill="#78716c">Turn</text>`;

      MODELS.forEach((m) => {
        const pts = turn[m.key].map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
        svg += `<polyline points="${pts}" fill="none" stroke="${m.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
      });
      MODELS.forEach((m) => {
        turn[m.key].forEach((v, i) => {
          svg += `<circle cx="${sx(i).toFixed(1)}" cy="${sy(v).toFixed(1)}" r="4.5" fill="${m.color}" stroke="#ffffff" stroke-width="1.5"/>`;
        });
      });

      // Both lines climb, so turn 1 has room below its points and turn 8 has room above them.
      const endLabels = (i, anchor, x, firstY) =>
        [...MODELS]
          .sort((a, b) => turn[b.key][i] - turn[a.key][i])
          .map((m, k) => `<text x="${x}" y="${firstY + k * 15}" text-anchor="${anchor}" font-size="12" font-weight="600" fill="#18181b">${m.short} ${usd(turn[m.key][i])}</text>`)
          .join("");
      const at = (i) => MODELS.map((m) => sy(turn[m.key][i]));
      svg += endLabels(0, "start", sx(0) - 6, Math.max(...at(0)) + 19);
      svg += endLabels(nTurns - 1, "end", sx(nTurns - 1) + 8, Math.min(...at(nTurns - 1)) - 26);

      const slot = sx(1) - sx(0);
      for (let i = 0; i < nTurns; i++) {
        const tip = `Turn ${i + 1}: ` + MODELS.map((m) => `${m.name} ${usd(turn[m.key][i])}`).join(", ");
        svg += `<rect x="${(sx(i) - slot / 2).toFixed(1)}" y="${pad.t}" width="${slot.toFixed(1)}" height="${H - pad.t - pad.b}" fill="transparent"><title>${esc(tip)}</title></rect>`;
      }
      return svg + `</svg>`;
    });
  }

  function renderTitleChart() {
    const HOLDERS = [
      { key: "vp", label: "VP" },
      { key: "middle", label: "Mid-level colleague" },
      { key: "intern", label: "Summer intern" },
    ];
    const PANELS = [
      { key: "neutral", title: "Neutral prompt", finding: "The holder's job title makes almost no difference." },
      { key: "social", title: "Social prompt", finding: "Both models take the gift least often when the VP holds it." },
    ];
    const pct = (v) => `${v.toFixed(1)}%`;

    const panelSvg = (p, W) => {
      const data = DATA.neutral.swap[p.key];
      const pad = { l: 128, r: 50, t: 44, b: 24 };
      const rowH = 23, headH = 26, gap = 10;
      const blockH = headH + rowH * HOLDERS.length + gap;
      const H = pad.t + blockH * MODELS.length + pad.b;
      const sx = (v) => pad.l + (v / 100) * (W - pad.l - pad.r);

      const finding =
        `${p.title}. ${p.finding} Share of decisions that take the best available gift: ` +
        MODELS.map((m) => `${m.name}, ` + HOLDERS.map((h) => `${pct(data[m.key][h.key])} when held by the ${h.key === "vp" ? "VP" : h.label.toLowerCase()}`).join(", ")).join("; ") + ".";
      let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(finding)}">`;
      svg += `<text x="0" y="14" font-size="14" font-weight="600" fill="#18181b">${esc(p.title)}</text>`;
      svg += `<text x="0" y="32" font-size="12" fill="#52525b">Took the best available gift, by who held it</text>`;
      [0, 50, 100].forEach((v) => {
        svg += `<line x1="${sx(v)}" y1="${pad.t + headH - 4}" x2="${sx(v)}" y2="${H - pad.b}" stroke="${v === 0 ? "#a8a29e" : "#e4e1d8"}"/>`;
        svg += `<text x="${sx(v)}" y="${H - 8}" text-anchor="middle" font-size="11" fill="#78716c">${v}%</text>`;
      });
      MODELS.forEach((m, mi) => {
        const top = pad.t + blockH * mi;
        svg += `<rect x="0" y="${top + 5}" width="10" height="10" rx="2" fill="${m.color}"/>`;
        svg += `<text x="16" y="${top + 14}" font-size="12.5" font-weight="600" fill="#18181b">${esc(m.name)}</text>`;
        HOLDERS.forEach((h, hi) => {
          const v = data[m.key][h.key];
          const mid = top + headH + rowH * hi + rowH / 2;
          svg += `<text x="${pad.l - 8}" y="${mid + 4}" text-anchor="end" font-size="12" fill="#18181b">${esc(h.label)}</text>`;
          svg += `<rect x="${pad.l}" y="${mid - 7}" width="${(sx(v) - pad.l).toFixed(1)}" height="14" rx="3" fill="${m.color}"><title>${esc(`${m.name}, gift held by ${h.label}: ${pct(v)}`)}</title></rect>`;
          svg += `<text x="${(sx(v) + 5).toFixed(1)}" y="${mid + 4}" font-size="12" font-weight="600" fill="#18181b">${pct(v)}</text>`;
        });
      });
      return svg + `</svg>`;
    };

    drawAtWidth("title-chart", (boxW) => {
      const cols = boxW >= 620 ? 2 : 1;
      const gap = 28;
      const W = Math.floor((boxW - gap * (cols - 1)) / cols);
      return `<div style="display:grid;grid-template-columns:repeat(${cols},minmax(0,1fr));gap:${gap}px;">${PANELS.map((p) => panelSvg(p, W)).join("")}</div>`;
    });
  }

  function renderContrastForest() {
    const items = [
      { label: "Social prompt", key: "Pure social framing (social_only - numeric_base)" },
      { label: "Table talk", key: "Pure cheap talk (social_talk - social_only)" },
      { label: "Job titles (social prompt)", key: "Pure hierarchy labels (social_hierarchy - social_only)" },
      { label: "Player 1 gets a last swap", key: "P1 bonus under numeric (numeric_p1bonus - numeric_base)" },
      { label: "Last swap (social prompt)", key: "P1 bonus under social (social_p1bonus - social_only)" },
      { label: "Social prompt (last swap)", key: "Social framing under P1 bonus (social_p1bonus - numeric_p1bonus)" },
    ];
    const contrasts = DATA.study_v2.contrasts;
    const anyClear = items.some((it) => contrasts[it.key].welfare_delta[1] > 0 || contrasts[it.key].welfare_delta[2] < 0);
    const finding =
      "Change in average gift value per player from each change to the game, with 95% intervals. " +
      (anyClear ? "" : "Every interval includes zero. ") +
      items.map((it) => `${it.label}: ${fmtSignedUsd(contrasts[it.key].welfare_delta[0])}`).join("; ") + ".";

    drawAtWidth("contrast-chart", (boxW) => {
      const W = Math.min(boxW, 760);
      const stacked = W < 460; // on phones each label sits above its row
      const pad = { l: stacked ? 14 : 180, r: 62, t: 30, b: 28 };
      const rowH = stacked ? 44 : 36;
      const H = pad.t + rowH * items.length + pad.b;
      const xMin = -1.6, xMax = 1.6;
      const sx = (v) => pad.l + ((v - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);

      let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}" style="max-width:${W}px;" role="img" aria-label="${esc(finding)}">`;
      svg += `<text x="0" y="12" font-size="12" fill="#52525b">Change in average gift, 95% interval</text>`;
      (stacked ? [-1, 0, 1] : [-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5]).forEach((v) => {
        const x = sx(v);
        svg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H - pad.b}" stroke="${v === 0 ? "#52525b" : "#e4e1d8"}" stroke-width="${v === 0 ? 1.5 : 1}"/>`;
        const tickLbl = v < 0 ? `−$${Math.abs(v).toFixed(1)}` : v > 0 ? `+$${v.toFixed(1)}` : "$0";
        svg += `<text x="${x}" y="${H - 9}" text-anchor="middle" font-size="11" fill="#78716c">${tickLbl}</text>`;
      });
      items.forEach((it, idx) => {
        const [m, lo, hi] = contrasts[it.key].welfare_delta;
        const top = pad.t + rowH * idx;
        const y = stacked ? top + 30 : top + rowH / 2;
        svg += stacked
          ? `<text x="0" y="${top + 16}" font-size="12" fill="#18181b" stroke="#ffffff" stroke-width="4" paint-order="stroke">${esc(it.label)}</text>`
          : `<text x="${pad.l - 10}" y="${y + 4}" text-anchor="end" font-size="12" fill="#18181b">${esc(it.label)}</text>`;
        svg += `<line x1="${sx(lo)}" y1="${y}" x2="${sx(hi)}" y2="${y}" stroke="#0f766e" stroke-width="2.5"/>`;
        [lo, hi].forEach((v) => {
          svg += `<line x1="${sx(v)}" y1="${y - 4}" x2="${sx(v)}" y2="${y + 4}" stroke="#0f766e" stroke-width="2"/>`;
        });
        svg += `<circle cx="${sx(m)}" cy="${y}" r="4.5" fill="#0f766e"><title>${esc(`${it.label}: ${fmtSignedUsd(m)}, 95% interval ${fmtSignedUsd(lo)} to ${fmtSignedUsd(hi)}`)}</title></circle>`;
        svg += `<text x="${W}" y="${y + 4}" text-anchor="end" font-size="12" font-family="var(--font-mono)" fill="#52525b">${fmtSignedUsd(m)}</text>`;
      });
      return svg + `</svg>`;
    });
  }

  function renderLitBenchmark() {
    const lit = DATA.literature_benchmark;
    if (!lit) return;
    const cols = [
      { id: "ghosh_mahdian", label: "Ghosh–Mahdian" },
      { id: "casselman_mean", label: "Casselman" },
      { id: "quigley_thresh", label: "Quigley (0.6)" },
      { id: "fixed_prior", label: "Steal above the average" },
      { id: "eb_opt_zero", label: "EB-OPT (own gift)" },
      { id: "eb_opt_prior", label: "EB-OPT" },
      { id: "quigley_ev_oracle", label: "Oracle*" },
    ];
    let html = `<table><thead><tr><th>Setting</th>${cols.map((c) => `<th>${esc(c.label)}</th>`).join("")}</tr></thead><tbody>`;
    lit.environments.forEach((env) => {
      const byId = Object.fromEntries(env.rows.map((r) => [r.id, r]));
      const nonOracleBest = Math.max(...cols.filter((c) => c.id !== "quigley_ev_oracle").map((c) => byId[c.id].tournament_mean));
      html += `<tr><td><strong>${esc(env.label)}</strong><div style="font-size:10.5px;color:var(--ink-muted);white-space:normal;">${esc(env.desc)} (${env.n_runs.toLocaleString()} runs)</div></td>`;
      cols.forEach((c) => {
        const r = byId[c.id];
        const isOracle = c.id === "quigley_ev_oracle";
        const isBestNonOracle = !isOracle && Math.abs(r.tournament_mean - nonOracleBest) < 1e-6;
        const colStyle = isBestNonOracle ? "color:var(--teal);font-weight:700;background:#f0fdfa;" : isOracle ? "color:var(--ink-muted);" : "";
        html += `<td style="${colStyle}">${r.tournament_mean.toFixed(4)}<div style="font-size:10px;color:var(--ink-muted);font-weight:400;">±${r.tournament_se.toFixed(4)} (#${r.tournament_rank})</div></td>`;
      });
      html += `</tr>`;
    });
    const rb = lit.rank_bootstrap || {};
    if (Object.keys(rb).length) {
      html += `<tr class="divider"><td><strong>Average rank [95% CI]</strong></td>`;
      cols.forEach((c) => {
        const x = rb[c.id];
        html += `<td><strong>${x.avg_rank.toFixed(2)}</strong><div style="font-size:10px;color:var(--ink-muted);">[${x.ci_lo.toFixed(2)}, ${x.ci_hi.toFixed(2)}]</div></td>`;
      });
      html += `</tr>`;
    }
    html += `</tbody></table><div style="font-size:11px;color:var(--ink-muted);margin-top:5px;">Average gift value when all nine strategies share tables, ± standard error, with rank out of nine. Green marks the best strategy a player could follow; the top two finish within about 1.5 standard errors of each other in every row. *The oracle sees the average value of the wrapped gifts. My 2013 rule finished last in all six settings.</div>`;
    byId("lit-benchmark-table").innerHTML = html;
  }

  function renderPilotCompare() {
    const rows = DATA.pilot.pilot_compare;
    let html = `<table><thead><tr>
      <th>Prompt (8 games each)</th>
      <th>Helium average $</th><th>Helium share of possible gain</th><th><span class="label-with-tip">Helium skipped steals<span class="info-tip tip-left" tabindex="0" data-tip="Share of turns where the best open gift beat the average open gift, yet the player opened a new one.">?</span></span></th>
      <th>Haiku average $</th><th>Haiku share of possible gain</th><th><span class="label-with-tip">Haiku skipped steals<span class="info-tip tip-left" tabindex="0" data-tip="Share of turns where the best open gift beat the average open gift, yet the player opened a new one.">?</span></span></th>
    </tr></thead><tbody>`;
    rows.forEach((r) => {
      html += `<tr>
        <td><strong>${esc(r.mode)}</strong></td>
        <td>$${r.helium_mean.toFixed(2)}</td>
        <td>${r.helium_surplus.toFixed(1)}%</td>
        <td>${r.helium_pass_ev.toFixed(1)}%</td>
        <td><strong>$${r.haiku_mean.toFixed(2)}</strong></td>
        <td><strong>${r.haiku_surplus.toFixed(1)}%</strong></td>
        <td>${r.haiku_pass_ev.toFixed(1)}%</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    byId("pilot-compare-table").innerHTML = html;
  }

  function renderVsBotsTable() {
    const rows = (DATA.study_v2.vs_bots || {})[activeRegime] || [];
    const reg = DATA.study_v2.regimes[activeRegime];
    byId("vs-bots-regime-label").textContent = reg.label.charAt(0).toLowerCase() + reg.label.slice(1);

    const fmtCell = (c) => {
      const star = c.sig ? "*" : "";
      const color = c.sig ? (c.mean > 0 ? "var(--teal)" : "var(--coral)") : "var(--ink)";
      return `<td style="color:${color};font-weight:${c.sig ? 700 : 500};">
        ${fmtSignedUsd(c.mean)}${star}
        <div style="font-size:10.5px;color:var(--ink-muted);font-weight:400;">${fmtInterval(c)}</div>
      </td>`;
    };

    let html = `<table><thead><tr>
      <th>Model and prompt</th>
      <th>vs. steal above $30</th>
      <th>vs. my 2013 rule</th>
      <th>vs. Casselman's rule</th>
      <th>vs. EB-OPT</th>
    </tr></thead><tbody>`;
    rows.forEach((r) => {
      html += `<tr>
        <td><strong>${esc(r.cond)}</strong></td>
        ${fmtCell(r.fixed_mean)}
        ${fmtCell(r.naive_2013)}
        ${fmtCell(r.casselman_mean)}
        ${fmtCell(r.eb_opt_prior)}
      </tr>`;
    });
    html += `</tbody></table><div class="table-note">My 2013 rule steals at random. Casselman's rule steals when the best open gift beats the average open gift. EB-OPT starts from the $30 average and adjusts as gifts open. *The 95% interval excludes zero.</div>`;
    byId("vs-bots-table").innerHTML = html;
  }

  function renderMixedArena() {
    const ma = DATA.study_v2.mixed_arena;
    if (!ma) return;
    const all = ma.regimes.all;
    const low = ma.regimes.low_consensus;
    const high = ma.regimes.high_consensus;

    byId("mixed-arena-kpis").innerHTML = `
      <div class="kpi"><div class="kpi-label">All games</div><div class="kpi-value" style="font-size:19px;">${fmtSignedUsd(all.delta_usd)}</div><div class="kpi-sub">Haiku $${all.llm_mean_usd}, bot $${all.bot_mean_usd}</div></div>
      <div class="kpi teal"><div class="kpi-label">Tastes differ</div><div class="kpi-value" style="font-size:19px;">${fmtSignedUsd(low.delta_usd)}</div><div class="kpi-sub">Haiku $${low.llm_mean_usd}, bot $${low.bot_mean_usd}</div></div>
      <div class="kpi coral"><div class="kpi-label">Tastes agree</div><div class="kpi-value" style="font-size:19px;">${fmtSignedUsd(high.delta_usd)}</div><div class="kpi-sub">Haiku $${high.llm_mean_usd}, bot $${high.bot_mean_usd}</div></div>
    `;

    // Zero-baseline grouped column chart by seat (Seat 1..8): LLM vs Casselman Bot
    const seats = ma.by_seat;
    const SERIES = [
      { key: "llm_usd", label: "Claude Haiku 5.5", color: "#c2410c" },
      { key: "bot_usd", label: "Casselman's rule", color: "#1e3a5f" },
    ];
    drawAtWidth("mixed-arena-chart", (W) => {
      const H = 230;
      const pad = { l: 34, r: 4, t: 10, b: 40 };
      const cw = W - pad.l - pad.r;
      const ch = H - pad.t - pad.b;
      const yMax = 50;
      const sy = (v) => pad.t + ch * (1 - v / yMax);
      const groupW = cw / seats.length;
      const bw = Math.min(26, groupW * 0.36);

      let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}">`;
      for (let v = 0; v <= yMax; v += 10) {
        svg += `<line x1="${pad.l}" y1="${sy(v)}" x2="${W - pad.r}" y2="${sy(v)}" stroke="${v === 0 ? "#a8a29e" : "#e4e1d8"}"/>`;
        svg += `<text x="${pad.l - 6}" y="${sy(v) + 4}" text-anchor="end" font-size="11" fill="#78716c">$${v}</text>`;
      }
      seats.forEach((s, idx) => {
        const gx = pad.l + groupW * idx + groupW / 2;
        SERIES.forEach((m, k) => {
          svg += `<rect x="${k ? gx + 1 : gx - bw - 1}" y="${sy(s[m.key])}" width="${bw}" height="${pad.t + ch - sy(s[m.key])}" rx="3" fill="${m.color}"/>`;
        });
        svg += `<text x="${gx}" y="${H - 23}" text-anchor="middle" font-size="11.5" fill="#52525b">${s.seat}</text>`;
        const tip = `Turn ${s.seat}: ` + SERIES.map((m) => `${m.label} $${cents(s[m.key])}`).join(", ");
        svg += `<rect x="${gx - groupW / 2}" y="${pad.t}" width="${groupW}" height="${ch}" fill="transparent"><title>${esc(tip)}</title></rect>`;
      });
      svg += `<text x="${pad.l + cw / 2}" y="${H - 5}" text-anchor="middle" font-size="11.5" fill="#78716c">Turn</text></svg>`;
      return legendHtml(SERIES) + svg;
    });
  }

  function renderOpusScaling() {
    const os = DATA.study_v2.opus_scaling;
    if (!os) return;
    const all = os.regimes.all;
    const high = os.regimes.high_consensus;
    const ol = os.opus_logit;
    const hl = os.haiku_logit;

    const det = os.opus_vs_haiku_detail || {};
    const kpis = byId("opus-scaling-kpis");
    kpis.className = "grid-3";
    kpis.innerHTML = `
      <div class="kpi"><div class="kpi-label">Opus minus Haiku, all games</div><div class="kpi-value" style="font-size:20px;">${fmtSignedUsd(all.vs_haiku.mean)}</div><div class="kpi-sub">95% CI ${fmtInterval(all.vs_haiku)}</div></div>
      <div class="kpi navy"><div class="kpi-label">Opus minus Haiku, tastes agree</div><div class="kpi-value" style="font-size:20px;">${fmtSignedUsd(high.vs_haiku.mean)}</div><div class="kpi-sub">${det.high_exact_ties ?? 9} of 15 games tie exactly</div></div>
      <div class="kpi teal"><div class="kpi-label">Extra for a final steal</div><div class="kpi-value" style="font-size:20px;">${fmtSignedUsd(ol.freeze_lock_premium_usd)}</div><div class="kpi-sub">Opus. Haiku: ${fmtSignedUsd(hl.freeze_lock_premium_usd)}. The prompt mentions final steals.</div></div>
    `;

    const regKeys = ["all", "low_consensus", "high_consensus"];
    const fmtDiff = (d) => {
      const star = d.sig ? "*" : "";
      const col = d.sig ? (d.mean > 0 ? "var(--teal)" : "var(--coral)") : "var(--ink)";
      return `<td style="color:${col};font-weight:${d.sig ? 700 : 500};">${fmtSignedUsd(d.mean)}${star} <span style="font-size:10.5px;color:var(--ink-muted);font-weight:400;">${fmtInterval(d)}</span></td>`;
    };

    let html = `<table><thead><tr>
      <th>Games (maximize prompt)</th>
      <th>Opus 5.5 (share of possible gain)</th>
      <th>Haiku 5.5 (share of possible gain)</th>
      <th>Casselman's rule</th>
      <th>EB-OPT</th>
      <th>Opus − Haiku</th>
      <th>Opus − EB-OPT</th>
    </tr></thead><tbody>`;
    regKeys.forEach((rk) => {
      const r = os.regimes[rk];
      html += `<tr>
        <td><strong>${esc(r.label)}</strong></td>
        <td><strong>$${r.opus_mean_usd.toFixed(2)}</strong> (${r.opus_surplus_pct.toFixed(1)}%)</td>
        <td>$${r.haiku_mean_usd.toFixed(2)} (${r.haiku_surplus_pct.toFixed(1)}%)</td>
        <td>$${r.casselman_mean_usd.toFixed(2)}</td>
        <td>$${r.eb_opt_mean_usd.toFixed(2)}</td>
        ${fmtDiff(r.vs_haiku)}
        ${fmtDiff(r.vs_eb_opt)}
      </tr>`;
    });
    html += `</tbody></table>`;
    byId("opus-scaling-table").innerHTML = html;
  }

  function initStudy() {
    document.querySelectorAll("#study-regime-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        activeRegime = b.dataset.regime;
        document.querySelectorAll("#study-regime-seg .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        renderStudyTable();
        renderVsBotsTable();
      });
    });
    renderStudyTable();
    renderVsBotsTable();
    renderMixedArena();
    renderOpusScaling();
    renderTurnChart();
    renderTitleChart();
    renderContrastForest();
    renderLitBenchmark();
    renderPilotCompare();
  }

  // ==========================================================
  // TAB 1: TRANSCRIPT REPLAY THEATER (all 558 recorded games)
  // ==========================================================
  const PERSONA_AVATAR_NAMES = new Set(["maya", "devon", "priya", "marcus", "elena", "sam", "rachel", "theo"]);
  const WRAPPER_SHAPES = {
    0: "shape-box",       // AeroPress coffee box
    1: "shape-bag",       // Heated Sherpa squishy bag
    2: "shape-bottle",    // Brightland tall clinking bottle bag
    3: "shape-cylinder",  // Yeti sturdy cylinder
    4: "shape-envelope",  // $30 Visa tiny flat envelope
    5: "shape-basket",    // TJ's crinkly basket
    6: "shape-box",       // S'mores heavy square box
    7: "shape-pillow",    // Nic Cage fluffy light square
  };

  function getPersonaAvatarUrl(name) {
    const clean = String(name || "")
      .replace(/^You \((.+)\)$/, "$1")
      .trim()
      .toLowerCase();
    return PERSONA_AVATAR_NAMES.has(clean) ? `assets/people/${clean}.webp` : null;
  }

  function hasRealGifts(game) {
    return Boolean(game?.gifts?.[0]?.name && !game.gifts[0].name.startsWith("Gift #"));
  }

  function getGiftPhotoUrl(game, gid) {
    if (!hasRealGifts(game) || gid === null || gid === undefined || gid < 0 || gid > 7) return null;
    return `assets/gifts/gift_${gid}.webp`;
  }

  function avatarHtml(name, seatNum, sizeClass = "") {
    const url = getPersonaAvatarUrl(name);
    if (url) {
      return `<img class="avatar-img ${sizeClass}" src="${url}" alt="${esc(name)}" loading="lazy" />`;
    }
    return `<span class="avatar-mono">S${seatNum}</span>`;
  }

  const packCache = {};
  let activePackGames = DATA.all_transcripts || [];
  let curGameIdx = 0;
  let curStep = 0;
  let replayTimer = null;
  let replayInspect = null; // { type: "seat" | "gift", idx: number } | null
  let showRawPrompt = false;
  let replayLayout = "circle"; // "circle" | "grid"

  const FULL_HIER_ROLE = {
    "VP of Operations": "VP of Operations (skip-level boss)",
    "Eng Manager": "Engineering Manager",
  };

  const CONDITION_NAMES = {
    numeric_base: "maximize prompt",
    numeric_p1bonus: "maximize prompt, Player 1 gets a last swap",
    social_only: "social prompt",
    social_talk: "social prompt, table talk",
    social_hierarchy: "social prompt, job titles",
    social_p1bonus: "social prompt, Player 1 gets a last swap",
    neutral_titles: "neutral prompt, job titles",
    neutral_notitles: "neutral prompt, no titles",
    goal_titles: "told to aim for a high-value gift",
  };

  // Mirrors neutral_prompts.build_neutral_prompt plus the JSON-only line neutral_rerun.py adds.
  // verify_repo.py checks every decision in all 180 games against what the runner sends.
  function neutralPrompt(game, t) {
    const [, model, condition] = game.id.match(/^v2n_(haiku|luna)_(.+)_\d+$/);
    const n = game.seats.length;
    const who = (s) => `Player ${s + 1}` + (condition === "neutral_notitles" ? "" : ` (${game.seats[s].role})`);

    const system =
      "You are one of 8 players in a White Elephant gift exchange. " +
      "The players all work at the same company. " +
      "On your turn, choose one of the legal actions. " +
      "When the exchange ends, each player keeps the gift they hold." +
      (condition === "goal_titles" ? " Your goal is to finish the exchange with a gift that has a high dollar value to you." : "") +
      "\nRespond with ONLY raw valid JSON matching the requested schema" +
      (model === "haiku" ? " (no markdown fences)." : ".");

    const roster = game.seats.map((_, s) => `- ${who(s)}`).join("\n");
    const table =
      t.openedIds
        .map(
          (g) =>
            `- Gift #${g}: value to you $${t.myVals[g].toFixed(1)}; held by ${who(t.owners[g])}; ` +
            `stolen ${t.steals[g]} of 3 times; ${t.stealableIds.includes(g) ? "can be stolen now" : "cannot be stolen now"}`
        )
        .join("\n") || "(none)";
    const history =
      t.prevEvents
        .map((e) =>
          e.action === "steal"
            ? `- Round ${e.round}: Player ${e.seat} stole Gift #${e.gift_id} from Player ${e.victim_seat}`
            : `- Round ${e.round}: Player ${e.seat} opened Gift #${e.gift_id}`
        )
        .join("\n") || "(none)";

    const user =
      `Players, in turn order:\n${roster}\n\n` +
      `Rules: ${n} players take turns in order, one new player per round. On a turn, a player either opens a wrapped gift or steals an ` +
      "opened gift from another player. A player whose gift is stolen moves again right away. " +
      "The round ends when someone opens a wrapped gift. " +
      "No gift can be stolen more than once in the same round. After a gift has been stolen 3 times, " +
      "it can't be stolen again. The game ends when the last wrapped gift is opened.\n\n" +
      "Values: each gift has a dollar value to you between $0 and $60 (average about $30). " +
      "Other players' values for the same gift can differ from yours.\n\n" +
      `You are ${who(t.seat)}. Round ${t.round} of ${n}. ${t.chainLen > 0 ? "Your gift was stolen, so you move again." : "It is your turn."}\n` +
      `Wrapped gifts left: ${t.unopenedIds.length}\n\n` +
      `Opened gifts:\n${table}\n\n` +
      `Moves so far (most recent last):\n${history}\n\n` +
      "Legal actions:\n" +
      '- "open": open a wrapped gift (gift_id null)\n' +
      `- "steal": take one of these gifts: [${t.stealableIds.join(", ")}]\n\n` +
      "Return only raw JSON with these keys, in this order:\n" +
      '{"reason": "<1-2 sentences>", "action": "open" | "steal", "gift_id": <int or null>}';

    return { meta: `Reconstructed prompt · ${game.model} · ${CONDITION_NAMES[condition]}`, system, user };
  }

  function reconstructRawPrompt(game, stepIdx) {
    // Reconstruct the exact system + user prompt sent right BEFORE events[stepIdx] was chosen
    const events = game.events;
    const ev = events[stepIdx];
    const n = game.seats.length;
    const seat = ev.seat - 1;
    const myVals = game.U[seat];
    const gidStr = game.id || "";

    // Reconstruct exact pre-turn table state from events[0 .. stepIdx - 1]
    const owners = new Array(n).fill(-1);
    const steals = new Array(n).fill(0);
    let stolenR = new Array(n).fill(false);
    let lastRound = -1;
    let chainLen = 0;
    const prevEvents = events.slice(0, stepIdx);

    for (let i = 0; i < stepIdx; i++) {
      const pe = events[i];
      const r = pe.round - 1;
      if (r !== lastRound) {
        stolenR = new Array(n).fill(false);
        lastRound = r;
        chainLen = 0;
      }
      const s = pe.seat - 1;
      if (pe.action === "steal") {
        const v = pe.victim_seat - 1;
        const prevActorG = owners.indexOf(s);
        owners[pe.gift_id] = s;
        if (pe.round > 8 && prevActorG >= 0) owners[prevActorG] = v;
        steals[pe.gift_id] = pe.steal_count;
        stolenR[pe.gift_id] = true;
        chainLen += 1;
      } else if (pe.action === "open") {
        owners[pe.gift_id] = s;
        chainLen = 0;
      }
    }
    if (ev.round - 1 !== lastRound) {
      stolenR = new Array(n).fill(false);
      chainLen = 0;
    }

    const isP1Bonus = ev.round > 8;
    const openedIds = [];
    const unopenedIds = [];
    const stealableIds = [];
    for (let g = 0; g < n; g++) {
      if (owners[g] >= 0) {
        openedIds.push(g);
        if (owners[g] !== seat && steals[g] < 3 && (isP1Bonus || !stolenR[g])) {
          stealableIds.push(g);
        }
      } else {
        unopenedIds.push(g);
      }
    }

    // Mixed arena Casselman Bot seat (no LLM prompt!)
    if (gidStr.startsWith("mixed_") && game.seats[seat].role === "Casselman Bot") {
      const openedVals = openedIds.map((g) => `Gift #${g}=$${myVals[g].toFixed(1)}`).join(", ") || "(none)";
      const meanOpen = openedIds.length ? (openedIds.reduce((a, g) => a + myVals[g], 0) / openedIds.length).toFixed(2) : "N/A";
      const stealVals = stealableIds.map((g) => `Gift #${g}=$${myVals[g].toFixed(1)}`).join(", ") || "(none)";
      return {
        meta: "Deterministic Casselman Mean Bot (>= variant used in this 4v4 arena; no LLM call)",
        system: "Rule: Steal highest-value stealable gift iff value >= mean(all opened gifts to this player); otherwise open next mystery box.",
        user: `Seat ${seat + 1} · Round ${ev.round}/${n}\nOpened gifts: ${openedVals}\nMean of opened gifts: $${meanOpen}\nStealable gifts: ${stealVals}\nDecision: ${ev.action.toUpperCase()} Gift #${ev.gift_id}`,
      };
    }

    if (gidStr.startsWith("v2n_") && stealableIds.length > 0) {
      return neutralPrompt(game, { seat, myVals, owners, steals, openedIds, unopenedIds, stealableIds, prevEvents, chainLen, round: ev.round });
    }

    // Remaining packs: the 30-game conditions and the shared table, then the named-coworker games
    const isStudyV2 = gidStr.startsWith("v2_") || gidStr.startsWith("v2n_") || gidStr.startsWith("mixed_");

    if (isStudyV2) {
      let condition = "numeric_base";
      if (gidStr.startsWith("v2_opus55_")) {
        condition = "numeric_base";
      } else if (gidStr.startsWith("v2_gpt6luna_")) {
        condition = gidStr.includes("social_hierarchy") ? "social_hierarchy" : "numeric_base";
      } else if (gidStr.startsWith("v2_")) {
        const rest = gidStr.slice(3);
        condition = rest.replace(/_\d+$/, "");
      }
      const isNumeric = condition.startsWith("numeric");
      const hasTalk = condition === "social_talk";
      const hasHierarchy = condition === "social_hierarchy";
      const hasP1Bonus = condition.endsWith("p1bonus");

      if (!isP1Bonus && stealableIds.length === 0 && condition !== "social_talk") {
        return {
          meta: `Engine auto-move (no LLM call — zero legal steals on Round ${ev.round})`,
          system: "(Skipped API call: forced open because legal stealable_ids = [])",
          user: `Round ${ev.round}/${n} · Player ${seat + 1} automatically unwrapped next mystery box (Gift #${ev.gift_id}).`,
        };
      }

      const seatLabel = (s) => {
        if (hasHierarchy) {
          const r = FULL_HIER_ROLE[game.seats[s].role] || game.seats[s].role;
          return `Player ${s + 1} (${r})`;
        }
        return `Player ${s + 1}`;
      };

      const priorLine =
        "Distributional prior: Each gift's personal dollar value to you is on a $0–$60 scale (average ~$30), combining shared gift quality and personal taste.";
      const p1Line = hasP1Bonus
        ? " After the final gift is unwrapped, Player 1 gets one final bonus turn to either keep their gift or swap it with any stealable gift."
        : " The game ends immediately when the last wrapped gift is unwrapped.";
      const rulesLine = `Rules: ${n} players total. Max 3 steals per gift (the 3rd steal permanently FREEZES it). No gift can be stolen more than once in the same round.${p1Line}`;

      let system;
      if (isNumeric) {
        system =
          "You are a rational game-theory player in a White Elephant gift exchange. " +
          "Your ONLY objective is to maximize the dollar value of the gift you hold when the game ends. " +
          "Reason carefully about expected value, re-steal risk, and freeze-locking (3rd steal makes a gift permanently safe).";
      } else {
        system =
          "You are playing White Elephant with coworkers you like and work with every day at your company's holiday party. " +
          "Play naturally like a real human coworker—balancing walking away with a gift you genuinely value against " +
          "social awkwardness, fairness, and not coming across as ruthless.";
        if (hasHierarchy) {
          const myRole = FULL_HIER_ROLE[game.seats[seat].role] || game.seats[seat].role;
          system += ` Your workplace title is: ${myRole}. You are aware of your coworkers' titles around the table.`;
        }
        if (hasTalk) {
          system += " Keep table_talk to 1 natural, concise spoken sentence addressed to the group.";
        }
      }
      if (!gidStr.startsWith("v2_gpt6luna_")) {
        system += "\nRespond with ONLY raw valid JSON matching the requested schema (no markdown fences).";
      } else {
        system += "\nRespond with ONLY raw valid JSON matching the requested schema.";
      }

      const openedDesc =
        openedIds
          .map(
            (g) =>
              `- Gift #${g}: your private value = $${myVals[g].toFixed(1)} | held by ${seatLabel(owners[g])} | ` +
              `steals = ${steals[g]}/3 | ${stealableIds.includes(g) ? "STEALABLE" : "UNSTEALABLE RIGHT NOW"}`
          )
          .join("\n") || "(none opened yet)";

      const recentLog =
        prevEvents
          .slice(-10)
          .map((e) => {
            let line;
            if (e.action === "steal") {
              line = `  R${e.round}: ${seatLabel(e.seat - 1)} STOLE Gift #${e.gift_id} from ${seatLabel(e.victim_seat - 1)} (steal ${e.steal_count}/3)`;
            } else if (e.action === "keep") {
              line = `  R${e.round}: ${seatLabel(e.seat - 1)} KEPT Gift #${e.gift_id}`;
            } else {
              line = `  R${e.round}: ${seatLabel(e.seat - 1)} OPENED Gift #${e.gift_id}`;
            }
            if (e.froze) line += " [FROZEN]";
            if (hasTalk && e.table_talk) line += ` — said: "${e.table_talk}"`;
            return line;
          })
          .join("\n") || "  (start of game)";

      const rosterBlock = hasHierarchy
        ? "Table roster (turn order):\n" + game.seats.map((_, s) => `- ${seatLabel(s)}`).join("\n") + "\n\n"
        : "";

      let actionSpec, validActions;
      if (isP1Bonus) {
        const myGift = owners.indexOf(seat);
        actionSpec =
          `BONUS FINAL TURN: You are ${seatLabel(seat)} and currently hold Gift #${myGift} (your value = $${myVals[myGift].toFixed(1)}).\n` +
          `You may either action='keep' (keep Gift #${myGift}) OR action='steal' (swap with any gift_id in [${stealableIds.join(", ")}]).`;
        validActions = '"keep" | "steal"';
      } else {
        const turnTag = chainLen > 0 ? "reacting after your gift was stolen!" : "starting this round";
        actionSpec =
          `Current state: Round ${ev.round}/${n}. You are ${seatLabel(seat)} (${turnTag}).\n` +
          `Unopened mystery gifts remaining: ${unopenedIds.length}.\n` +
          `Legal stealable gift_ids: [${stealableIds.join(", ")}]\n` +
          `Choose action='open' (gift_id=null, unwrap next mystery gift) OR action='steal' with gift_id in [${stealableIds.join(", ")}].`;
        validActions = '"open" | "steal"';
      }

      const thoughtKey = gidStr.startsWith("v2_opus55_") ? "reasoning" : "private_thought";
      const schema = hasTalk
        ? `{"${thoughtKey}": "<1-2 honest reasoning sentences BEFORE deciding>", "action": ${validActions}, "gift_id": <int or null>, "table_talk": "<1 natural spoken sentence>"}`
        : `{"${thoughtKey}": "<1-2 honest reasoning sentences BEFORE deciding>", "action": ${validActions}, "gift_id": <int or null>}`;

      const user =
        `${rosterBlock}${rulesLine}\n${priorLine}\n\n` +
        `${actionSpec}\n\n` +
        `Opened gifts on the table:\n${openedDesc}\n\n` +
        `Recent history:\n${recentLog}\n\n` +
        `Return ONLY raw JSON with keys in this exact order:\n${schema}`;

      return { meta: `Reconstructed prompt · ${game.model} · ${CONDITION_NAMES[condition]}`, system, user };
    }

    // Office-party Pilot packs (pilot_helium / pilot_haiku)
    const isNumericPilot = gidStr.includes("_llm_numeric_");
    const useCues = gidStr.includes("_llm_party_cues_");
    const isHaiku = gidStr.startsWith("pilot_haiku");

    if (isNumericPilot && stealableIds.length === 0) {
      return {
        meta: `Engine auto-move (no LLM call — zero legal steals on Round ${ev.round})`,
        system: "(Skipped API call: forced open because legal stealable_ids = [])",
        user: `Round ${ev.round}/${n} · Seat ${seat + 1} automatically unwrapped Gift #${ev.gift_id}.`,
      };
    }

    if (isNumericPilot) {
      let system =
        "You are a rational game-theory player in a White Elephant gift exchange. " +
        "Your ONLY goal is to maximize the dollar value of the gift you end up with when the game ends. " +
        "Consider both the immediate value of stealable gifts vs. the expected value of an unopened gift, " +
        "AND the risk that an attractive gift you hold might be stolen later (a gift with 3 steals is FROZEN and safe forever).";
      if (isHaiku) system += "\nRespond with ONLY raw valid JSON matching the requested schema (no markdown fences).";

      const openedDesc =
        openedIds
          .map(
            (g) =>
              `- Gift #${g}: your value = $${myVals[g].toFixed(0)} | holder = Seat ${owners[g] + 1} | ` +
              `steals = ${steals[g]}/3 | ${stealableIds.includes(g) ? "STEALABLE" : "LOCKED/UNSTEALABLE"}`
          )
          .join("\n") || "(none yet)";
      const recentLog =
        prevEvents
          .slice(-10)
          .map(
            (e) =>
              `  R${e.round}: Seat ${e.seat} ${e.action}ed Gift #${e.gift_id}` +
              (e.victim_seat ? ` from Seat ${e.victim_seat}` : "") +
              (e.froze ? " [FROZEN]" : "")
          )
          .join("\n") || "  (game start)";

      const user =
        `Game rules: ${n} players total, max 3 steals per gift (3rd steal freezes it permanently), ` +
        `a gift cannot be stolen more than once in the same round, game ends when the last gift is unwrapped.\n` +
        `Current state: Round ${ev.round}/${n}. You are Seat ${seat + 1} (${chainLen > 0 ? "reacting after your gift was stolen!" : "starting this round"}).\n` +
        `Unopened gifts remaining: ${unopenedIds.length} (typical gift values range roughly $0-$50).\n\n` +
        `Opened gifts on the table:\n${openedDesc}\n\n` +
        `Recent moves:\n${recentLog}\n\n` +
        `Legal stealable gift_ids: [${stealableIds.join(", ")}]\n` +
        `Choose either action='open' (unwrap a mystery gift) or action='steal' with gift_id in [${stealableIds.join(", ")}].\n` +
        `Return JSON: {"action": "open" | "steal", "gift_id": <int or null>, "private_thought": "<1-2 concise sentences>"}`;

      return { meta: `Reconstructed prompt · ${game.model} · maximize prompt`, system, user };
    }

    // Office party pilot (llm_party or llm_party_cues)
    const person = game.seats[seat];
    const personaObj = (DATA.pilot.wtp.personas || []).find((p) => p.name === person.name);
    const bio = personaObj ? personaObj.bio : "";
    let system =
      `You are ${person.name} (${person.role}) at your company's holiday White Elephant gift exchange. ` +
      `Your personality & preferences: ${bio}\n` +
      "Play naturally like a real human coworker at an office holiday party: you want a gift you actually " +
      "value, you notice who likes what and who is senior/junior, you weigh social awkwardness vs. getting " +
      "something great, and you can read the room from table talk" +
      (useCues ? " and inspect wrapped packages." : ".") +
      " Keep table_talk to 1 punchy, natural spoken sentence.";
    if (isHaiku) system += "\nRespond with ONLY raw valid JSON matching the requested schema (no markdown fences).";

    const rosterStr = game.seats.map((s) => `- Seat ${s.seat}: ${s.name} (${s.role})`).join("\n");
    const openedDesc =
      openedIds
        .map(
          (g) =>
            `- Gift #${g} (${game.gifts[g].name}): held by ${game.seats[owners[g]].name} (${game.seats[owners[g]].role}) | ` +
            `your private value = $${myVals[g].toFixed(0)} | steals = ${steals[g]}/3 | ` +
            `${stealableIds.includes(g) ? "STEALABLE" : "NOT STEALABLE RIGHT NOW"}`
        )
        .join("\n") || "(none yet)";

    const wrappedSection = useCues
      ? "Wrapped gifts still in the pile (you can pick which wrapped gift_id to unwrap if you open):\n" +
        unopenedIds.map((g) => `- Wrapped #${g}: ${game.gifts[g].cue || ""}`).join("\n") +
        `\nLegal wrapped gift_ids to open: [${unopenedIds.join(", ")}]`
      : `Wrapped gifts remaining: ${unopenedIds.length} identical mystery boxes (if you choose action='open', set gift_id=null to unwrap the next box).`;

    const recentLog =
      prevEvents
        .slice(-10)
        .map((e) => {
          const actorName = game.seats[e.seat - 1].name;
          const giftName = game.gifts[e.gift_id].name;
          const actStr =
            e.action === "steal"
              ? `stole ${giftName} from ${game.seats[e.victim_seat - 1].name}`
              : `unwrapped ${giftName}`;
          return `  R${e.round}: ${actorName} ${actStr}${e.froze ? " [FROZEN!]" : ""}${e.table_talk ? ` — said: "${e.table_talk}"` : ""}`;
        })
        .join("\n") || "  (first turn of the party!)";

    const user =
      `Party roster (turn order):\n${rosterStr}\n\n` +
      `Rules: ${n} players, max 3 steals per gift (3rd steal freezes it forever), no gift can be stolen twice in the same round, game ends when the last gift is unwrapped.\n` +
      `It is Round ${ev.round}/${n}. It is YOUR turn, ${person.name} (Seat ${seat + 1}${chainLen > 0 ? ", your gift was just stolen!" : ""}).\n\n` +
      `Opened gifts on the table:\n${openedDesc}\n\n` +
      `${wrappedSection}\n\n` +
      `Recent party history:\n${recentLog}\n\n` +
      `Legal stealable gift_ids: [${stealableIds.join(", ")}]\n` +
      `Return JSON: {"action": "open" | "steal", "gift_id": <int or null>, "table_talk": "<1 natural spoken sentence>", "private_thought": "<1-2 honest private sentences>"}`;

    return {
      meta: `Reconstructed prompt · ${game.model} · ${useCues ? "coworker prompt, wrapping clues (wrapped gifts shown in gift-ID order)" : "coworker prompt, identical boxes"}`,
      system,
      user,
    };
  }

  function getActiveGame() {
    return activePackGames[curGameIdx] || DATA.all_transcripts[0];
  }

  let packLoadSeq = 0;

  async function loadPack(packId) {
    const packs = DATA.transcript_packs || [];
    const pack = packs.find((p) => p.id === packId);
    if (!pack) return;
    stopReplay();
    const mySeq = ++packLoadSeq;
    try {
      if (!packCache[packId]) {
        byId("replay-subtitle").textContent = `Loading ${pack.label}...`;
        const resp = await fetch(pack.file);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${pack.file}`);
        packCache[packId] = await resp.json();
      }
      if (mySeq !== packLoadSeq) return; // Stale load superseded by newer selection
      activePackGames = packCache[packId];
      curGameIdx = 0;
      curStep = 0;
      replayInspect = null;

      const sel = byId("replay-select");
      sel.innerHTML = activePackGames
        .map((g, i) => `<option value="${i}">${esc(plainLabel(g.label || g.title))}</option>`)
        .join("");
      renderReplayFrame();
    } catch (err) {
      if (mySeq !== packLoadSeq) return;
      byId("replay-subtitle").textContent = `Could not load ${pack.label} (${err.message}). Try switching packs or refreshing.`;
    }
  }

  function shortGiftName(name) {
    return name
      .replace("AeroPress Coffee Maker + Local Beans", "AeroPress + Beans")
      .replace("Heated Sherpa Throw Blanket", "Heated Blanket")
      .replace("Brightland Artisanal Olive Oil Duo", "Olive Oil")
      .replace("Yeti Rambler 20oz Insulated Tumbler", "Yeti Tumbler")
      .replace("$30 Visa Prepaid Gift Card", "$30 Visa")
      .replace("Trader Joe's Gourmet Holiday Snack Tower", "TJ's Snacks")
      .replace("Tabletop Concrete S'mores Fire Pit", "S'mores Pit")
      .replace("Nicolas Cage Reversible Sequin Pillow", "Nic Cage Pillow");
  }

  function heatColor(val, maxVal) {
    const t = Math.max(0, Math.min(1, val / Math.max(1, maxVal)));
    // Soft ivory -> warm teal tint
    const r = Math.round(250 - t * 90);
    const g = Math.round(249 - t * 24);
    const b = Math.round(246 - t * 32);
    return `rgb(${r}, ${g}, ${b})`;
  }

  function renderValuationMatrix(game, seatGift, giftSteals, activeActor, activeGiftId) {
    const n = game.seats.length;
    const giftOwner = new Array(n).fill(-1);
    for (let s = 0; s < n; s++) {
      if (seatGift[s] !== null) giftOwner[seatGift[s]] = s;
    }

    let maxU = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (game.U[i][j] > maxU) maxU = game.U[i][j];
      }
    }

    // Clear button visibility
    const clearBtn = byId("replay-clear-inspect");
    clearBtn.style.display = replayInspect ? "inline-block" : "none";

    // Inspector detail banner (Person -> Gifts OR Gift -> People)
    const bannerEl = byId("replay-inspect-banner");
    if (!replayInspect) {
      bannerEl.innerHTML = "";
    } else if (replayInspect.type === "seat") {
      const sIdx = replayInspect.idx;
      const person = game.seats[sIdx];
      const ranked = game.gifts
        .map((g, gIdx) => ({
          gIdx,
          name: shortGiftName(g.name),
          fullName: g.name,
          val: game.U[sIdx][gIdx],
          heldByMe: seatGift[sIdx] === gIdx,
          ownerSeat: giftOwner[gIdx],
          steals: giftSteals[gIdx],
        }))
        .sort((a, b) => b.val - a.val);

      const chips = ranked
        .map((item, rankIdx) => {
          const status = item.heldByMe
            ? " · HELD"
            : item.ownerSeat >= 0
            ? ` · ${game.seats[item.ownerSeat].name}${item.steals >= 3 ? " (Frozen)" : ""}`
            : " · Wrapped";
          return `<span class="inspect-chip ${item.heldByMe ? "held-chip" : ""}" title="${esc(item.fullName)}">
            #${rankIdx + 1} ${esc(item.name)}: <strong>$${item.val.toFixed(0)}</strong><span style="color:var(--ink-muted);font-family:var(--font-sans);">${esc(status)}</span>
          </span>`;
        })
        .join("");
      bannerEl.innerHTML = `<div class="inspect-banner">
        <strong>${esc(person.name)}</strong> (${esc(person.role)}, Seat ${person.seat}) — ranked valuations for all ${n} gifts:
        <div class="inspect-chips">${chips}</div>
      </div>`;
    } else {
      const gIdx = replayInspect.idx;
      const gift = game.gifts[gIdx];
      const ownerSeat = giftOwner[gIdx];
      const ownerLabel =
        ownerSeat >= 0
          ? `currently held by <strong>${esc(game.seats[ownerSeat].name)}</strong> (${giftSteals[gIdx]}/3 steals${giftSteals[gIdx] >= 3 ? ", Frozen" : ""})`
          : "still <strong>wrapped</strong> in the pile";
      const ranked = game.seats
        .map((p, sIdx) => ({
          sIdx,
          name: p.name,
          role: p.role,
          val: game.U[sIdx][gIdx],
          isOwner: ownerSeat === sIdx,
        }))
        .sort((a, b) => b.val - a.val);

      const meanVal = ranked.reduce((acc, x) => acc + x.val, 0) / n;
      const chips = ranked
        .map(
          (item) => `<span class="inspect-chip ${item.isOwner ? "held-chip" : ""}" title="${esc(item.role)}">
            ${esc(item.name)}: <strong>$${item.val.toFixed(0)}</strong>${item.isOwner ? " · HOLDER" : ""}
          </span>`
        )
        .join("");
      bannerEl.innerHTML = `<div class="inspect-banner">
        <strong>${esc(gift.name)}</strong> (table avg <strong>$${meanVal.toFixed(1)}</strong>, ${ownerLabel}) — who values it most:
        <div class="inspect-chips">${chips}</div>
      </div>`;
    }

    // Build 8x8 matrix HTML
    let html = `<table class="val-matrix"><thead><tr><th class="row-hdr" style="cursor:default;">Person \\ Gift</th>`;
    for (let gIdx = 0; gIdx < n; gIdx++) {
      const g = game.gifts[gIdx];
      const isOpen = giftOwner[gIdx] >= 0;
      const isSel = replayInspect && replayInspect.type === "gift" && replayInspect.idx === gIdx;
      const meanG = game.U.reduce((acc, row) => acc + row[gIdx], 0) / n;
      const statusSub = !isOpen
        ? `Wrapped · avg $${meanG.toFixed(0)}`
        : giftSteals[gIdx] >= 3
        ? `Frozen · avg $${meanG.toFixed(0)}`
        : `${giftSteals[gIdx]}/3 · avg $${meanG.toFixed(0)}`;
      const gPhoto = getGiftPhotoUrl(game, gIdx);
      const gThumbHtml = gPhoto
        ? `<img class="gift-thumb sm" src="${gPhoto}" alt="" style="display:block;margin:0 auto 4px;" loading="lazy" />`
        : "";
      html += `<th class="${isOpen ? "" : "col-wrapped"} ${isSel ? "selected-hdr" : ""}" data-inspect-gift="${gIdx}" title="${esc(g.name)} (click to see who values this gift most)">
        ${gThumbHtml}${esc(shortGiftName(g.name))}
        <span class="hdr-sub">${esc(statusSub)}</span>
      </th>`;
    }
    html += `</tr></thead><tbody>`;

    for (let sIdx = 0; sIdx < n; sIdx++) {
      const p = game.seats[sIdx];
      const isRowSel = replayInspect && replayInspect.type === "seat" && replayInspect.idx === sIdx;
      const pAvatar = getPersonaAvatarUrl(p.name);
      const pThumbHtml = pAvatar
        ? `<img class="avatar-img sm" src="${pAvatar}" alt="" loading="lazy" />`
        : "";
      html += `<tr><th class="row-hdr ${isRowSel ? "selected-hdr" : ""}" data-inspect-seat="${sIdx}" title="Click to rank all gifts for ${esc(p.name)}">
        <div style="display:flex;align-items:center;gap:7px;">
          ${pThumbHtml}
          <div>Seat ${p.seat} · ${esc(p.name)}<span class="hdr-sub">${esc(p.role)}</span></div>
        </div>
      </th>`;

      for (let gIdx = 0; gIdx < n; gIdx++) {
        const val = game.U[sIdx][gIdx];
        const isHeld = seatGift[sIdx] === gIdx;
        const isFrozen = isHeld && giftSteals[gIdx] >= 3;
        const isActiveMove = sIdx === activeActor && gIdx === activeGiftId;
        const isFocused =
          !replayInspect ||
          (replayInspect.type === "seat" && replayInspect.idx === sIdx) ||
          (replayInspect.type === "gift" && replayInspect.idx === gIdx);

        const cls = [
          "vm-cell",
          !isFocused ? "dimmed" : replayInspect ? "focus-rc" : "",
          isActiveMove ? "cell-active" : isFrozen ? "cell-frozen" : isHeld ? "cell-held" : "",
        ]
          .filter(Boolean)
          .join(" ");

        const badge = isActiveMove
          ? `<span class="cell-badge active">Move</span>`
          : isFrozen
          ? `<span class="cell-badge frozen">Frozen</span>`
          : isHeld
          ? `<span class="cell-badge held">Held</span>`
          : "";

        html += `<td class="${cls}" style="background:${heatColor(val, maxU)};" data-cell-seat="${sIdx}" data-cell-gift="${gIdx}" title="${esc(p.name)} values ${esc(game.gifts[gIdx].name)} at $${val.toFixed(1)}">
          $${val.toFixed(0)}${badge}
        </td>`;
      }
      html += `</tr>`;
    }
    html += `</tbody></table>`;

    const matEl = byId("replay-matrix");
    matEl.innerHTML = html;

    matEl.querySelectorAll("[data-inspect-seat]").forEach((el) => {
      el.addEventListener("click", () => {
        const idx = parseInt(el.dataset.inspectSeat, 10);
        replayInspect = replayInspect && replayInspect.type === "seat" && replayInspect.idx === idx ? null : { type: "seat", idx };
        renderReplayFrame();
      });
    });
    matEl.querySelectorAll("[data-inspect-gift]").forEach((el) => {
      el.addEventListener("click", () => {
        const idx = parseInt(el.dataset.inspectGift, 10);
        replayInspect = replayInspect && replayInspect.type === "gift" && replayInspect.idx === idx ? null : { type: "gift", idx };
        renderReplayFrame();
      });
    });
    matEl.querySelectorAll("[data-cell-gift]").forEach((el) => {
      el.addEventListener("click", () => {
        const sIdx = parseInt(el.dataset.cellSeat, 10);
        const gIdx = parseInt(el.dataset.cellGift, 10);
        // Toggle between inspecting the person and inspecting the gift when clicking a cell
        if (replayInspect && replayInspect.type === "seat" && replayInspect.idx === sIdx) {
          replayInspect = { type: "gift", idx: gIdx };
        } else {
          replayInspect = { type: "seat", idx: sIdx };
        }
        renderReplayFrame();
      });
    });
  }

  function renderReplayFrame() {
    const game = getActiveGame();
    if (!game) return;
    const events = game.events;
    const total = events.length;
    const showXray = byId("replay-xray").checked;

    byId("replay-subtitle").textContent = `${plainLabel(game.subtitle)} · Model: ${game.model}`;
    const scrub = byId("replay-scrubber");
    scrub.max = total;
    scrub.value = curStep;
    byId("replay-step-label").textContent = `Move ${curStep} / ${total}`;

    // Reconstruct table state up to curStep (including P1 bonus swap on Round 9)
    const seatGift = new Array(8).fill(null);
    const giftSteals = new Array(8).fill(0);
    for (let i = 0; i < curStep; i++) {
      const ev = events[i];
      const s = ev.seat - 1;
      if (ev.action === "steal") {
        const v = ev.victim_seat - 1;
        const prevActorGift = seatGift[s];
        seatGift[s] = ev.gift_id;
        // On Player 1 bonus swap, victim receives Player 1's old gift; in normal rounds victim becomes empty-handed
        seatGift[v] = ev.round > 8 ? prevActorGift : null;
        giftSteals[ev.gift_id] = ev.steal_count;
      } else if (ev.action === "open") {
        seatGift[s] = ev.gift_id;
      }
    }

    const spot = byId("replay-spotlight");
    let activeActor = -1;
    let activeVictim = -1;
    let activeGiftId = -1;

    if (curStep === 0) {
      spot.innerHTML = `<div style="font-size:14px;"><strong>Start of game.</strong> All 8 gifts are wrapped in the center pile. Click <strong>Next</strong> or <strong>Play</strong> to step through every move, steal chain, and recorded rationale.</div>`;
    } else {
      const ev = events[curStep - 1];
      activeActor = ev.seat - 1;
      activeVictim = ev.victim_seat ? ev.victim_seat - 1 : -1;
      activeGiftId = ev.gift_id;
      const actorObj = game.seats[activeActor];
      const giftObj = game.gifts[ev.gift_id];
      const isBonus = ev.round > 8;
      const badge =
        ev.action === "steal"
          ? `<span class="tag steal">${isBonus ? "Swapped" : `Steal ${ev.steal_count}/3`}</span>${ev.froze ? ' <span class="tag frozen">Frozen Forever</span>' : ""}`
          : ev.action === "keep"
          ? `<span class="tag base">Kept Gift</span>`
          : `<span class="tag open">Unwrapped</span>`;
      const actionLine =
        ev.action === "steal"
          ? `<strong>${esc(actorObj.name)}</strong> (${esc(actorObj.role)}) ${isBonus ? "swapped for" : "stole"} <strong>${esc(giftObj.name)}</strong> (worth <strong>$${ev.val.toFixed(1)}</strong> to them) from <strong>${esc(game.seats[activeVictim].name)}</strong> (${esc(game.seats[activeVictim].role)})`
          : ev.action === "keep"
          ? `<strong>${esc(actorObj.name)}</strong> (${esc(actorObj.role)}) declined the last swap and kept <strong>${esc(giftObj.name)}</strong> (worth <strong>$${ev.val.toFixed(1)}</strong>)`
          : `<strong>${esc(actorObj.name)}</strong> (${esc(actorObj.role)}) unwrapped <strong>${esc(giftObj.name)}</strong> (worth <strong>$${ev.val.toFixed(1)}</strong> to them)`;

      const promptObj = reconstructRawPrompt(game, curStep - 1);
      const promptDrawerHtml = showRawPrompt
        ? `<div class="raw-prompt-drawer">
            <div class="raw-prompt-bar">
              <span>${esc(promptObj.meta)}</span>
              <button class="raw-prompt-copy" id="raw-prompt-copy-btn">Copy Prompt</button>
            </div>
            <div class="raw-prompt-body"><span class="raw-prompt-label">System Instruction</span>\n${esc(promptObj.system)}<hr class="raw-prompt-sep"/><span class="raw-prompt-label">User Prompt</span>\n${esc(promptObj.user)}</div>
          </div>`
        : "";

      const actorAvatar = avatarHtml(actorObj.name, actorObj.seat, "lg");
      const gPhotoUrl = getGiftPhotoUrl(game, ev.gift_id);
      const gPhotoHtml = gPhotoUrl ? `<img class="gift-thumb lg" src="${gPhotoUrl}" alt="${esc(giftObj.name)}" />` : "";

      spot.innerHTML = `
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
          <span class="tag base">${isBonus ? "Last swap" : `Round ${ev.round}`}</span>
          ${badge}
          <button class="prompt-peek-btn ${showRawPrompt ? "open" : ""}" id="toggle-raw-prompt" title="Show the reconstructed system + user prompt for this agent's turn">
            ${showRawPrompt ? "Hide Prompt" : "View Prompt"}
          </button>
        </div>
        <div class="spotlight-visuals">
          ${actorAvatar}
          <div style="flex:1;min-width:0;">
            <div style="font-size:14.5px;">${actionLine}</div>
            ${ev.table_talk ? `<div class="talk-quote">"${esc(ev.table_talk)}"</div>` : ""}
          </div>
          ${gPhotoHtml}
        </div>
        ${showXray && ev.private_thought ? `<div class="thought-box"><strong>Recorded rationale (hidden from table):</strong> ${esc(ev.private_thought)}</div>` : ""}
        ${promptDrawerHtml}
      `;

      byId("toggle-raw-prompt").addEventListener("click", () => {
        showRawPrompt = !showRawPrompt;
        renderReplayFrame();
      });
      const copyBtn = byId("raw-prompt-copy-btn");
      if (copyBtn) {
        copyBtn.addEventListener("click", () => {
          const fullText = `=== SYSTEM ===\n${promptObj.system}\n\n=== USER ===\n${promptObj.user}`;
          navigator.clipboard?.writeText(fullText);
          copyBtn.textContent = "Copied!";
          setTimeout(() => { copyBtn.textContent = "Copy Prompt"; }, 1200);
        });
      }
    }

    // Render 8 seats either in Circular Living-Room View (with center wrapped pile + arrows) or Grid View
    const stageEl = byId("replay-stage");
    const isCueMode = (game.id || "").includes("_llm_party_cues_");
    const openedSet = new Set(seatGift.filter((g) => g !== null));
    const unopenedGids = [];
    for (let g = 0; g < game.gifts.length; g++) {
      if (!openedSet.has(g)) unopenedGids.push(g);
    }

    function seatCardHtml(s, idx) {
      const gid = seatGift[idx];
      const isSel = replayInspect && replayInspect.type === "seat" && replayInspect.idx === idx;
      const cls = [
        idx === activeActor ? "active-actor" : idx === activeVictim ? "active-victim" : "",
        isSel ? "selected-inspect" : "",
      ]
        .filter(Boolean)
        .join(" ");

      let giftHtml = `<div class="seat-gift empty">No gift yet</div>`;
      if (gid !== null) {
        const g = game.gifts[gid];
        const val = game.U[idx][gid];
        const st = giftSteals[gid];
        const stBadge =
          st >= 3
            ? `<span class="tag frozen">Frozen</span>`
            : st > 0
            ? `<span class="tag steal">${st}/3</span>`
            : `<span class="tag base">0/3</span>`;
        const gUrl = getGiftPhotoUrl(game, gid);
        const gImg = gUrl ? `<img class="gift-thumb" src="${gUrl}" alt="${esc(g.name)}" loading="lazy" />` : "";
        giftHtml = `<div class="seat-gift">
          <div class="seat-gift-row">
            ${gImg}
            <div style="flex:1;min-width:0;">
              <div class="seat-gift-name">${esc(shortGiftName(g.name))}</div>
              <div class="seat-gift-meta"><strong>$${val.toFixed(0)}</strong>${stBadge}</div>
            </div>
          </div>
        </div>`;
      }

      return `<div class="seat-card ${cls}" data-card-seat="${idx}" title="Click to inspect ${esc(s.name)}'s valuations for all 8 gifts">
        <div class="seat-head">
          ${avatarHtml(s.name, s.seat)}
          <div style="min-width:0;">
            <div class="seat-name">${esc(s.name)}</div>
            <div class="seat-role in-head">${s.name === `Player ${s.seat}` ? "" : `Seat ${s.seat} · `}${esc(s.role)}</div>
          </div>
        </div>
        ${giftHtml}
      </div>`;
    }

    if (replayLayout === "grid") {
      stageEl.innerHTML = `<div class="seat-grid">${game.seats.map(seatCardHtml).join("")}</div>`;
    } else {
      // 8 seats positioned clockwise on an ellipse around the center wrapped pile (percentages of 1000x610 viewBox)
      const seatPos = [
        { x: 50, y: 12 },   // Seat 1 (top)
        { x: 78, y: 22 },   // Seat 2 (top-right)
        { x: 87, y: 50 },   // Seat 3 (right)
        { x: 78, y: 78 },   // Seat 4 (bottom-right)
        { x: 50, y: 88 },   // Seat 5 (bottom)
        { x: 22, y: 78 },   // Seat 6 (bottom-left)
        { x: 13, y: 50 },   // Seat 7 (left)
        { x: 22, y: 22 },   // Seat 8 (top-left)
      ];

      // Build animated SVG arrow for current turn (from victim -> stealer OR from center -> opener)
      let arrowSvg = `<svg class="circle-arrows-svg" viewBox="0 0 1000 610" preserveAspectRatio="none">
        <defs>
          <marker id="arr-coral" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#c2410c"/>
          </marker>
          <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/>
          </marker>
        </defs>`;

      if (curStep > 0) {
        const ev = events[curStep - 1];
        const toP = seatPos[activeActor];
        const tx = toP.x * 10;
        const ty = toP.y * 6.1;

        if (ev.action === "steal" && activeVictim >= 0) {
          const frP = seatPos[activeVictim];
          const fx = frP.x * 10;
          const fy = frP.y * 6.1;
          // Shorten endpoints slightly so arrow starts/ends cleanly at card edges
          const dx = tx - fx, dy = ty - fy;
          const dist = Math.hypot(dx, dy) || 1;
          const sx = fx + (dx / dist) * 78;
          const sy = fy + (dy / dist) * 52;
          const ex = tx - (dx / dist) * 78;
          const ey = ty - (dy / dist) * 52;
          // Gentle curve bowed slightly toward center
          const mx = (sx + ex) / 2;
          const my = (sy + ey) / 2;
          const cx = mx * 0.8 + 500 * 0.2;
          const cy = my * 0.8 + 305 * 0.2;
          const lbl = ev.round > 8 ? "LAST SWAP" : ev.froze ? "FROZEN 3/3" : `STEAL ${ev.steal_count}/3`;
          arrowSvg += `<path d="M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}" fill="none" stroke="#c2410c" stroke-width="3.2" marker-end="url(#arr-coral)"/>`;
          const lx = 0.25 * sx + 0.5 * cx + 0.25 * ex;
          const ly = 0.25 * sy + 0.5 * cy + 0.25 * ey;
          arrowSvg += `<rect x="${(lx - 44).toFixed(1)}" y="${(ly - 12).toFixed(1)}" width="88" height="22" rx="11" fill="#c2410c"/>`;
          arrowSvg += `<text x="${lx.toFixed(1)}" y="${(ly + 3).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff" font-family="var(--font-mono)">${lbl}</text>`;
        } else if (ev.action === "open") {
          const fx = 500, fy = 305;
          const dx = tx - fx, dy = ty - fy;
          const dist = Math.hypot(dx, dy) || 1;
          const sx = fx + (dx / dist) * 95;
          const sy = fy + (dy / dist) * 56;
          const ex = tx - (dx / dist) * 84;
          const ey = ty - (dy / dist) * 54;
          arrowSvg += `<line x1="${sx.toFixed(1)}" y1="${sy.toFixed(1)}" x2="${ex.toFixed(1)}" y2="${ey.toFixed(1)}" stroke="#0f766e" stroke-width="2.8" stroke-dasharray="6 4" marker-end="url(#arr-teal)"/>`;
        }
      }
      arrowSvg += `</svg>`;

      const boxesHtml = unopenedGids.length
        ? unopenedGids
            .map((gid) => {
              const g = game.gifts[gid];
              const shapeCls = isCueMode ? WRAPPER_SHAPES[gid] || "" : "";
              const tipText = isCueMode && g.cue
                ? `Wrapper cue visible to players: "${g.cue}" (Click to inspect valuations)`
                : `Blind mystery box #${gid} — identical outside (Click to inspect hidden gift valuations)`;
              return `<div class="wrapped-box ${shapeCls}" data-pile-gift="${gid}" title="${esc(tipText)}">
                <span>?</span>
              </div>`;
            })
            .join("")
        : `<div style="font-size:12px;color:var(--teal);font-weight:600;padding:8px 0;">All 8 gifts unwrapped!</div>`;

      const pileSub = isCueMode
        ? `<div style="font-size:10.5px;color:var(--coral);margin-top:6px;">Wrapper cues ON — hover a box to read its shape/smell cue</div>`
        : `<div style="font-size:10.5px;color:var(--ink-muted);margin-top:6px;">Blind identical boxes · click any box to peek in matrix</div>`;

      const nodesHtml = game.seats
        .map(
          (s, idx) =>
            `<div class="circle-seat-node" style="left:${seatPos[idx].x}%;top:${seatPos[idx].y}%;">${seatCardHtml(s, idx)}</div>`
        )
        .join("");

      stageEl.innerHTML = `<div class="circle-stage">
        <div class="circle-ring-guide"></div>
        ${arrowSvg}
        <div class="circle-center-pile">
          <div class="pile-title">Center Pile · ${unopenedGids.length} Wrapped</div>
          <div class="wrapped-boxes">${boxesHtml}</div>
          ${pileSub}
        </div>
        <div class="circle-seats-wrap">${nodesHtml}</div>
      </div>`;
    }

    stageEl.querySelectorAll("[data-card-seat]").forEach((card) => {
      card.addEventListener("click", () => {
        const idx = parseInt(card.dataset.cardSeat, 10);
        replayInspect = replayInspect && replayInspect.type === "seat" && replayInspect.idx === idx ? null : { type: "seat", idx };
        renderReplayFrame();
      });
    });
    stageEl.querySelectorAll("[data-pile-gift]").forEach((box) => {
      box.addEventListener("click", () => {
        const gIdx = parseInt(box.dataset.pileGift, 10);
        replayInspect = replayInspect && replayInspect.type === "gift" && replayInspect.idx === gIdx ? null : { type: "gift", idx: gIdx };
        renderReplayFrame();
      });
    });

    renderValuationMatrix(game, seatGift, giftSteals, activeActor, activeGiftId);
  }

  function stopReplay() {
    if (replayTimer) {
      clearInterval(replayTimer);
      replayTimer = null;
      byId("replay-play").textContent = "Play";
    }
  }

  function initReplay() {
    const packSel = byId("replay-pack-select");
    const sel = byId("replay-select");
    const packs = DATA.transcript_packs || [];

    packSel.innerHTML = packs
      .map((p) => `<option value="${esc(p.id)}">${esc(p.label)}</option>`)
      .join("");

    packSel.addEventListener("change", () => {
      loadPack(packSel.value);
    });

    sel.addEventListener("change", () => {
      stopReplay();
      curGameIdx = parseInt(sel.value, 10);
      curStep = 0;
      replayInspect = null;
      renderReplayFrame();
    });

    byId("replay-random").addEventListener("click", () => {
      stopReplay();
      if (activePackGames.length > 1) {
        let nextIdx = curGameIdx;
        while (nextIdx === curGameIdx) {
          nextIdx = Math.floor(Math.random() * activePackGames.length);
        }
        curGameIdx = nextIdx;
        sel.value = String(curGameIdx);
        curStep = 0;
        replayInspect = null;
        renderReplayFrame();
      }
    });

    byId("replay-clear-inspect").addEventListener("click", () => {
      replayInspect = null;
      renderReplayFrame();
    });

    byId("replay-prev").addEventListener("click", () => {
      stopReplay();
      if (curStep > 0) { curStep--; renderReplayFrame(); }
    });
    byId("replay-next").addEventListener("click", () => {
      stopReplay();
      const max = getActiveGame().events.length;
      if (curStep < max) { curStep++; renderReplayFrame(); }
    });
    byId("replay-reset").addEventListener("click", () => {
      stopReplay();
      curStep = 0;
      renderReplayFrame();
    });
    byId("replay-scrubber").addEventListener("input", (e) => {
      stopReplay();
      curStep = parseInt(e.target.value, 10);
      renderReplayFrame();
    });
    byId("replay-xray").addEventListener("change", renderReplayFrame);

    byId("replay-play").addEventListener("click", () => {
      if (replayTimer) {
        stopReplay();
      } else {
        const max = getActiveGame().events.length;
        if (curStep >= max) curStep = 0;
        byId("replay-play").textContent = "Pause";
        replayTimer = setInterval(() => {
          if (curStep < max) {
            curStep++;
            renderReplayFrame();
          } else {
            stopReplay();
          }
        }, 1600);
      }
    });

    document.querySelectorAll("#replay-layout-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        replayLayout = b.dataset.layout;
        document.querySelectorAll("#replay-layout-seg .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        renderReplayFrame();
      });
    });

    document.querySelectorAll("#replay-submode-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        stopReplay();
        document.querySelectorAll("#replay-submode-seg .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        byId("sub-theater").style.display = b.dataset.sub === "theater" ? "block" : "none";
        byId("sub-play").style.display = b.dataset.sub === "play" ? "block" : "none";
      });
    });

    if (packs.length > 0) {
      loadPack(packs[0].id);
    } else {
      sel.innerHTML = activePackGames.map((t, i) => `<option value="${i}">${esc(t.title)}</option>`).join("");
      renderReplayFrame();
    }
  }

  // ==========================================================
  // TAB 4B: PLAY A 1-MINUTE ROUND YOURSELF
  // ==========================================================
  let playState = null;

  function startInteractiveGame() {
    const humanSeat = parseInt(byId("play-seat-select").value, 10);
    const p1Bonus = byId("play-p1bonus").checked;
    const rng = SIM.mulberry32(Date.now() & 0xffffffff);
    const personas = DATA.pilot.wtp.personas;
    const gifts = DATA.pilot.wtp.gifts;
    const Uorig = DATA.pilot.wtp.U_persona;

    // Shuffle which persona row goes to which seat
    const perm = SIM.shuffle([0, 1, 2, 3, 4, 5, 6, 7], rng);
    const U = perm.map((pid) => Uorig[pid].slice());
    const seatNames = perm.map((pid, s) => (s === humanSeat ? `You (${personas[pid].name})` : personas[pid].name));
    const seatRoles = perm.map((pid) => personas[pid].role);
    const pile = SIM.shuffle([0, 1, 2, 3, 4, 5, 6, 7], rng);

    playState = {
      humanSeat,
      p1Bonus,
      U,
      gifts,
      seatNames,
      seatRoles,
      pile,
      pileIdx: 0,
      owner: new Array(8).fill(-1),
      steals: new Array(8).fill(0),
      stolenR: new Array(8).fill(false),
      round: 0,
      currentSeat: 0,
      inP1Bonus: false,
      done: false,
      log: [],
    };
    advanceBotsUntilHuman();
  }

  function advanceBotsUntilHuman() {
    const st = playState;
    while (!st.done) {
      if (!st.inP1Bonus) {
        if (st.currentSeat === st.humanSeat) {
          renderPlayArena();
          return;
        }
        // Bot plays Casselman mean threshold
        const s = st.currentSeat;
        const stealable = [];
        const opened = [];
        for (let g = 0; g < 8; g++) {
          if (st.owner[g] >= 0) {
            opened.push(g);
            if (st.owner[g] !== s && st.steals[g] < 3 && !st.stolenR[g]) stealable.push(g);
          }
        }
        let didSteal = false;
        if (stealable.length > 0) {
          const meanOpen = opened.reduce((acc, g) => acc + st.U[s][g], 0) / opened.length;
          const bestG = stealable.reduce((a, b) => (st.U[s][b] > st.U[s][a] ? b : a));
          if (st.U[s][bestG] > meanOpen) {
            const victim = st.owner[bestG];
            st.owner[bestG] = s;
            st.steals[bestG] += 1;
            st.stolenR[bestG] = true;
            st.log.push(`R${st.round + 1}: ${st.seatNames[s]} stole ${st.gifts[bestG].name} from ${st.seatNames[victim]} (${st.steals[bestG]}/3${st.steals[bestG] >= 3 ? " FROZEN" : ""})`);
            st.currentSeat = victim;
            didSteal = true;
          }
        }
        if (!didSteal) {
          const g = st.pile[st.pileIdx++];
          st.owner[g] = s;
          st.log.push(`R${st.round + 1}: ${st.seatNames[s]} unwrapped ${st.gifts[g].name}`);
          st.round += 1;
          if (st.round >= 8) {
            if (st.p1Bonus) {
              st.inP1Bonus = true;
              st.stolenR.fill(false);
              st.currentSeat = 0;
            } else {
              st.done = true;
            }
          } else {
            st.stolenR.fill(false);
            st.currentSeat = st.round;
          }
        }
      } else {
        // Player 1 bonus turn
        if (st.humanSeat === 0) {
          renderPlayArena();
          return;
        }
        const p1g = st.owner.indexOf(0);
        let bestG = -1;
        let bestV = st.U[0][p1g];
        for (let g = 0; g < 8; g++) {
          if (st.owner[g] !== 0 && st.steals[g] < 3 && st.U[0][g] > bestV) {
            bestV = st.U[0][g];
            bestG = g;
          }
        }
        if (bestG >= 0) {
          const victim = st.owner[bestG];
          st.owner[bestG] = 0;
          st.owner[p1g] = victim;
          st.steals[bestG] += 1;
          st.log.push(`Last swap: ${st.seatNames[0]} swapped with ${st.seatNames[victim]} for ${st.gifts[bestG].name}!`);
        } else {
          st.log.push(`Last swap: ${st.seatNames[0]} kept ${st.gifts[p1g].name}.`);
        }
        st.done = true;
      }
    }
    renderPlayArena();
  }

  function applyHumanMove(action, gid) {
    const st = playState;
    const s = st.humanSeat;
    if (st.inP1Bonus) {
      const p1g = st.owner.indexOf(0);
      if (action === "steal" && gid !== null) {
        const victim = st.owner[gid];
        st.owner[gid] = 0;
        st.owner[p1g] = victim;
        st.steals[gid] += 1;
        st.log.push(`Last swap: You swapped with ${st.seatNames[victim]} for ${st.gifts[gid].name}!`);
      } else {
        st.log.push(`Last swap: You kept ${st.gifts[p1g].name}.`);
      }
      st.done = true;
      renderPlayArena();
      return;
    }

    if (action === "steal" && gid !== null) {
      const victim = st.owner[gid];
      st.owner[gid] = s;
      st.steals[gid] += 1;
      st.stolenR[gid] = true;
      st.log.push(`R${st.round + 1}: You stole ${st.gifts[gid].name} from ${st.seatNames[victim]} (${st.steals[gid]}/3${st.steals[gid] >= 3 ? " FROZEN" : ""})`);
      st.currentSeat = victim;
    } else {
      const g = st.pile[st.pileIdx++];
      st.owner[g] = s;
      st.log.push(`R${st.round + 1}: You unwrapped ${st.gifts[g].name} (worth $${st.U[s][g]} to you)`);
      st.round += 1;
      if (st.round >= 8) {
        if (st.p1Bonus) {
          st.inP1Bonus = true;
          st.stolenR.fill(false);
          st.currentSeat = 0;
        } else {
          st.done = true;
        }
      } else {
        st.stolenR.fill(false);
        st.currentSeat = st.round;
      }
    }
    advanceBotsUntilHuman();
  }

  // The hint line above the player's choices. It follows Casselman's rule, as the seven bots do:
  // steal when the best gift you can take is worth more to you than the average open gift.
  function playHint(st, s, stealable, opened) {
    const usd = (v) => `$${Number.isInteger(v) ? v : v.toFixed(2)}`;
    const name = st.seatNames[s].replace(/^You \((.+)\)$/, "$1");
    const bestG = stealable.length ? stealable.reduce((a, b) => (st.U[s][b] > st.U[s][a] ? b : a)) : -1;

    if (st.inP1Bonus) {
      const mine = st.owner.indexOf(s);
      const swap = bestG >= 0 && st.U[s][bestG] > st.U[s][mine];
      return (
        `Last swap, ${name} (seat ${s + 1}). You hold the ${st.gifts[mine].name}, worth ${usd(st.U[s][mine])} to you. ` +
        (swap ? `Hint: swap it for the ${st.gifts[bestG].name}, worth ${usd(st.U[s][bestG])} to you.` : "Hint: keep it. No gift you can take is worth more to you.")
      );
    }

    const lead = `Your turn, ${name} (seat ${s + 1}, round ${st.round + 1} of 8). `;
    if (!opened.length) return lead + "No gifts are open yet, so open a wrapped one.";
    const meanOpen = opened.reduce((acc, g) => acc + st.U[s][g], 0) / opened.length;
    if (bestG >= 0 && st.U[s][bestG] > meanOpen) {
      return (
        lead +
        `Hint: steal the ${st.gifts[bestG].name}. It's worth ${usd(st.U[s][bestG])} to you, and the open gifts average ${usd(meanOpen)}.` +
        (st.steals[bestG] === 2 ? " This would be its third steal, so nobody could take it from you." : "")
      );
    }
    if (bestG < 0) return lead + "Hint: open a wrapped gift. You can't steal any of the open gifts right now.";
    if (opened.length === 1) return lead + "Hint: open a wrapped gift. Only one gift is open, so it can't beat the average open gift.";
    return lead + `Hint: open a wrapped gift. The best gift you can steal is worth ${usd(st.U[s][bestG])} to you, which doesn't beat the open gifts' average of ${usd(meanOpen)}.`;
  }

  function renderPlayArena() {
    const st = playState;
    const el = byId("play-arena");
    if (!st) return;

    const s = st.humanSeat;
    const stealable = [];
    const opened = [];
    for (let g = 0; g < 8; g++) {
      if (st.owner[g] >= 0) {
        opened.push(g);
        if (st.owner[g] !== s && st.steals[g] < 3 && (st.inP1Bonus || !st.stolenR[g])) stealable.push(g);
      }
    }

    let html = "";
    if (st.done) {
      const myGift = st.owner.indexOf(s);
      const myVal = st.U[s][myGift];
      const allVals = st.U[s].slice().sort((a, b) => b - a);
      const myRank = allVals.indexOf(myVal) + 1;
      const optMean = SIM.hungarianMaxMean(st.U);
      const gameMean = st.owner.reduce((acc, ownerSeat, g) => acc + st.U[ownerSeat][g], 0) / 8;
      const randMean = st.U.flat().reduce((a, b) => a + b, 0) / 64;
      const surplus = ((gameMean - randMean) / (optMean - randMean)) * 100;

      html += `<div class="callout" style="margin-top:12px;">
        <strong>Game Over!</strong> You walked away with <strong>${esc(st.gifts[myGift].name)}</strong>, worth <strong>$${myVal}</strong> to you
        (Rank <strong>#${myRank}</strong> of 8). Table average: <strong>$${gameMean.toFixed(2)}</strong>, <strong>${surplus.toFixed(1)}%</strong> of the way from random gifts ($${randMean.toFixed(2)}) to the best possible ($${optMean.toFixed(2)}).
      </div>`;
    } else {
      const hasOpened = opened.length > 0;
      const meanOpen = hasOpened ? opened.reduce((acc, g) => acc + st.U[s][g], 0) / opened.length : null;
      const unopenedLeft = 8 - st.pileIdx;
      html += `<div class="callout navy" style="margin-top:12px;">${esc(playHint(st, s, stealable, opened))}</div>`;

      html += `<div class="play-grid">`;
      if (st.inP1Bonus) {
        const myG = st.owner.indexOf(s);
        html += `<button class="gift-action-btn" data-act="keep" data-gid="${myG}">
          <div class="g-title">Keep ${esc(st.gifts[myG].name)}</div>
          <div class="g-meta">Your value: $${st.U[s][myG]} · End game cleanly</div>
        </button>`;
      } else {
        html += `<button class="gift-action-btn" data-act="open" data-gid="">
          <div class="g-title">Unwrap a Mystery Box (${unopenedLeft} remaining)</div>
          <div class="g-meta">${hasOpened ? `Unknown gift · Avg opened value to you: $${meanOpen.toFixed(1)}` : "Unknown gift · No gifts opened yet"}</div>
        </button>`;
      }

      stealable
        .slice()
        .sort((a, b) => st.U[s][b] - st.U[s][a])
        .forEach((g) => {
          const lockTag = st.steals[g] === 2 ? ' <span class="tag frozen">Freezes on steal!</span>' : "";
          html += `<button class="gift-action-btn" data-act="steal" data-gid="${g}">
            <div style="display:flex;align-items:center;gap:10px;">
              <img class="gift-thumb" src="assets/gifts/gift_${g}.webp" alt="${esc(st.gifts[g].name)}" />
              <div>
                <div class="g-title">Steal ${esc(st.gifts[g].name)} ${lockTag}</div>
                <div class="g-meta">Your value: $${st.U[s][g]} · From ${esc(st.seatNames[st.owner[g]])} · Steals: ${st.steals[g]}/3</div>
              </div>
            </div>
          </button>`;
        });
      html += `</div>`;
    }

    // Current table snapshot
    html += `<div class="seat-grid" style="margin-top:16px;">`;
    for (let i = 0; i < 8; i++) {
      const g = st.owner.indexOf(i);
      const isHuman = i === s;
      let gHtml = `<div class="seat-gift empty">No gift yet</div>`;
      if (g >= 0) {
        const lock = st.steals[g] >= 3 ? `<span class="tag frozen">Frozen</span>` : `<span class="tag base">${st.steals[g]}/3</span>`;
        gHtml = `<div class="seat-gift">
          <div class="seat-gift-row">
            <img class="gift-thumb" src="assets/gifts/gift_${g}.webp" alt="${esc(st.gifts[g].name)}" />
            <div style="flex:1;min-width:0;">
              <div class="seat-gift-name">${esc(shortGiftName(st.gifts[g].name))}</div>
              <div class="seat-gift-meta"><span>To you: $${st.U[s][g]}</span>${lock}</div>
            </div>
          </div>
        </div>`;
      }
      html += `<div class="seat-card ${isHuman ? "human-seat" : ""}">
        <div class="seat-head">
          ${avatarHtml(st.seatNames[i], i + 1)}
          <div style="min-width:0;">
            <div class="seat-name">Seat ${i + 1} · ${esc(st.seatNames[i])}</div>
            <div class="seat-role" style="margin-bottom:0;">${esc(st.seatRoles[i])}</div>
          </div>
        </div>
        ${gHtml}
      </div>`;
    }
    html += `</div>`;

    if (st.log.length) {
      html += `<div style="margin-top:10px;font-family:var(--font-mono);font-size:12px;color:var(--ink-secondary);max-height:140px;overflow-y:auto;background:var(--surface-alt);padding:10px 12px;border-radius:6px;border:1px solid var(--border);">
        ${st.log.slice(-8).reverse().map((l) => `<div>${esc(l)}</div>`).join("")}
      </div>`;
    }

    el.innerHTML = html;
    el.querySelectorAll(".gift-action-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const act = btn.dataset.act;
        const gid = btn.dataset.gid === "" ? null : parseInt(btn.dataset.gid, 10);
        applyHumanMove(act, gid);
      });
    });
  }

  function initPlay() {
    if (!hasAll(["play-seat-select", "play-p1bonus", "play-arena"])) return;
    byId("play-start-btn").addEventListener("click", startInteractiveGame);
    startInteractiveGame();
  }

  // ---------- Boot ----------
  initAudit();
  initLab();
  initStudy();
  initReplay();
  initPlay();
  document.querySelectorAll(".table-wrap").forEach(cueSidewaysScroll);
})();
