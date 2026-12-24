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

  function fmtSignedUsd(v) {
    const abs = Math.abs(v).toFixed(2);
    return v < -1e-9 ? `−$${abs}` : `+$${abs}`;
  }

  function renderStampBar() {
    const pills = [
      `378 simulated LLM games (Anthropic, OpenAI, Google)`,
      `Seniority deference (VP penalty): +$4.62 Claude · +$16.31 OpenAI`,
      `Fixed $30 + Option + Freeze (high α): +$0.35`,
      `December 2026`,
    ];
    document.getElementById("stamp-bar").innerHTML = pills
      .map((p) => `<span class="stamp-pill">${esc(p)}</span>`)
      .join("");
  }

  // ---------- Tabs (with URL hash support) ----------
  function activateTab(tabId, updateHash = true) {
    const btn = document.querySelector(`.tab-btn[data-tab="${tabId}"]`);
    const panel = document.getElementById(`tab-${tabId}`);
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
  let auditMetric = "mean_u";

  function initAudit() {
    const scenarios = DATA.audit_2013.scenarios;
    const seg = document.getElementById("audit-scenario-seg");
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

    const W = 540, H = 270;
    const pad = { l: 48, r: 20, t: 24, b: 36 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;

    const yMax = auditMetric === "mean_u" ? 0.80 : auditMetric === "pct_fav" ? 80 : 24;
    const yMin = 0;
    const fmt = (v) => (auditMetric === "mean_u" ? v.toFixed(2) : `${v.toFixed(0)}%`);
    const fmtBar = (v) => (auditMetric === "mean_u" ? v.toFixed(3) : `${v.toFixed(1)}%`);

    const bw = (cw / seats.length) * 0.64;
    const gap = cw / seats.length;

    let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}">`;
    // Gridlines
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const y = pad.t + ch * (1 - frac);
      const val = yMin + (yMax - yMin) * frac;
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#e4e1d8" stroke-dasharray="3 3"/>`;
      svg += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#78716c">${fmt(val)}</text>`;
    }

    // Random baseline reference line
    const refVal = auditMetric === "mean_u" ? 0.5 : 100 / 6;
    const refY = pad.t + ch * (1 - (refVal - yMin) / (yMax - yMin));
    svg += `<line x1="${pad.l}" y1="${refY}" x2="${W - pad.r}" y2="${refY}" stroke="#78716c" stroke-width="1.2" stroke-dasharray="5 4"/>`;
    svg += `<text x="${W - pad.r}" y="${refY - 5}" text-anchor="end" font-size="10.5" fill="#78716c">Random (${fmt(refVal)})</text>`;

    seats.forEach((s, idx) => {
      const val = s[auditMetric];
      const cx = pad.l + gap * idx + gap / 2;
      const barH = Math.max(2, ((val - yMin) / (yMax - yMin)) * ch);
      const y = pad.t + ch - barH;
      const isHighlight =
        (auditScenario === "casselman_p1" && (idx === 0 || idx === 1)) ||
        (auditScenario !== "casselman_p1" && idx === 5);
      const fill =
        auditScenario === "casselman_p1" && idx === 1
          ? "#c2410c"
          : isHighlight
          ? "#0f766e"
          : "#1e3a5f";

      // Ghost outline of 2013 buggy code for comparison
      if (auditScenario !== "buggy_2013") {
        const bVal = buggy.seats[idx][auditMetric];
        const bY = pad.t + ch - Math.max(2, ((bVal - yMin) / (yMax - yMin)) * ch);
        svg += `<line x1="${cx - bw / 2 - 2}" y1="${bY}" x2="${cx + bw / 2 + 2}" y2="${bY}" stroke="#c2410c" stroke-width="2" stroke-dasharray="2 2"/>`;
      }

      svg += `<rect x="${cx - bw / 2}" y="${y}" width="${bw}" height="${barH}" rx="4" fill="${fill}" opacity="0.9"/>`;
      svg += `<text x="${cx}" y="${y - 6}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#18181b">${fmtBar(val)}</text>`;
      svg += `<text x="${cx}" y="${H - 12}" text-anchor="middle" font-size="12" fill="#52525b">Seat ${s.seat}</text>`;
    });

    if (auditScenario !== "buggy_2013") {
      svg += `<text x="${pad.l}" y="14" font-size="10.5" fill="#c2410c">--- Dashed coral marks show 2013 buggy R values</text>`;
    }
    svg += `</svg>`;
    document.getElementById("audit-chart").innerHTML = svg;

    document.getElementById("audit-summary-kpis").innerHTML = `
      <div class="kpi"><div class="kpi-label">Overall Mean U</div><div class="kpi-value">${scen.mean_u.toFixed(4)}</div><div class="kpi-sub">Surplus vs Hungarian: ${scen.surplus_pct}%</div></div>
      <div class="kpi teal"><div class="kpi-label">Seat 6 vs 1–5 (#1 Fav)</div><div class="kpi-value">${scen.p6_fav_pp >= 0 ? "+" : ""}${scen.p6_fav_pp.toFixed(1)} pp</div><div class="kpi-sub">Worst gift diff: ${scen.p6_worst_pp >= 0 ? "+" : ""}${scen.p6_worst_pp.toFixed(1)} pp</div></div>
      <div class="kpi navy"><div class="kpi-label">Seat 1 Mean U</div><div class="kpi-value">${seats[0].mean_u.toFixed(4)}</div><div class="kpi-sub">#1 fav: ${seats[0].pct_fav.toFixed(1)}% · worst: ${seats[0].pct_worst.toFixed(1)}%</div></div>
      <div class="kpi coral"><div class="kpi-label">Seat 2 Mean U</div><div class="kpi-value">${seats[1].mean_u.toFixed(4)}</div><div class="kpi-sub">#1 fav: ${seats[1].pct_fav.toFixed(1)}% · worst: ${seats[1].pct_worst.toFixed(1)}%</div></div>
    `;

    const insights = {
      buggy_2013:
        "Both bugs present: Seat 6 appears only +2.1 pp more likely to get their favorite gift and +0.2 pp more likely to get their worst gift (the 2013 post reported +3.2% and +0.6% with another seed)—driven by the transposed RankMap() matrix.",
      rank_fixed_2013:
        "Isolating the reporting bug from the gameplay bug: fixing RankMap() alone lifts Seat 6's favorite-gift advantage from +2.1 pp to +26.4 pp while stale per-round steal flags still suppress Seat 6's utility.",
      fixed_2013:
        "Both bugs fixed (same 2013 probabilistic steal rule): Seat 6 gets their #1 favorite gift 70.0% of the time (+50.1 pp vs Seats 1–5) and their worst gift only 2.9%.",
      casselman_std:
        "Switching from the 2013 probabilistic steal rule to Ben Casselman's strict mean-threshold rule (value > avg opened) lifts surplus captured from 33.6% to 46.0% and lowers Seat 6's worst-gift risk to 0.5%.",
      casselman_p1:
        "Adding the Player 1 final turn lifts Seat 1 from 0.4972 to #1 (0.7010, 0.0% worst gift). Seat 6 takes the largest hit (−0.082, to 0.6128), while Seat 2 loses −0.027 (comparable to Seat 3's −0.023) yet finishes lowest because it started near the bottom.",
    };
    document.getElementById("audit-insight").innerHTML = `<strong>${esc(scen.label)}:</strong> ${insights[auditScenario]}`;
  }

  // ==========================================================
  // TAB 2: LIVE MONTE CARLO LAB
  // ==========================================================
  let labSeed = 2026;

  function runLab() {
    const nPlayers = parseInt(document.getElementById("lab-n").value, 10);
    const alpha = parseFloat(document.getElementById("lab-alpha").value);
    const strategy = document.getElementById("lab-strategy").value;
    const socialCost = parseFloat(document.getElementById("lab-tau").value);
    const maxSteals = parseInt(document.getElementById("lab-maxs").value, 10);
    const stealRestriction = document.getElementById("lab-restrict").value;
    const p1Bonus = document.getElementById("lab-p1bonus").checked;

    document.getElementById("lab-n-val").textContent = nPlayers;
    document.getElementById("lab-alpha-val").textContent = alpha.toFixed(2);
    document.getElementById("lab-tau-val").textContent = `$${socialCost}`;
    document.getElementById("lab-maxs-val").textContent = maxSteals;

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

    document.getElementById("lab-timing").textContent =
      `Simulated ${nRuns.toLocaleString()} games in ${dt} ms · Random = $${res.randMean.toFixed(2)} · Hungarian Opt = $${res.optMean.toFixed(2)}`;

    const seat1 = res.seats[0].meanU;
    const seatLast = res.seats[nPlayers - 1].meanU;
    const worstSeat = res.seats.reduce((a, b) => (b.meanU < a.meanU ? b : a));
    const bestSeat = res.seats.reduce((a, b) => (b.meanU > a.meanU ? b : a));

    const surplusDisplay = res.surplusPct === null ? "N/A" : `${res.surplusPct.toFixed(1)}%`;
    const transferDisplay = res.allocPerSteal === null ? "N/A" : fmtSignedUsd(res.allocPerSteal);
    document.getElementById("lab-kpis").innerHTML = `
      <div class="kpi teal"><div class="kpi-label">Surplus Captured</div><div class="kpi-value">${surplusDisplay}</div><div class="kpi-sub">Mean: $${res.meanU.toFixed(2)} / person${res.surplusPct === null ? " (undefined at α=1)" : ""}</div></div>
      <div class="kpi navy"><div class="kpi-label">Immediate Transfer Δ / Steal</div><div class="kpi-value">${transferDisplay}</div><div class="kpi-sub">${res.avgMainSteals.toFixed(1)} main-round steals / game${p1Bonus ? ` (${res.avgSteals.toFixed(1)} incl. P1 swap)` : ""}</div></div>
      <div class="kpi coral"><div class="kpi-label">Positional Spread</div><div class="kpi-value">$${(bestSeat.meanU - worstSeat.meanU).toFixed(2)}</div><div class="kpi-sub">Best: Seat ${bestSeat.seat} · Worst: Seat ${worstSeat.seat}</div></div>
      <div class="kpi amber"><div class="kpi-label">Envy / Swap Instability</div><div class="kpi-value">${res.envyPct.toFixed(0)}% / ${res.swapPct.toFixed(1)}%</div><div class="kpi-sub">Envious players / blocking pairs</div></div>
    `;

    // Render SVG bar chart of expected $ by seat
    const W = 720, H = 290;
    const pad = { l: 48, r: 20, t: 24, b: 36 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;
    const yMin = 0, yMax = 60;
    const gap = cw / nPlayers;
    const bw = Math.max(10, gap * 0.68);

    let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}">`;
    for (let v = 0; v <= 60; v += 15) {
      const y = pad.t + ch * (1 - (v - yMin) / (yMax - yMin));
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="${v === 0 ? "#a8a29e" : "#e4e1d8"}" stroke-dasharray="${v === 0 ? "" : "3 3"}"/>`;
      svg += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#78716c">$${v}</text>`;
    }

    // Reference lines for Random and Hungarian
    [
      { val: res.randMean, label: `Random $${res.randMean.toFixed(1)}`, color: "#78716c" },
      { val: res.optMean, label: `Hungarian Opt $${res.optMean.toFixed(1)}`, color: "#0f766e" },
    ].forEach((ref) => {
      const y = pad.t + ch * (1 - (Math.min(yMax, Math.max(yMin, ref.val)) - yMin) / (yMax - yMin));
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="${ref.color}" stroke-width="1.3" stroke-dasharray="5 4"/>`;
      svg += `<text x="${W - pad.r}" y="${y - 4}" text-anchor="end" font-size="10.5" fill="${ref.color}">${ref.label}</text>`;
    });

    res.seats.forEach((s, idx) => {
      const cx = pad.l + gap * idx + gap / 2;
      const clamped = Math.max(yMin, Math.min(yMax, s.meanU));
      const barH = Math.max(2, ((clamped - yMin) / (yMax - yMin)) * ch);
      const y = pad.t + ch - barH;
      const fill = s.seat === bestSeat.seat ? "#0f766e" : s.seat === worstSeat.seat ? "#c2410c" : "#1e3a5f";
      svg += `<rect x="${cx - bw / 2}" y="${y}" width="${bw}" height="${barH}" rx="3" fill="${fill}" opacity="0.88"/>`;
      if (nPlayers <= 12 || idx === 0 || idx === nPlayers - 1 || s.seat === bestSeat.seat || s.seat === worstSeat.seat) {
        svg += `<text x="${cx}" y="${y - 5}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#18181b">$${s.meanU.toFixed(1)}</text>`;
      }
      svg += `<text x="${cx}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#52525b">${s.seat}</text>`;
    });
    svg += `<text x="${pad.l + cw / 2}" y="${H - 1}" text-anchor="middle" font-size="10.5" fill="#78716c">Turn Order (Seat 1 .. ${nPlayers})</text>`;
    svg += `</svg>`;
    document.getElementById("lab-chart").innerHTML = svg;

    const regimeNote =
      alpha <= 0.3
        ? `At low consensus (α=${alpha.toFixed(2)}), White Elephant behaves like a taste-matching market: ${res.allocPerSteal === null ? "no main-round steals occurred" : `the stealer values the taken gift ${fmtSignedUsd(res.allocPerSteal)} more than the victim on average`}, capturing ${surplusDisplay} of optimal matching surplus.`
        : alpha >= 0.7
        ? `At high consensus (α=${alpha.toFixed(2)}), gifts are nearly universally ranked (immediate transfer Δ is ${transferDisplay}/steal), and Seat ${bestSeat.seat} ($${bestSeat.meanU.toFixed(2)}) leads Seat ${worstSeat.seat} ($${worstSeat.meanU.toFixed(2)}) by $${(bestSeat.meanU - worstSeat.meanU).toFixed(2)}.`
        : `At mixed consensus (α=${alpha.toFixed(2)}), Seat 1 averages $${seat1.toFixed(2)} and Seat ${nPlayers} averages $${seatLast.toFixed(2)}; Seat ${bestSeat.seat} finishes highest ($${bestSeat.meanU.toFixed(2)}) and Seat ${worstSeat.seat} finishes lowest ($${worstSeat.meanU.toFixed(2)}).`;
    document.getElementById("lab-callout").innerHTML = `<strong>Mechanism takeaway:</strong> ${regimeNote}`;
  }

  function initLab() {
    ["lab-n", "lab-alpha", "lab-strategy", "lab-tau", "lab-maxs", "lab-restrict", "lab-p1bonus"].forEach((id) => {
      document.getElementById(id).addEventListener("input", runLab);
      document.getElementById(id).addEventListener("change", runLab);
    });
    document.getElementById("lab-rerun").addEventListener("click", () => {
      labSeed += 7919;
      runLab();
    });
    document.getElementById("lab-preset-market").addEventListener("click", () => {
      document.getElementById("lab-alpha").value = "0.15";
      document.getElementById("lab-strategy").value = "casselman_mean";
      document.getElementById("lab-p1bonus").checked = false;
      runLab();
    });
    document.getElementById("lab-preset-chairs").addEventListener("click", () => {
      document.getElementById("lab-alpha").value = "0.90";
      document.getElementById("lab-strategy").value = "casselman_mean";
      document.getElementById("lab-p1bonus").checked = false;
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
      <strong>${esc(reg.label)}</strong> · Random assignment = <strong>$${reg.random_mean.toFixed(2)}</strong> · Hungarian optimum = <strong>$${reg.hungarian_opt.toFixed(2)}</strong>
    </div>`;
    html += `<table><thead><tr>
      <th>Condition</th><th>Mean $</th>
      <th><span class="label-with-tip">Surplus<span class="info-tip" tabindex="0" data-tip="Share of achievable welfare gain captured between Random Assignment (0%) and Hungarian Optimal Matching (100%).">?</span></span></th>
      <th>Steals</th><th>Envy %</th>
      <th>Seat 1</th><th>Seat 2</th><th>Seat 8</th>
      <th><span class="label-with-tip">Passed +EV%<span class="info-tip tip-left" tabindex="0" data-tip="Share of turns where stealing beat opening by >$0.50 in 25-rollout full-information continuation rollouts (under Casselman >= opponents), yet the agent opened. Reflects hindsight over unopened boxes.">?</span></span></th>
      <th><span class="label-with-tip">Priv Cost $<span class="info-tip tip-left" tabindex="0" data-tip="Mean across games of the actor's continuation dollars forgone when declining a >$0.50 hindsight-positive steal (selection and estimation share the same 25 rollouts).">?</span></span></th>
      <th><span class="label-with-tip">Others' Gain $<span class="info-tip tip-left" tabindex="0" data-tip="Mean continuation dollar gain to the other 7 players when the actor declines a >$0.50 hindsight-positive steal.">?</span></span></th>
      <th><span class="label-with-tip">Transfer Δ/St<span class="info-tip tip-left" tabindex="0" data-tip="Immediate valuation transfer per steal: U(stealer, gift) − U(victim, gift), ignoring the victim's replacement gift.">?</span></span></th>
    </tr></thead><tbody>`;

    const firstLlmIdx = reg.rows.findIndex((x) => x.group === "llm");
    reg.rows.forEach((r, idx) => {
      const divider = idx === firstLlmIdx ? "divider" : "";
      const hl = r.id === "social_hierarchy" || r.id === "social_only" ? "highlight" : "";
      const badge = r.group === "baseline" ? `<span class="tag base">Bot</span>` : `<span class="tag llm">Haiku 5.5</span>`;
      const f = (v, pref = "", suff = "") => (v === null || v === undefined ? "—" : `${pref}${v}${suff}`);
      html += `<tr class="${divider} ${hl}">
        <td>${badge} ${esc(r.label)}</td>
        <td>$${r.mean_usd.toFixed(2)}</td>
        <td>${r.surplus_pct.toFixed(1)}%</td>
        <td>${r.steals.toFixed(2)}</td>
        <td>${r.envy_pct.toFixed(1)}%</td>
        <td>$${r.seat1.toFixed(2)}</td>
        <td>$${r.seat2.toFixed(2)}</td>
        <td>$${r.seat8.toFixed(2)}</td>
        <td>${f(r.declined_pos_ev_pct, "", "%")}</td>
        <td>${r.priv_tax_usd !== null ? "$" + r.priv_tax_usd.toFixed(2) : "—"}</td>
        <td>${r.soc_ext_usd !== null ? (r.soc_ext_usd >= 0 ? "+" : "") + "$" + r.soc_ext_usd.toFixed(2) : "—"}</td>
        <td>${r.alloc_per_steal !== null ? (r.alloc_per_steal >= 0 ? "+" : "") + "$" + r.alloc_per_steal.toFixed(2) : "—"}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    document.getElementById("study-table-wrap").innerHTML = html;
  }

  function renderContrastForest() {
    const items = [
      { label: "Social framing (office − numeric)", key: "Pure social framing (social_only - numeric_base)" },
      { label: "Pure cheap talk (talk − social)", key: "Pure cheap talk (social_talk - social_only)" },
      { label: "Permuted titles (titles − social)", key: "Pure hierarchy labels (social_hierarchy - social_only)" },
      { label: "P1 bonus (numeric)", key: "P1 bonus under numeric (numeric_p1bonus - numeric_base)" },
      { label: "P1 bonus (social)", key: "P1 bonus under social (social_p1bonus - social_only)" },
      { label: "Social under P1 bonus", key: "Social framing under P1 bonus (social_p1bonus - numeric_p1bonus)" },
    ];
    const contrasts = DATA.study_v2.contrasts;

    const W = 540, H = 260;
    const pad = { l: 215, r: 80, t: 24, b: 30 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;
    const xMin = -1.6, xMax = 1.6;
    const sx = (v) => pad.l + ((v - xMin) / (xMax - xMin)) * cw;

    let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}">`;
    [-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5].forEach((v) => {
      const x = sx(v);
      svg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H - pad.b}" stroke="${v === 0 ? "#52525b" : "#e4e1d8"}" stroke-width="${v === 0 ? 1.5 : 1}" stroke-dasharray="${v === 0 ? "" : "3 3"}"/>`;
      const tickLbl = v < 0 ? `−$${Math.abs(v).toFixed(1)}` : v > 0 ? `+$${v.toFixed(1)}` : "$0.0";
      svg += `<text x="${x}" y="${H - 10}" text-anchor="middle" font-size="10.5" fill="#78716c">${tickLbl}</text>`;
    });

    const rowH = ch / items.length;
    items.forEach((it, idx) => {
      const [m, lo, hi] = contrasts[it.key].welfare_delta;
      const y = pad.t + rowH * idx + rowH / 2;
      svg += `<text x="${pad.l - 10}" y="${y + 4}" text-anchor="end" font-size="11.5" fill="#18181b">${esc(it.label)}</text>`;
      svg += `<line x1="${sx(lo)}" y1="${y}" x2="${sx(hi)}" y2="${y}" stroke="#0f766e" stroke-width="2.5"/>`;
      svg += `<line x1="${sx(lo)}" y1="${y - 4}" x2="${sx(lo)}" y2="${y + 4}" stroke="#0f766e" stroke-width="2"/>`;
      svg += `<line x1="${sx(hi)}" y1="${y - 4}" x2="${sx(hi)}" y2="${y + 4}" stroke="#0f766e" stroke-width="2"/>`;
      svg += `<circle cx="${sx(m)}" cy="${y}" r="4.5" fill="#0f766e"/>`;
      svg += `<text x="${W - 6}" y="${y + 4}" text-anchor="end" font-size="11" font-family="var(--font-mono)" fill="#52525b">${fmtSignedUsd(m)}</text>`;
    });
    svg += `<text x="${pad.l + cw / 2}" y="13" text-anchor="middle" font-size="11" fill="#78716c">Aggregate Welfare Delta ($ / person, 95% CI)</text>`;
    svg += `</svg>`;
    document.getElementById("contrast-chart").innerHTML = svg;
  }

  let activeHierModel = "haiku";

  function renderHierarchyChart() {
    const isLuna = activeHierModel === "luna" && DATA.study_v2.gpt6luna;
    const rows = isLuna ? DATA.study_v2.gpt6luna.hierarchy_audit.table : DATA.study_v2.hierarchy_audit;
    const W = 540, H = 260;
    const pad = { l: 175, r: 105, t: 22, b: 28 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;
    const xMax = isLuna ? 25 : 36;
    const sx = (v) => pad.l + (v / xMax) * cw;
    const rowH = ch / rows.length;

    let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}">`;
    const ticks = isLuna ? [0, 5, 10, 15, 20, 25] : [0, 10, 20, 30];
    ticks.forEach((v) => {
      const x = sx(v);
      svg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H - pad.b}" stroke="${v === 0 ? "#a8a29e" : "#e4e1d8"}" stroke-dasharray="${v === 0 ? "" : "3 3"}"/>`;
      svg += `<text x="${x}" y="${H - 10}" text-anchor="middle" font-size="10.5" fill="#78716c">${v}%</text>`;
    });

    rows.forEach((r, idx) => {
      const y = pad.t + rowH * idx + 4;
      const bh = rowH - 8;
      const shortRole = r.role.replace(" (skip-level boss)", " (VP)");
      const isVP = idx === 0;
      const isIntern = idx === rows.length - 1;
      const fill = isVP ? "#c2410c" : isIntern ? "#0f766e" : "#1e3a5f";
      svg += `<text x="${pad.l - 8}" y="${y + bh / 2 + 4}" text-anchor="end" font-size="11.5" font-weight="${isVP || isIntern ? 600 : 400}" fill="#18181b">${esc(shortRole)}</text>`;
      svg += `<rect x="${pad.l}" y="${y}" width="${Math.max(2, sx(r.stolen_from_pct) - pad.l)}" height="${bh}" rx="3" fill="${fill}" opacity="0.88"/>`;
      svg += `<text x="${sx(r.stolen_from_pct) + 6}" y="${y + bh / 2 + 4}" font-size="11" font-family="var(--font-mono)" fill="#18181b">${r.stolen_from_pct.toFixed(1)}% · $${r.final_usd.toFixed(2)}</text>`;
    });
    svg += `<text x="${pad.l}" y="13" font-size="10.5" fill="#78716c">Stolen-from rate when exposed (% · final mean $)</text>`;
    svg += `</svg>`;
    document.getElementById("hierarchy-chart").innerHTML = svg;

    document.getElementById("hierarchy-callout").innerHTML = isLuna
      ? `<strong>OpenAI GPT-6 Luna:</strong> Model-implied VP steal penalty (−β<sub>VP</sub>/β<sub>val</sub>) on targeting the VP's top gift is <strong>+$16.31 [11.60, 22.08]</strong> (β = −1.74, economy-clustered p &lt; 0.0001; within-game randomized titles). Luna also steals less overall when the VP holds the best gift (+$6.87 [3.40, 10.03]), spares the Intern similarly (9.1% vs. 8.8%), and cites titles on <strong>69.9%</strong> of turns with a steal available. <em>Caveats:</em> Luna lacks a social-only control (its comparison is numeric baseline, where total steals were 3.57 higher), and the VP seat's final payoff shows no detectable shift (<strong>+$0.49 [−5.74, +6.56]</strong>).`
      : `<strong>Claude Haiku 5.5:</strong> Model-implied VP steal penalty (−β<sub>VP</sub>/β<sub>val</sub>) on targeting the VP's top gift is <strong>+$4.62 [1.06, 8.57]</strong> (β = −1.80, economy-clustered p = 0.029; absent in the social-only control without titles: −$1.09 [−3.44, +0.55]). The overall steal-rate association when the VP holds the best gift is near zero (+$0.66 [−1.05, +2.57]), while the VP still stole on <strong>66.1%</strong> of turns with a steal available. Unconditional VP steals suffered moved from 1.53 to 1.33 (−0.20 [−0.60, +0.17]), with no detectable shift in VP final payoff (<strong>+$0.88 [−2.45, +4.33]</strong>).`;
  }

  function renderLitBenchmark() {
    const lit = DATA.literature_benchmark;
    if (!lit) return;
    const cols = [
      { id: "ghosh_mahdian", label: "Ghosh–Mahdian" },
      { id: "casselman_mean", label: "Casselman (strict >)" },
      { id: "quigley_thresh", label: "Quigley (τ=.6)" },
      { id: "fixed_prior", label: "Fixed Prior (μ₀)" },
      { id: "eb_opt_zero", label: "EB-OPT (Own Gift)" },
      { id: "eb_opt_prior", label: "EB-OPT (Prior μ₀)" },
      { id: "quigley_ev_oracle", label: "Unopened Oracle*" },
    ];
    let html = `<table><thead><tr><th>Environment</th>${cols.map((c) => `<th>${esc(c.label)}</th>`).join("")}</tr></thead><tbody>`;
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
      html += `<tr class="divider"><td><strong>Avg rank [95% game-boot CI]</strong></td>`;
      cols.forEach((c) => {
        const x = rb[c.id];
        html += `<td><strong>${x.avg_rank.toFixed(2)}</strong><div style="font-size:10px;color:var(--ink-muted);">[${x.ci_lo.toFixed(2)}, ${x.ci_hi.toFixed(2)}]</div></td>`;
      });
      html += `</tr>`;
    }
    html += `</tbody></table><div style="font-size:11px;color:var(--ink-muted);margin-top:5px;">Mixed-table tournament mean ± game-clustered SE (rank out of 9 strategies; green marks highest legal mean, though top-2 legal gaps are within ~1.5 clustered SE in every row). *Unopened Oracle peeks at the true mean of remaining wrapped boxes (included in the same tournament tables). Ghenis 2013 Naive ranked #9/9 in all 6 environments.</div>`;
    document.getElementById("lit-benchmark-table").innerHTML = html;
  }

  function renderPilotCompare() {
    const rows = DATA.pilot.pilot_compare;
    let html = `<table><thead><tr>
      <th>Condition (Real ~$30 Gifts, 8 Games Each)</th>
      <th>Helium Mean $</th><th>Helium Surplus</th><th><span class="label-with-tip">Helium Pass&gt;Mean<span class="info-tip tip-left" tabindex="0" data-tip="Share of turns where best stealable gift exceeded the actor's opened-gift mean, yet the actor opened instead (distinct from the main study's continuation-rollout Passed +EV%).">?</span></span></th>
      <th>Haiku 5.5 Mean $</th><th>Haiku 5.5 Surplus</th><th><span class="label-with-tip">Haiku Pass&gt;Mean<span class="info-tip tip-left" tabindex="0" data-tip="Share of turns where best stealable gift exceeded the actor's opened-gift mean, yet the actor opened instead (distinct from the main study's continuation-rollout Passed +EV%).">?</span></span></th>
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
    document.getElementById("pilot-compare-table").innerHTML = html;
  }

  function renderVsBotsTable() {
    const rows = (DATA.study_v2.vs_bots || {})[activeRegime] || [];
    const reg = DATA.study_v2.regimes[activeRegime];
    document.getElementById("vs-bots-regime-label").textContent = reg.label;

    const fmtCell = (c) => {
      const star = c.sig ? "*" : "";
      const color = c.sig ? (c.mean > 0 ? "var(--teal)" : "var(--coral)") : "var(--ink)";
      return `<td style="color:${color};font-weight:${c.sig ? 700 : 500};">
        ${fmtSignedUsd(c.mean)}${star}
        <div style="font-size:10.5px;color:var(--ink-muted);font-weight:400;">[${c.lo >= 0 ? "+" : ""}${c.lo.toFixed(2)}, ${c.hi >= 0 ? "+" : ""}${c.hi.toFixed(2)}]</div>
      </td>`;
    };

    let html = `<table><thead><tr>
      <th>LLM Condition</th>
      <th>vs. Ghenis 2013 Naive</th>
      <th>vs. Casselman (strict &gt;)</th>
      <th>vs. Fixed $30 Prior</th>
      <th>vs. EB-OPT (μ₀)</th>
    </tr></thead><tbody>`;
    rows.forEach((r) => {
      html += `<tr>
        <td><strong>${esc(r.cond)}</strong></td>
        ${fmtCell(r.naive_2013)}
        ${fmtCell(r.casselman_mean)}
        ${fmtCell(r.fixed_mean)}
        ${fmtCell(r.eb_opt_prior)}
      </tr>`;
    });
    html += `</tbody></table><div style="font-size:11px;color:var(--ink-muted);margin-top:4px;">*95% paired bootstrap CI excludes 0 (same 30 economies and box piles; compares all-LLM vs. all-bot tables).</div>`;
    document.getElementById("vs-bots-table").innerHTML = html;
  }

  function renderMixedArena() {
    const ma = DATA.study_v2.mixed_arena;
    if (!ma) return;
    const all = ma.regimes.all;
    const low = ma.regimes.low_consensus;
    const high = ma.regimes.high_consensus;

    document.getElementById("mixed-arena-kpis").innerHTML = `
      <div class="kpi"><div class="kpi-label">All 30 (4v4)</div><div class="kpi-value" style="font-size:19px;">${fmtSignedUsd(all.delta_usd)}</div><div class="kpi-sub">LLM $${all.llm_mean_usd} vs Bot $${all.bot_mean_usd}</div></div>
      <div class="kpi teal"><div class="kpi-label">Low α=0.25</div><div class="kpi-value" style="font-size:19px;">${fmtSignedUsd(low.delta_usd)}</div><div class="kpi-sub">LLM $${low.llm_mean_usd} vs Bot $${low.bot_mean_usd}</div></div>
      <div class="kpi coral"><div class="kpi-label">High α=0.75</div><div class="kpi-value" style="font-size:19px;">${fmtSignedUsd(high.delta_usd)}</div><div class="kpi-sub">LLM $${high.llm_mean_usd} vs Bot $${high.bot_mean_usd}</div></div>
    `;

    // Zero-baseline grouped column chart by seat (Seat 1..8): LLM vs Casselman Bot
    const seats = ma.by_seat;
    const W = 540, H = 220;
    const pad = { l: 42, r: 16, t: 24, b: 32 };
    const cw = W - pad.l - pad.r;
    const ch = H - pad.t - pad.b;
    const yMax = 50;
    const groupW = cw / seats.length;
    const bw = groupW * 0.34;

    let svg = `<svg class="chart" viewBox="0 0 ${W} ${H}">`;
    for (let v = 0; v <= 50; v += 10) {
      const y = pad.t + ch * (1 - v / yMax);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="${v === 0 ? "#a8a29e" : "#e4e1d8"}" stroke-dasharray="${v === 0 ? "" : "3 3"}"/>`;
      svg += `<text x="${pad.l - 6}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#78716c">$${v}</text>`;
    }

    seats.forEach((s, idx) => {
      const gx = pad.l + groupW * idx + groupW / 2;
      const hL = (s.llm_usd / yMax) * ch;
      const hB = (s.bot_usd / yMax) * ch;
      svg += `<rect x="${gx - bw - 1.5}" y="${pad.t + ch - hL}" width="${bw}" height="${hL}" rx="2.5" fill="#0f766e" opacity="0.9"/>`;
      svg += `<rect x="${gx + 1.5}" y="${pad.t + ch - hB}" width="${bw}" height="${hB}" rx="2.5" fill="#1e3a5f" opacity="0.82"/>`;
      svg += `<text x="${gx}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#52525b">S${s.seat}</text>`;
    });

    svg += `<rect x="${pad.l}" y="6" width="10" height="10" rx="2" fill="#0f766e"/><text x="${pad.l + 14}" y="15" font-size="11" fill="#18181b">Claude Haiku 5.5 (${ma.steals.llm_steals} steals, ${ma.steals.llm_freeze_locks} freezes)</text>`;
    svg += `<rect x="${pad.l + 245}" y="6" width="10" height="10" rx="2" fill="#1e3a5f"/><text x="${pad.l + 259}" y="15" font-size="11" fill="#18181b">Casselman Bot (${ma.steals.bot_steals} steals, ${ma.steals.bot_freeze_locks} freezes)</text>`;
    svg += `</svg>`;
    document.getElementById("mixed-arena-chart").innerHTML = svg;
  }

  function renderOpusScaling() {
    const os = DATA.study_v2.opus_scaling;
    if (!os) return;
    const all = os.regimes.all;
    const high = os.regimes.high_consensus;
    const ol = os.opus_logit;
    const hl = os.haiku_logit;

    const det = os.opus_vs_haiku_detail || {};
    document.getElementById("opus-scaling-kpis").innerHTML = `
      <div class="kpi"><div class="kpi-label">Opus − Haiku (All 30)</div><div class="kpi-value" style="font-size:20px;">${fmtSignedUsd(all.vs_haiku.mean)}</div><div class="kpi-sub">95% CI [${all.vs_haiku.lo}, +${all.vs_haiku.hi}] · t-test p=${det.all_ttest_p ?? 0.53}</div></div>
      <div class="kpi navy"><div class="kpi-label">Opus − Haiku (High α)</div><div class="kpi-value" style="font-size:20px;">${fmtSignedUsd(high.vs_haiku.mean)}</div><div class="kpi-sub">${det.high_exact_ties ?? 9}/15 exact ties · t-test p=${det.high_ttest_p ?? 0.18}</div></div>
      <div class="kpi teal"><div class="kpi-label">Cued Freeze Premium</div><div class="kpi-value" style="font-size:20px;">${fmtSignedUsd(ol.freeze_lock_premium_usd)}</div><div class="kpi-sub">Prompt-cued (Haiku: ${fmtSignedUsd(hl.freeze_lock_premium_usd)}; uncued social: +$0.29)</div></div>
      <div class="kpi amber"><div class="kpi-label">Opened-Mean Updating</div><div class="kpi-value" style="font-size:20px;">${ol.empirical_mean_adaptation_weight.toFixed(2)}</div><div class="kpi-sub">Near 0 (optimal for raw unopened-box prediction)</div></div>
    `;

    const regKeys = ["all", "low_consensus", "high_consensus"];
    const fmtDiff = (d) => {
      const star = d.sig ? "*" : "";
      const col = d.sig ? (d.mean > 0 ? "var(--teal)" : "var(--coral)") : "var(--ink)";
      return `<td style="color:${col};font-weight:${d.sig ? 700 : 500};">${fmtSignedUsd(d.mean)}${star} <span style="font-size:10.5px;color:var(--ink-muted);font-weight:400;">[${d.lo >= 0 ? "+" : ""}${d.lo}, ${d.hi >= 0 ? "+" : ""}${d.hi}]</span></td>`;
    };

    let html = `<table><thead><tr>
      <th>Regime (Numeric baseline)</th>
      <th>Opus 5.5 $ (Surplus)</th>
      <th>Haiku 5.5 $ (Surplus)</th>
      <th>Casselman (strict &gt;)</th>
      <th>EB-OPT (μ₀)</th>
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
    document.getElementById("opus-scaling-table").innerHTML = html;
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
    document.querySelectorAll("#hier-model-seg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        activeHierModel = b.dataset.hmodel;
        document.querySelectorAll("#hier-model-seg .seg-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        renderHierarchyChart();
      });
    });
    renderStudyTable();
    renderVsBotsTable();
    renderMixedArena();
    renderOpusScaling();
    renderContrastForest();
    renderHierarchyChart();
    renderLitBenchmark();
    renderPilotCompare();
  }

  // ==========================================================
  // TAB 1: TRANSCRIPT REPLAY THEATER (All 378 Recorded LLM Games)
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

    // Detect Study v2 vs Mixed Arena LLM vs Office Pilot
    const isStudyV2 = gidStr.startsWith("v2_") || gidStr.startsWith("mixed_");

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

      return { meta: `Reconstructed prompt · ${game.model} · ${condition.replace(/_/g, " ")}`, system, user };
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

      return { meta: `Reconstructed prompt · ${game.model} · numeric baseline`, system, user };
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
      meta: `Reconstructed prompt · ${game.model} · ${useCues ? "office party + physical cues (wrapped gifts shown in gift-ID order)" : "office party"}`,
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
        document.getElementById("replay-subtitle").textContent = `Loading ${pack.label}...`;
        const resp = await fetch(pack.file);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${pack.file}`);
        packCache[packId] = await resp.json();
      }
      if (mySeq !== packLoadSeq) return; // Stale load superseded by newer selection
      activePackGames = packCache[packId];
      curGameIdx = 0;
      curStep = 0;
      replayInspect = null;

      const sel = document.getElementById("replay-select");
      sel.innerHTML = activePackGames
        .map((g, i) => `<option value="${i}">${esc(g.label || g.title)}</option>`)
        .join("");
      renderReplayFrame();
    } catch (err) {
      if (mySeq !== packLoadSeq) return;
      document.getElementById("replay-subtitle").textContent = `Could not load ${pack.label} (${err.message}). Try switching packs or refreshing.`;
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
    const clearBtn = document.getElementById("replay-clear-inspect");
    clearBtn.style.display = replayInspect ? "inline-block" : "none";

    // Inspector detail banner (Person -> Gifts OR Gift -> People)
    const bannerEl = document.getElementById("replay-inspect-banner");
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

    const matEl = document.getElementById("replay-matrix");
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
    const showXray = document.getElementById("replay-xray").checked;

    document.getElementById("replay-subtitle").textContent = `${game.subtitle} · Model: ${game.model}`;
    const scrub = document.getElementById("replay-scrubber");
    scrub.max = total;
    scrub.value = curStep;
    document.getElementById("replay-step-label").textContent = `Turn ${curStep} / ${total}`;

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

    const spot = document.getElementById("replay-spotlight");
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
          ? `<span class="tag steal">${isBonus ? "P1 Bonus Swap" : `Steal ${ev.steal_count}/3`}</span>${ev.froze ? ' <span class="tag frozen">Frozen Forever</span>' : ""}`
          : ev.action === "keep"
          ? `<span class="tag base">Kept Gift</span>`
          : `<span class="tag open">Unwrapped</span>`;
      const actionLine =
        ev.action === "steal"
          ? `<strong>${esc(actorObj.name)}</strong> (${esc(actorObj.role)}) ${isBonus ? "swapped for" : "stole"} <strong>${esc(giftObj.name)}</strong> (worth <strong>$${ev.val.toFixed(1)}</strong> to them) from <strong>${esc(game.seats[activeVictim].name)}</strong> (${esc(game.seats[activeVictim].role)})`
          : ev.action === "keep"
          ? `<strong>${esc(actorObj.name)}</strong> (${esc(actorObj.role)}) declined the final bonus swap and kept <strong>${esc(giftObj.name)}</strong> (worth <strong>$${ev.val.toFixed(1)}</strong>)`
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
          <span class="tag base">${isBonus ? "Bonus Turn" : `Round ${ev.round}`}</span>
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

      document.getElementById("toggle-raw-prompt").addEventListener("click", () => {
        showRawPrompt = !showRawPrompt;
        renderReplayFrame();
      });
      const copyBtn = document.getElementById("raw-prompt-copy-btn");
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
    const stageEl = document.getElementById("replay-stage");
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
              <div style="font-weight:600;font-size:12px;line-height:1.2;overflow:hidden;text-overflow:ellipsis;">${esc(shortGiftName(g.name))}</div>
              <div style="margin-top:3px;display:flex;justify-content:space-between;align-items:center;font-family:var(--font-mono);font-size:11px;">
                <span><strong>$${val.toFixed(0)}</strong></span>${stBadge}
              </div>
            </div>
          </div>
        </div>`;
      }

      return `<div class="seat-card ${cls}" data-card-seat="${idx}" title="Click to inspect ${esc(s.name)}'s valuations for all 8 gifts">
        <div class="seat-head">
          ${avatarHtml(s.name, s.seat)}
          <div style="min-width:0;">
            <div class="seat-name" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">S${s.seat} · ${esc(s.name)}</div>
            <div class="seat-role" style="margin-bottom:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${esc(s.role)}</div>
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
          const lbl = ev.round > 8 ? "P1 SWAP" : ev.froze ? "FROZEN 3/3" : `STEAL ${ev.steal_count}/3`;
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
      document.getElementById("replay-play").textContent = "Play";
    }
  }

  function initReplay() {
    const packSel = document.getElementById("replay-pack-select");
    const sel = document.getElementById("replay-select");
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

    document.getElementById("replay-random").addEventListener("click", () => {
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

    document.getElementById("replay-clear-inspect").addEventListener("click", () => {
      replayInspect = null;
      renderReplayFrame();
    });

    document.getElementById("replay-prev").addEventListener("click", () => {
      stopReplay();
      if (curStep > 0) { curStep--; renderReplayFrame(); }
    });
    document.getElementById("replay-next").addEventListener("click", () => {
      stopReplay();
      const max = getActiveGame().events.length;
      if (curStep < max) { curStep++; renderReplayFrame(); }
    });
    document.getElementById("replay-reset").addEventListener("click", () => {
      stopReplay();
      curStep = 0;
      renderReplayFrame();
    });
    document.getElementById("replay-scrubber").addEventListener("input", (e) => {
      stopReplay();
      curStep = parseInt(e.target.value, 10);
      renderReplayFrame();
    });
    document.getElementById("replay-xray").addEventListener("change", renderReplayFrame);

    document.getElementById("replay-play").addEventListener("click", () => {
      if (replayTimer) {
        stopReplay();
      } else {
        const max = getActiveGame().events.length;
        if (curStep >= max) curStep = 0;
        document.getElementById("replay-play").textContent = "Pause";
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
        document.getElementById("sub-theater").style.display = b.dataset.sub === "theater" ? "block" : "none";
        document.getElementById("sub-play").style.display = b.dataset.sub === "play" ? "block" : "none";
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
    const humanSeat = parseInt(document.getElementById("play-seat-select").value, 10);
    const p1Bonus = document.getElementById("play-p1bonus").checked;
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
          st.log.push(`Bonus Turn: ${st.seatNames[0]} swapped with ${st.seatNames[victim]} for ${st.gifts[bestG].name}!`);
        } else {
          st.log.push(`Bonus Turn: ${st.seatNames[0]} kept ${st.gifts[p1g].name}.`);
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
        st.log.push(`Bonus Turn: You swapped with ${st.seatNames[victim]} for ${st.gifts[gid].name}!`);
      } else {
        st.log.push(`Bonus Turn: You kept ${st.gifts[p1g].name}.`);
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

  function renderPlayArena() {
    const st = playState;
    const el = document.getElementById("play-arena");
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
        (Rank <strong>#${myRank}</strong> of 8). Table average: <strong>$${gameMean.toFixed(2)}</strong> (captured <strong>${surplus.toFixed(1)}%</strong> of the surplus from random $${randMean.toFixed(2)} to Hungarian optimum $${optMean.toFixed(2)}).
      </div>`;
    } else {
      const hasOpened = opened.length > 0;
      const meanOpen = hasOpened ? opened.reduce((acc, g) => acc + st.U[s][g], 0) / opened.length : null;
      const unopenedLeft = 8 - st.pileIdx;
      const bestG = stealable.length ? stealable.reduce((a, b) => (st.U[s][b] > st.U[s][a] ? b : a)) : -1;
      const hint = st.inP1Bonus
        ? `Bonus swap turn! Your current gift is worth $${st.U[s][st.owner.indexOf(s)]}.`
        : !hasOpened
        ? `No gifts opened yet — unwrap the first mystery box (${unopenedLeft} remaining).`
        : bestG >= 0 && st.U[s][bestG] > meanOpen
        ? `Casselman (strict >) hint: Steal ${st.gifts[bestG].name} ($${st.U[s][bestG]} > opened avg $${meanOpen.toFixed(1)})${st.steals[bestG] === 2 ? " — BONUS: 3rd steal FREEZES it!" : "."}`
        : `Casselman (strict >) hint: Open a mystery gift (${unopenedLeft} left; opened avg is $${meanOpen.toFixed(1)}${opened.length === 1 ? " — strict > never steals on Round 2" : ""}).`;

      html += `<div class="callout navy" style="margin-top:12px;">
        <strong>Your Turn (${esc(st.seatNames[s])}, Seat ${s + 1} · Round ${st.inP1Bonus ? "Final Bonus" : st.round + 1 + "/8"}):</strong> ${esc(hint)}
      </div>`;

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
              <div style="font-weight:600;font-size:12px;line-height:1.25;">${esc(shortGiftName(st.gifts[g].name))}</div>
              <div style="margin-top:4px;display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:11px;">
                <span>To you: $${st.U[s][g]}</span>${lock}
              </div>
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
    document.getElementById("play-start-btn").addEventListener("click", startInteractiveGame);
    startInteractiveGame();
  }

  // ---------- Boot ----------
  renderStampBar();
  initAudit();
  initLab();
  initStudy();
  initReplay();
  initPlay();
})();
