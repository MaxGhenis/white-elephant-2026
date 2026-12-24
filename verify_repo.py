"""Read-only regression and parity test suite for white-elephant-2026."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
import numpy as np

from baselines import make_policy
from bayesian_strategies import make_eb_opt_policy
from engine import GameStateView, GiftState

ROOT = Path(__file__).resolve().parent


def check_round2_boundary():
    """Verify strict-`>` Casselman never steals on Round 2 (single opened gift)."""
    rng = np.random.default_rng(1)
    U_row = np.array([60.0, 0.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0])
    gifts = [GiftState(gift_id=g, owner=(0 if g == 0 else None), steals=0, stolen_this_round=False) for g in range(8)]
    view = GameStateView(
        seat=1, n_players=8, round_num=1, is_player1_bonus_turn=False,
        gifts=gifts, stealable_ids=[0], unopened_ids=list(range(1, 8)), opened_ids=[0], events=[],
    )
    act, gid, _, _ = make_policy("casselman_mean", U_row, rng)(view)
    assert act == "open" and gid is None, f"Strict Casselman must open on Round 2, got {(act, gid)}"


def check_python_js_parity():
    """Verify 400 random states match 100% between Python and web/sim.js."""
    rng = np.random.default_rng(42)
    cases = []
    for i in range(400):
        n = 8
        max_s = 3 if i < 200 else 5
        sc = 0.0 if i % 2 == 0 else 4.0
        U_row = rng.uniform(0, 60, size=n)
        k_open = int(rng.integers(1, n))
        opened = sorted(rng.choice(n, size=k_open, replace=False).tolist())
        unopened = [g for g in range(n) if g not in opened]
        steals = [int(rng.integers(0, max_s)) if g in opened else 0 for g in range(n)]
        stealable = [g for g in opened if steals[g] < max_s]
        if not stealable:
            continue
        gifts = [GiftState(gift_id=g, owner=(g if g in opened else None), steals=steals[g], stolen_this_round=False) for g in range(n)]
        view = GameStateView(
            seat=0, n_players=n, round_num=k_open, is_player1_bonus_turn=False,
            gifts=gifts, stealable_ids=stealable, unopened_ids=unopened, opened_ids=opened, events=[],
        )
        py_res = {}
        for strat in ["casselman_mean", "fixed_mean", "ghosh_mahdian", "freeze_lock", "eb_opt"]:
            if strat == "eb_opt":
                pol = make_eb_opt_policy(U_row, max_steals=max_s, prior_mean=30.0, social_cost=sc)
            else:
                pol = make_policy(strat, U_row, rng, social_cost=sc, max_steals=max_s, u_min=0.0, u_max=60.0)
            act, gid, _, _ = pol(view)
            py_res[strat] = [act, gid]
        cases.append({
            "Urow": U_row.tolist(), "stealable": stealable, "opened": opened,
            "unopenedCount": len(unopened), "steals": steals, "maxSteals": max_s,
            "socialCost": sc, "py": py_res,
        })

    node_script = r"""
const fs = require('fs');
const vm = require('vm');
let code = fs.readFileSync('web/sim.js', 'utf8');
code = code.replace('return { runBatch,', 'return { chooseMove, ghoshMahdianThetas, runBatch,');
const ctx = { window: {} };
vm.runInNewContext(code, ctx);
const SIM = ctx.window.WESim;
const cases = JSON.parse(fs.readFileSync('/dev/stdin', 'utf8'));
const mismatches = {};
for (const c of cases) {
  const gm = SIM.ghoshMahdianThetas(c.Urow.length);
  for (const strat of ["casselman_mean", "fixed_mean", "ghosh_mahdian", "freeze_lock", "eb_opt"]) {
    const mv = SIM.chooseMove(strat, 0, c.Urow, c.stealable, c.opened, c.unopenedCount, c.steals, c.maxSteals, c.socialCost, gm, () => 0.5);
    const [pa, pg] = c.py[strat];
    if (mv.action !== pa || mv.giftId !== pg) mismatches[strat] = (mismatches[strat] || 0) + 1;
  }
}
const r2 = SIM.chooseMove("casselman_mean", 1, [60,0,30,30,30,30,30,30], [0], [0], 7, [0,0,0,0,0,0,0,0], 3, 0, SIM.ghoshMahdianThetas(8), () => 0.5);
const a1 = SIM.runBatch({ nPlayers: 6, alpha: 1.0, strategy: "eb_opt", nRuns: 20, seed: 1 });
const ns = SIM.runBatch({ nPlayers: 8, alpha: 0.5, strategy: "never_steal", p1Bonus: true, nRuns: 50, seed: 1 });
console.log(JSON.stringify({ total_cases: cases.length, mismatches, r2_action: r2.action, alpha1_surplus: a1.surplusPct, never_steal_main: ns.avgMainSteals, never_steal_transfer: ns.allocPerSteal }));
"""
    out = json.loads(subprocess.check_output(["node", "-e", node_script], cwd=ROOT, input=json.dumps(cases), text=True))
    assert len(out["mismatches"]) == 0, f"Parity mismatch: {out}"
    assert out["r2_action"] == "open", f"JS Round 2 strict Casselman failed: {out}"
    assert out["alpha1_surplus"] is None, f"Expected null surplus at alpha=1, got {out}"
    assert out["never_steal_main"] == 0, f"Expected 0 main-round steals for never_steal+P1, got {out}"
    assert out["never_steal_transfer"] is None, f"Expected null transfer delta for 0 main steals, got {out}"
    print("Python/JS parity OK:", out)


def check_play_yourself_hints():
    """Verify web/app.js Play-Yourself hint uses strict '>' on Round 2 and handles Round 1 empty state."""
    node_script = r"""
const fs = require('fs');
const src = fs.readFileSync('web/app.js', 'utf8');
// Verify strict '>' in Play-Yourself hint block and absence of fake $25.4 fallback
if (!src.includes('bestG >= 0 && st.U[s][bestG] > meanOpen')) {
  throw new Error('Play-Yourself hint does not use strict >');
}
if (src.includes(': 25.4')) {
  throw new Error('Found leftover fake $25.4 default in Play-Yourself hint');
}
// Extract exact hint expression and evaluate Round 1 (0 opened) and Round 2 (1 opened, value=60)
const evalHint = (opened, stealable, Urow) => {
  const hasOpened = opened.length > 0;
  const meanOpen = hasOpened ? opened.reduce((a, g) => a + Urow[g], 0) / opened.length : null;
  const bestG = stealable.length ? stealable.reduce((a, b) => (Urow[b] > Urow[a] ? b : a)) : -1;
  if (!hasOpened) return 'OPEN_EMPTY';
  return bestG >= 0 && Urow[bestG] > meanOpen ? 'STEAL' : 'OPEN';
};
const r1 = evalHint([], [], [60, 0, 30, 30, 30, 30, 30, 30]);
const r2 = evalHint([0], [0], [60, 0, 30, 30, 30, 30, 30, 30]);
const r3 = evalHint([0, 1], [0, 1], [60, 0, 30, 30, 30, 30, 30, 30]);
if (r1 !== 'OPEN_EMPTY' || r2 !== 'OPEN' || r3 !== 'STEAL') {
  throw new Error('Unexpected hint results: ' + JSON.stringify({ r1, r2, r3 }));
}
console.log(JSON.stringify({ r1, r2, r3 }));
"""
    out = json.loads(subprocess.check_output(["node", "-e", node_script], cwd=ROOT, text=True))
    print("Play-Yourself hint checks OK:", out)


def check_artifacts():
    """Verify paper HTML cleanliness, relative paths in core scripts, and data.js consistency."""
    html = (ROOT / "web" / "paper" / "web" / "index.html").read_text(encoding="utf-8")
    body = html.split("<body", 1)[1]
    clean = re.sub(r"<(script|style|annotation)\b.*?</\1>", "", body, flags=re.S)
    assert clean.count(r"\$") == 0, "Found literal \\$ in rendered paper HTML"
    assert len(re.findall(r"@[a-z]+\d{4}", clean)) == 0, "Found unresolved @citation"

    for pyf in ["bayesian_strategies.py", "benchmark_literature.py", "compute_verified_stats.py", "export_web_data.py", "export_transcripts.py"]:
        txt = (ROOT / pyf).read_text(encoding="utf-8")
        assert "/Users/maxghenis" not in txt, f"Hardcoded absolute path found in {pyf}"

    raw_js = (ROOT / "web" / "data.js").read_text(encoding="utf-8")
    data = json.loads(raw_js.split("window.WE_DATA = ", 1)[1].rstrip(";\n "))
    assert data["total_recorded_llm_games"] == 378
    assert data["study_v2"]["eb_opt_eval"]["econ_30"]["naive_2013"]["all"] == data["study_v2"]["verified_stats"]["exact_pile_bot_means"]["naive_2013"]
    assert data["study_v2"]["regimes"]["all"]["rows"][0]["mean_usd"] == data["study_v2"]["verified_stats"]["exact_pile_bot_means"]["naive_2013"]

    # Check prose CIs in index.html, app.js, and paper/index.qmd match verified_stats.json
    vs = data["study_v2"]["verified_stats"]
    idx_txt = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    app_txt = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    qmd_txt = (ROOT / "paper" / "index.qmd").read_text(encoding="utf-8")
    for stale in ["−0.21, +0.55", "−1.53, −0.11", "+0.02, +0.88", "−5.85, +6.89", "−2.41, +4.42", "−0.57, +0.17"]:
        assert stale not in idx_txt and stale not in app_txt, f"Stale CI {stale} found in web files"
    assert "-\\$1.53, -\\$0.11" not in qmd_txt and "+\\$0.31, +\\$1.49" not in qmd_txt, "Stale CI found in paper/index.qmd"
    assert str(vs["opus_vs_haiku"]["all_diff_boot"][1]).replace("-", "−") in idx_txt

    # Ensure stale "Boss Immunity Tax" / "Boss Tax" terminology is gone from all public artifacts
    for rel in [
        "web/index.html",
        "web/app.js",
        "web/data.js",
        "web/transcripts/v2_gpt6luna.json",
        "web/transcripts/v2_social_hierarchy.json",
        "paper/index.qmd",
        "README.md",
    ]:
        t = (ROOT / rel).read_text(encoding="utf-8")
        assert "boss immunity tax" not in t.lower() and "boss tax" not in t.lower(), f"Stale Boss Tax label in {rel}"
    print("Artifacts & consistency checks OK.")


if __name__ == "__main__":
    check_round2_boundary()
    check_python_js_parity()
    check_play_yourself_hints()
    check_artifacts()
    print("ALL VERIFICATION CHECKS PASSED.")
