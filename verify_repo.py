"""Read-only regression and parity test suite for white-elephant-2026."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import tempfile
import traceback
from pathlib import Path
from unittest import mock

import numpy as np

from baselines import make_policy
from bayesian_strategies import make_eb_opt_policy
from engine import GameStateView, GiftState
from export_transcripts import NEUTRAL_GAMES, PACKS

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
    """Run the page's own hint function: Casselman's rule with strict '>', and no made-up average in round 1."""
    node_script = r"""
const src = require('fs').readFileSync('web/app.js', 'utf8');
if (!src.includes('bestG >= 0 && st.U[s][bestG] > meanOpen')) throw new Error('Play-yourself hint does not use strict >');
if (src.includes(': 25.4')) throw new Error('Found leftover fake $25.4 default in the play-yourself hint');
const start = src.indexOf('  function playHint(');
const end = src.indexOf('  function renderPlayArena(');
if (start < 0 || end < start) throw new Error('Could not find playHint in web/app.js');
const playHint = new Function(src.slice(start, end) + '\nreturn playHint;')();
const hint = (opened, stealable, extra = {}) => playHint({
  U: { 7: [60, 0, 30, 30, 30, 30, 30, 30] }, gifts: 'ABCDEFGH'.split('').map((c) => ({ name: 'Gift ' + c })),
  seatNames: { 7: 'You (Devon)' }, steals: [0, 0, 0, 0, 0, 0, 0, 0], round: 7, owner: [0, 1, 2, 3, 4, 5, 6, 7], inP1Bonus: false, ...extra,
}, 7, stealable, opened);
console.log(JSON.stringify({
  empty: hint([], []),
  one_open: hint([0], [0]),
  steal: hint([0, 1], [0, 1]),
  third_steal: hint([0, 1], [0, 1], { steals: [2, 0, 0, 0, 0, 0, 0, 0] }),
  tie: hint([2, 3], [2, 3]),
  none_stealable: hint([0, 1], []),
  swap: hint([0, 7], [0], { inP1Bonus: true }),
  keep: hint([1, 7], [1], { inP1Bonus: true }),
}));
"""
    out = json.loads(subprocess.check_output(["node", "-e", node_script], cwd=ROOT, text=True))
    lead = "Your turn, Devon (seat 8, round 8 of 8). "
    assert out["empty"] == lead + "No gifts are open yet, so open a wrapped one."
    assert out["steal"] == lead + "Hint: steal the Gift A. It's worth $60 to you, and the open gifts average $30."
    assert out["third_steal"].startswith(out["steal"]) and "third steal" in out["third_steal"]
    for case in ["one_open", "tie", "none_stealable"]:
        assert out[case].startswith(lead + "Hint: open a wrapped gift. "), f"{case}: {out[case]}"
    assert "Hint: swap it for the Gift A, worth $60 to you." in out["swap"] and "Hint: keep it." in out["keep"]
    assert not any("strict" in h or "Casselman" in h for h in out.values())
    print("Play-yourself hints OK:", len(out), "cases")


_dumps = json.dumps  # ReplayClient.post has a parameter named json, as httpx does


class ReplayClient:
    """Stands in for the HTTP client: keeps each request body and answers with the recorded move."""

    def __init__(self, model: str, moves: list[dict]):
        self.model, self.moves, self.sent = model, iter(moves), []

    async def post(self, url, json, **_):
        self.sent.append(json)
        ev = next(self.moves)
        text = _dumps({"reason": ev["private_thought"], "action": ev["action"], "gift_id": ev["gift_id"] if ev["action"] == "steal" else None})
        body = (
            {"content": [{"type": "text", "text": text}], "usage": {"input_tokens": 0, "output_tokens": 0}, "model": self.model}
            if self.model == "haiku"
            else {"choices": [{"message": {"content": text}}], "usage": {}, "model": self.model}
        )
        return mock.Mock(status_code=200, json=lambda: body)


def replay_neutral_requests() -> dict[str, dict]:
    """Run neutral_rerun.play on every recorded neutral game with the network replaced by the
    recorded moves. Returns the exact system and user text sent, keyed by '<game id>|<event index>'."""
    import neutral_rerun as nr

    econs = json.loads((ROOT / "study_v2" / "economies.json").read_text())
    rows = [json.loads(line) for line in NEUTRAL_GAMES.read_text().splitlines()]
    assert len(rows) == 180, f"Expected 180 neutral games, got {len(rows)}"
    sent: dict[str, dict] = {}

    async def run(tmp: Path):
        for r in rows:
            m, cond, g = r["m"], r["cond"], r["game"]
            asked = [i for i, ev in enumerate(g["events"]) if ev["stealable_ids"]]
            client = ReplayClient(m, [g["events"][i] for i in asked])
            caller = nr.Caller(cap=1.0, mock=False, ledger=tmp / "ledger.jsonl")
            caller.client = client
            await nr.play(caller, econs[g["economy_id"]], cond, m, tmp / "games.jsonl")
            replayed = json.loads((tmp / "games.jsonl").read_text().splitlines()[-1])["game"]
            gid = f"v2n_{m}_{cond}_{g['economy_id']}"
            assert replayed == g, f"{gid}: replay does not reproduce the recorded game"
            assert len(client.sent) == len(asked), f"{gid}: {len(client.sent)} requests for {len(asked)} decisions"
            for i, body in zip(asked, client.sent):
                msgs = body["messages"]
                system = body["system"] if m == "haiku" else msgs[0]["content"]
                sent[f"{gid}|{i}"] = {"system": system, "user": msgs[-1]["content"]}

    keys = {"ANTHROPIC_API_KEY": "unused", "OPENROUTER_API_KEY": "unused"}
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, keys):
        asyncio.run(run(Path(d)))
    return sent


def check_neutral_prompts():
    """The prompt drawer must show the exact text sent at every model decision in the 180 neutral games."""
    sent = replay_neutral_requests()
    node_script = r"""
const fs = require('fs');
const src = fs.readFileSync('web/app.js', 'utf8');
const start = src.indexOf('  const FULL_HIER_ROLE = {');
const end = src.indexOf('  function getActiveGame() {');
if (start < 0 || end < start) throw new Error('Could not find the prompt code in web/app.js');
const reconstruct = new Function('DATA', src.slice(start, end) + '\nreturn reconstructRawPrompt;')({ pilot: { wtp: { personas: [] } } });
const out = { llm: {}, auto: 0, games: 0 };
for (const f of fs.readdirSync('web/transcripts').filter((f) => f.startsWith('v2n_'))) {
  for (const game of JSON.parse(fs.readFileSync('web/transcripts/' + f, 'utf8'))) {
    out.games += 1;
    game.events.forEach((_, i) => {
      const p = reconstruct(game, i);
      if (p.meta.startsWith('Reconstructed prompt')) out.llm[game.id + '|' + i] = { system: p.system, user: p.user };
      else if (p.meta.startsWith('Engine auto-move')) out.auto += 1;
      else throw new Error('Unexpected prompt type: ' + p.meta);
    });
  }
}
fs.writeFileSync(1, JSON.stringify(out));
"""
    out = json.loads(subprocess.check_output(["node", "-e", node_script], cwd=ROOT, text=True))
    assert out["games"] == 180, f"Expected 180 neutral games in web/transcripts, got {out['games']}"
    assert out["llm"].keys() == sent.keys(), f"Decisions differ: {sorted(out['llm'].keys() ^ sent.keys())[:5]}"
    bad = [k for k in sent if out["llm"][k] != sent[k]]
    assert not bad, f"{len(bad)} of {len(sent)} prompts differ, first {bad[0]}:\n{out['llm'][bad[0]]}\n---\n{sent[bad[0]]}"
    print(f"Neutral prompts OK: {len(sent)} decisions in {out['games']} games match exactly; {out['auto']} forced opens had no call.")


def load_web_data() -> dict:
    raw_js = (ROOT / "web" / "data.js").read_text(encoding="utf-8")
    return json.loads(raw_js.split("window.WE_DATA = ", 1)[1].rstrip(";\n "))


def check_data():
    """data.js and the replay packs agree with the study files."""
    data = load_web_data()
    vs = data["study_v2"]["verified_stats"]
    assert data["study_v2"]["eb_opt_eval"]["econ_30"]["naive_2013"]["all"] == vs["exact_pile_bot_means"]["naive_2013"]
    assert data["study_v2"]["regimes"]["all"]["rows"][0]["mean_usd"] == vs["exact_pile_bot_means"]["naive_2013"]

    # The rows that lead the models-against-rules table, recomputed from the raw games.
    neutral = [json.loads(line) for line in NEUTRAL_GAMES.read_text().splitlines()]
    for row, m, want in zip(data["study_v2"]["vs_bots"]["all"], ["haiku", "luna"], [-0.07, 0.22]):
        mean_u = np.mean([r["game"]["eval"]["mean_utility"] for r in neutral if (r["m"], r["cond"]) == (m, "neutral_titles")])
        assert row["id"] == f"neutral_titles_{m}" and round(row["fixed_mean"]["mean"], 2) == want, f"Unexpected first rows: {row}"
        assert abs(mean_u - vs["exact_pile_bot_means"]["fixed_mean"] - row["fixed_mean"]["mean"]) < 0.006

    assert data["total_recorded_llm_games"] == 558
    assert [p["id"] for p in data["transcript_packs"]] == [p[0] for p in PACKS]
    ids = [g["id"] for p in data["transcript_packs"] for g in json.loads((ROOT / "web" / p["file"]).read_text())]
    assert len(ids) == len(set(ids)) == 558, f"{len(ids)} games in the packs, {len(set(ids))} distinct"

    # Recompute the two headline charts from the raw records.
    games = [json.loads(line) for line in NEUTRAL_GAMES.read_text().splitlines()]
    for m, shown in data["neutral"]["turn"].items():
        u = [r["game"]["eval"]["utilities_by_seat"] for r in games if (r["m"], r["cond"]) == (m, "neutral_titles")]
        assert len(u) == 30 and np.allclose(np.mean(u, axis=0), shown, atol=0.0051), f"Turn averages differ for {m}"
    swaps = [json.loads(line) for line in (ROOT / "study_neutral" / "swap.jsonl").read_text().splitlines()]
    for shown_key, raw_key in [("neutral", "neutral"), ("social", "original")]:
        for m, cells in data["neutral"]["swap"][shown_key].items():
            for holder, shown in cells.items():
                took = [r["action"] == "steal" and r["gift_id"] == r["best"] for r in swaps if (r["m"], r["prompt"], r["holder"]) == (m, raw_key, holder)]
                assert len(took) == 300 and abs(100 * np.mean(took) - shown) < 0.051, f"Title rate differs for {shown_key} {m} {holder}"

    for pyf in ["bayesian_strategies.py", "benchmark_literature.py", "compute_verified_stats.py", "export_web_data.py", "export_transcripts.py"]:
        assert "/Users/maxghenis" not in (ROOT / pyf).read_text(encoding="utf-8"), f"Hardcoded absolute path found in {pyf}"
    print("Data and replay packs OK: 558 games.")


def json_strings(node):
    """Every string value (not key, not number) in parsed JSON."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, (list, dict)):
        for child in node.values() if isinstance(node, dict) else node:
            yield from json_strings(child)


# "378" only as a whole number, so 0.378 or $2,378 would not match.
RETIRED_WORDING = re.compile(r"seniority deference|VP penalty|boss tax|(?<![\d.,])378(?![\d])", re.I)


def check_wording(rel: str):
    """No retired wording in the text a reader can see."""
    path = ROOT / rel
    if rel == "web/data.js":
        text = "\n".join(json_strings(load_web_data()))
    elif path.suffix == ".json":
        text = "\n".join(json_strings(json.loads(path.read_text(encoding="utf-8"))))
    else:
        text = path.read_text(encoding="utf-8")
    hits = sorted({m.group() for m in RETIRED_WORDING.finditer(text)})
    assert not hits, f"{rel} still says {hits}"


def check_generated_wording():
    files = ["web/app.js", "web/data.js"] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "web" / "transcripts").glob("*.json"))
    for rel in files:
        check_wording(rel)
    print(f"Wording OK in {len(files)} generated and script files.")


def check_index_ci():
    """The Opus vs. Haiku interval quoted on the page matches verified_stats.json."""
    vs = load_web_data()["study_v2"]["verified_stats"]
    idx_txt = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    want = f"−${abs(vs['opus_vs_haiku']['all_diff_boot'][1]):.2f}"
    assert want in idx_txt, f"web/index.html does not quote the Opus vs. Haiku lower bound {want}"


def check_paper_html():
    """The rendered paper has no unrendered math or citations."""
    html = (ROOT / "web" / "paper" / "web" / "index.html").read_text(encoding="utf-8")
    body = html.split("<body", 1)[1]
    clean = re.sub(r"<(script|style|annotation)\b.*?</\1>", "", body, flags=re.S)
    assert clean.count(r"\$") == 0, "Found literal \\$ in rendered paper HTML"
    assert len(re.findall(r"@[a-z]+\d{4}", clean)) == 0, "Found unresolved @citation"


CHECKS = [
    ("Round 2 boundary", check_round2_boundary),
    ("Python and JS bots agree", check_python_js_parity),
    ("Play-yourself hints", check_play_yourself_hints),
    ("Neutral prompts", check_neutral_prompts),
    ("Data and replay packs", check_data),
    ("Wording: app.js, data.js, transcripts", check_generated_wording),
    ("Wording: web/index.html", lambda: check_wording("web/index.html")),
    ("Wording: paper/index.qmd", lambda: check_wording("paper/index.qmd")),
    ("Wording: README.md", lambda: check_wording("README.md")),
    ("Interval quoted in web/index.html", check_index_ci),
    ("Rendered paper", check_paper_html),
]

if __name__ == "__main__":
    failed = []
    for name, check in CHECKS:
        try:
            check()
            print(f"PASS  {name}")
        except Exception as e:
            failed.append(name)
            print(f"FAIL  {name}: {e}" if isinstance(e, AssertionError) else f"FAIL  {name}\n{traceback.format_exc()}")
    if failed:
        raise SystemExit(f"{len(failed)} of {len(CHECKS)} checks failed: {', '.join(failed)}")
    print("ALL VERIFICATION CHECKS PASSED.")
