"""Facts for the write-up from the 180 neutral full games. Economy-level 95% t intervals (30 economies). Writes study_neutral/facts.json."""
import json, numpy as np
from scipy import stats
from baselines import make_policy
from bayesian_strategies import make_eb_opt_policy
from compute_verified_stats import extract_decision_rows
from engine import GameRules, evaluate_game, play_game
from neutral_prompts import TITLES
E = json.load(open("study_v2/economies.json")); R = GameRules(3, "once_per_round", False)
G = {}
for l in open("study_neutral/games.jsonl"):
    r = json.loads(l); G.setdefault((r["m"], r["cond"]), {})[r["game"]["economy_id"]] = r["game"]
def ci(d):
    d = np.asarray(d, float); m = d.mean(); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return [round(float(x), 2) for x in (m, m - h, m + h)]
def bot(name):
    out = []
    for e in E:
        U = np.array(e["U"], float); rng = np.random.default_rng(7)
        P = [make_policy(name, U[s], rng, u_min=0.0, u_max=60.0) for s in range(8)]
        out.append(evaluate_game(U, play_game(8, P, R, unopened_order=e["pile"], rng=rng))["utilities_by_seat"])
    return np.array(out)
fixed, cass = bot("fixed_mean"), bot("casselman_mean")
F = dict(fixed30=dict(mean=ci(fixed.mean(1)), by_seat=[round(x, 2) for x in fixed.mean(0)], last_minus_first=ci(fixed[:, 7] - fixed[:, 0])))
for (m, c), g in sorted(G.items()):
    U = np.array([g[i]["eval"]["utilities_by_seat"] for i in range(30)]); rp = np.array([g[i]["role_perm"] for i in range(30)])
    by_title = np.array([[U[i][list(rp[i]).index(t)] for t in range(8)] for i in range(30)])
    d = extract_decision_rows([g[i] for i in range(30)], E); rule = [(r["best_v"] > 30) == bool(r["stole_best"] if r["best_v"] > 30 else r["stole_any"]) for r in d]
    F[f"{m}|{c}"] = dict(mean=ci(U.mean(1)), vs_fixed30=ci(U.mean(1) - fixed.mean(1)), vs_casselman=ci(U.mean(1) - cass.mean(1)), by_seat=[round(x, 2) for x in U.mean(0)],
        last_minus_first=ci(U[:, 7] - U[:, 0]), by_title=dict(zip(TITLES, [round(x, 2) for x in by_title.mean(0)])),
        vp_minus_others=ci(by_title[:, 0] - by_title[:, 1:].mean(1)), agrees_with_30_rule=[sum(rule), len(rule), round(100 * sum(rule) / len(rule), 1)], steals_per_game=round(float(np.mean([sum(e["action"] == "steal" for e in g[i]["events"]) for i in range(30)])), 1))
both = {c: np.array([[G[m, c][i]["eval"]["utilities_by_seat"] for i in range(30)] for m in ("haiku", "luna")]).mean(0) for c in ("neutral_titles",)}
json.dump(F, open("study_neutral/facts.json", "w"), indent=1)
for k, v in F.items(): print(k, v)
