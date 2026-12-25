"""Two checks on the strategy results. Writes study_v2/robustness.json.
  python3 robustness.py seeds   the 27,000-game benchmark again with 12 fresh sets of random draws
  python3 robustness.py ties    the $30 rule against Casselman's rule, with and without stealing on ties
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import benchmark_literature as B
from baselines import make_policy
from engine import GameRules, play_game

OUT = Path(__file__).parent / "study_v2" / "robustness.json"
KEYS = [k for k, _ in B.STRATEGIES]
rank = lambda m: np.argsort(np.argsort(-m)) + 1


def bench(job):
    j, shift = job; e = B.ENVIRONMENTS[j]; n = e["n"]; seed = e["seed"] + 1000 * shift
    rng = np.random.default_rng(seed); total = np.zeros(9); count = np.zeros(9)
    for g in range(e["n_runs"]):
        U = e["gen"](rng); pile = rng.permutation(n).tolist(); brought = rng.permutation(n).tolist(); x = rng.integers(0, 9, size=n)
        r = np.random.default_rng(seed * 100000 + g)
        res = play_game(n, [B.build_strat_policy(KEYS[x[s]], U[s], brought[s], e, r) for s in range(n)], e["rules"], pile, r)
        for s in range(n): total[x[s]] += U[s, res.final_gift_by_seat[s]]; count[x[s]] += 1
    return j, shift, total, count


def ties(job):
    rule, a, n_games = job; R = GameRules(3, "once_per_round", False); rng = np.random.default_rng(20261224 + int(100 * a)); D = []
    for _ in range(n_games):
        U = 60 * (a * rng.random(8)[None] + (1 - a) * rng.random((8, 8))); pile = rng.permutation(8).tolist(); ours, theirs = [], []
        for par in (0, 1):
            res = play_game(8, [make_policy("fixed_mean" if s % 2 == par else rule, U[s], rng, u_min=0, u_max=60) for s in range(8)], R, pile, rng)
            for s in range(8): (ours if s % 2 == par else theirs).append(U[s, res.final_gift_by_seat[s]])
        D.append(np.mean(ours) - np.mean(theirs))
    return rule, a, round(float(np.mean(D)), 3), round(float(np.std(D, ddof=1) / n_games ** .5), 3)


if __name__ == "__main__":
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    with Pool(4) as p:
        if sys.argv[1] == "ties":
            out["ties"] = [dict(rule=r, alpha=a, lead=m, se=s) for r, a, m, s in p.map(ties, [(r, a, 5000) for r in ("casselman_mean", "casselman_mean_ge") for a in (.25, .5, .75)], chunksize=1)]
        else:
            R = p.map(bench, [(j, s) for s in range(1, 13) for j in range(6)], chunksize=1)
            per = {s: np.mean([rank(t / c) for j, k, t, c in R if k == s], 0) for s in range(1, 13)}
            pooled = np.mean([rank(sum(t for j, k, t, c in R if j == e) / sum(c for j, k, t, c in R if j == e)) for e in range(6)], 0)
            A = np.array(list(per.values()))
            out["seeds"] = dict(n_sets=12, games=12 * sum(e["n_runs"] for e in B.ENVIRONMENTS), mean_rank={k: round(float(v), 2) for k, v in zip(KEYS, A.mean(0))}, pooled_rank={k: round(float(v), 2) for k, v in zip(KEYS, pooled)},
                               fixed_beats_eb=int(sum(a[KEYS.index("fixed_prior")] < a[KEYS.index("eb_opt_prior")] for a in A)), eb_beats_fixed=int(sum(a[KEYS.index("fixed_prior")] > a[KEYS.index("eb_opt_prior")] for a in A)))
    OUT.write_text(json.dumps(out, indent=1)); print(json.dumps(out[sys.argv[1]], indent=1))
