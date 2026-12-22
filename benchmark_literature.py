"""Unified cross-paper benchmark comparing 9 strategies across 6 environments
inspired by 4 published White Elephant models:
  1. Ghosh & Mahdian (2010) — SAGT ("Christmas Gift Exchange Games")
  2. Ghenis (2013) — analyze stuff ("How fair is White Elephant?")
  3. Casselman / FiveThirtyEight (2014) — YankeeSwap (multiplicative valuations, N=15)
  4. Quigley (2026) — arXiv:2604.05219 (N=29, unlimited steals, P1 final turn; Indep / Corr / Polarized)

Fixes from peer review:
  - Strict `>` for Casselman Mean (matching yankee_swap.R:54)
  - Fixed deterministic integer seeds per environment (no Python hash())
  - True unopened-gift oracle for Quigley `expected_value`, separate from known-population-mean `fixed_prior`
  - Honest labels distinguishing prior-free (`eb_opt_zero`) vs known-mean prior (`eb_opt_prior`, `fixed_prior`)
  - Quigley fixed tau=0.60 and alternating polarized camps; unscaled Ghosh-Mahdian in Casselman (matching 538)
  - Standard errors reported for every tournament mean and all-same-strategy mean
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from baselines import make_policy
from bayesian_strategies import make_eb_opt_policy
from engine import GameRules, GameStateView, PolicyFn, hungarian_optimal_mean, play_game

OUT_PATH = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026/study_v2/literature_benchmark.json")


def make_quigley_threshold_policy(U_row: np.ndarray, tau: float = 0.6) -> PolicyFn:
    """Quigley (2026) `threshold`: steal iff best stealable > fixed tau=0.6."""
    def policy(view: GameStateView):
        if view.is_player1_bonus_turn:
            my_g = next(g.gift_id for g in view.gifts if g.owner == view.seat)
            if not view.stealable_ids:
                return ("keep", my_g, "", "")
            bg = max(view.stealable_ids, key=lambda g: U_row[g])
            return ("steal", bg, "", "") if U_row[bg] > U_row[my_g] else ("keep", my_g, "", "")
        if not view.stealable_ids:
            return ("open", None, "", "")
        bg = max(view.stealable_ids, key=lambda g: U_row[g])
        return ("steal", bg, "", "") if U_row[bg] > tau else ("open", None, "", "")
    return policy


def make_fixed_prior_policy(U_row: np.ndarray, true_mean: float) -> PolicyFn:
    """Known population-mean threshold: steal iff best stealable > E[U] (no unopened-box peeking)."""
    def policy(view: GameStateView):
        if view.is_player1_bonus_turn:
            my_g = next(g.gift_id for g in view.gifts if g.owner == view.seat)
            if not view.stealable_ids:
                return ("keep", my_g, "", "")
            bg = max(view.stealable_ids, key=lambda g: U_row[g])
            return ("steal", bg, "", "") if U_row[bg] > U_row[my_g] else ("keep", my_g, "", "")
        if not view.stealable_ids:
            return ("open", None, "", "")
        bg = max(view.stealable_ids, key=lambda g: U_row[g])
        return ("steal", bg, "", "") if U_row[bg] > true_mean else ("open", None, "", "")
    return policy


def make_quigley_unopened_oracle_policy(U_row: np.ndarray) -> PolicyFn:
    """Quigley (2026) `expected_value`: full-information oracle using true mean of remaining unopened gifts."""
    def policy(view: GameStateView):
        if view.is_player1_bonus_turn:
            my_g = next(g.gift_id for g in view.gifts if g.owner == view.seat)
            if not view.stealable_ids:
                return ("keep", my_g, "", "")
            bg = max(view.stealable_ids, key=lambda g: U_row[g])
            return ("steal", bg, "", "") if U_row[bg] > U_row[my_g] else ("keep", my_g, "", "")
        if not view.stealable_ids:
            return ("open", None, "", "")
        bg = max(view.stealable_ids, key=lambda g: U_row[g])
        unopened_mean = float(np.mean([U_row[g] for g in view.unopened_ids]))
        return ("steal", bg, "", "") if U_row[bg] > unopened_mean else ("open", None, "", "")
    return policy


def gen_ghosh_mahdian(rng: np.random.Generator) -> np.ndarray:
    g = rng.random(10)
    return np.tile(g, (10, 1))


def gen_ghenis_2013(rng: np.random.Generator) -> np.ndarray:
    g = rng.random(6)
    return 0.5 * g[None, :] + 0.5 * rng.random((6, 6))


def gen_casselman_2014(rng: np.random.Generator) -> np.ndarray:
    g = rng.random(15)
    # BenCasselman/YankeeSwap: g * runif(1, 1 - 0.9, 1 + 0.9)
    return g[None, :] * rng.uniform(0.1, 1.9, size=(15, 15))


def gen_quigley_indep(rng: np.random.Generator) -> np.ndarray:
    return rng.random((29, 29))


def gen_quigley_corr(rng: np.random.Generator) -> np.ndarray:
    # Quigley (2026) Sec 4.2: v_ij = 0.7 * q_j + sqrt(1 - 0.49) * eps_ij
    q = rng.random(29)
    return 0.7 * q[None, :] + np.sqrt(1.0 - 0.49) * rng.random((29, 29))


def gen_quigley_polar(rng: np.random.Generator) -> np.ndarray:
    # Quigley (2026) Sec 4.2: two opposing camps alternating by seat (even vs odd)
    q = rng.random(29)
    U = np.zeros((29, 29), dtype=float)
    U[0::2, :] = q[None, :] + rng.normal(0.0, 0.2, size=(15, 29))
    U[1::2, :] = (1.0 - q)[None, :] + rng.normal(0.0, 0.2, size=(14, 29))
    return np.clip(U, 0.0, 1.0)


ENVIRONMENTS = [
    {
        "id": "ghosh_mahdian_2010",
        "label": "Ghosh & Mahdian (2010)",
        "desc": "N=10, common value U(0,1), unlimited steals, once/round, no P1 bonus",
        "n": 10,
        "rules": GameRules(max_steals=999, steal_restriction="once_per_round", player1_final_turn=False),
        "gen": gen_ghosh_mahdian,
        "true_mean": 0.50,
        "gm_u_max": 1.0,
        "tau": 0.60,
        "n_runs": 2500,
        "seed": 202601,
    },
    {
        "id": "ghenis_2013",
        "label": "Ghenis (2013)",
        "desc": "N=6, additive 0.5g+0.5ε, 3-steal cap, once/round, no P1 bonus",
        "n": 6,
        "rules": GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False),
        "gen": gen_ghenis_2013,
        "true_mean": 0.50,
        "gm_u_max": 1.0,
        "tau": 0.60,
        "n_runs": 4000,
        "seed": 202602,
    },
    {
        "id": "casselman_2014",
        "label": "Casselman / 538 (2014)",
        "desc": "N=15, multiplicative g·U(0.1,1.9), 3-steal cap, no-steal-back, no P1 bonus",
        "n": 15,
        "rules": GameRules(max_steals=3, steal_restriction="no_immediate_steal_back", player1_final_turn=False),
        "gen": gen_casselman_2014,
        "true_mean": 0.50,
        "gm_u_max": 1.0,  # Matches Casselman's unscaled Ghosh-Mahdian implementation
        "tau": 0.60,
        "n_runs": 2000,
        "seed": 202603,
    },
    {
        "id": "quigley_2026_indep",
        "label": "Quigley (2026) — Indep",
        "desc": "N=29, i.i.d. U(0,1), unlimited steals, once/round, P1 final turn",
        "n": 29,
        "rules": GameRules(max_steals=999, steal_restriction="once_per_round", player1_final_turn=True),
        "gen": gen_quigley_indep,
        "true_mean": 0.50,
        "gm_u_max": 1.0,
        "tau": 0.60,
        "n_runs": 1000,
        "seed": 202604,
    },
    {
        "id": "quigley_2026_corr",
        "label": "Quigley (2026) — Corr ρ=.7",
        "desc": "N=29, 0.7q+√.51ε, unlimited steals, once/round, P1 final turn",
        "n": 29,
        "rules": GameRules(max_steals=999, steal_restriction="once_per_round", player1_final_turn=True),
        "gen": gen_quigley_corr,
        "true_mean": 0.5 * (0.7 + np.sqrt(0.51)),
        "gm_u_max": 0.7 + np.sqrt(0.51),
        "tau": 0.60,  # Quigley's fixed 0.60 threshold
        "n_runs": 1000,
        "seed": 202605,
    },
    {
        "id": "quigley_2026_polar",
        "label": "Quigley (2026) — Polarized",
        "desc": "N=29, 2 alternating camps ±N(0,0.2), unlimited steals, once/round, P1 final turn",
        "n": 29,
        "rules": GameRules(max_steals=999, steal_restriction="once_per_round", player1_final_turn=True),
        "gen": gen_quigley_polar,
        "true_mean": 0.50,
        "gm_u_max": 1.0,
        "tau": 0.60,
        "n_runs": 1000,
        "seed": 202606,
    },
]

STRATEGIES = [
    ("naive_2013", "Ghenis 2013 Naive"),
    ("always_steal", "Always Steal"),
    ("ghosh_mahdian", "Ghosh-Mahdian (2010)"),
    ("casselman_mean", "Casselman Mean (2014)"),
    ("quigley_thresh", "Quigley Thresh (τ=.6)"),
    ("fixed_prior", "Fixed Prior (μ₀)"),
    ("quigley_ev_oracle", "Quigley Unopened Oracle*"),
    ("eb_opt_zero", "EB-OPT (Own-Gift Prior)"),
    ("eb_opt_prior", "EB-OPT (Known Mean μ₀)"),
]


def build_strat_policy(
    sname: str,
    U_row: np.ndarray,
    brought_gid: int,
    env: dict,
    rng: np.random.Generator,
) -> PolicyFn:
    ms = env["rules"].max_steals
    if sname in ("naive_2013", "always_steal", "ghosh_mahdian", "casselman_mean"):
        return make_policy(sname, U_row, rng, max_steals=ms, u_min=0.0, u_max=env["gm_u_max"])
    if sname == "quigley_thresh":
        return make_quigley_threshold_policy(U_row, tau=env["tau"])
    if sname == "fixed_prior":
        return make_fixed_prior_policy(U_row, true_mean=env["true_mean"])
    if sname == "quigley_ev_oracle":
        return make_quigley_unopened_oracle_policy(U_row)
    if sname == "eb_opt_zero":
        return make_eb_opt_policy(U_row, max_steals=ms, prior_mean=None, brought_gid=brought_gid)
    if sname == "eb_opt_prior":
        return make_eb_opt_policy(U_row, max_steals=ms, prior_mean=env["true_mean"], brought_gid=brought_gid)
    raise ValueError(sname)


def main():
    t0 = time.time()
    all_out = {"date": "2026-12-22", "environments": []}

    for env in ENVIRONMENTS:
        t_e = time.time()
        n = env["n"]
        rules = env["rules"]
        n_runs = env["n_runs"]
        rng = np.random.default_rng(env["seed"])

        tourn_scores: dict[str, list[float]] = {k: [] for k, _ in STRATEGIES}
        all_same_u: dict[str, list[float]] = {k: [] for k, _ in STRATEGIES}
        all_same_surp: dict[str, list[float]] = {k: [] for k, _ in STRATEGIES}
        all_same_steals: dict[str, list[float]] = {k: [] for k, _ in STRATEGIES}

        strat_keys = [k for k, _ in STRATEGIES]

        for run in range(n_runs):
            U = env["gen"](rng)
            pile = rng.permutation(n).tolist()
            brought = rng.permutation(n).tolist()

            assigned = [strat_keys[int(rng.integers(0, len(strat_keys)))] for _ in range(n)]
            r_t = np.random.default_rng(env["seed"] * 10000 + run)
            pols = [build_strat_policy(assigned[s], U[s], brought[s], env, r_t) for s in range(n)]
            res_t = play_game(n, pols, rules, pile, r_t)
            for s in range(n):
                tourn_scores[assigned[s]].append(float(U[s, res_t.final_gift_by_seat[s]]))

            if run < min(n_runs, 250):
                rand_m = float(U.mean())
                opt_m = hungarian_optimal_mean(U)
                for sk in strat_keys:
                    r_s = np.random.default_rng(env["seed"] * 20000 + run)
                    pols_s = [build_strat_policy(sk, U[s], brought[s], env, r_s) for s in range(n)]
                    res_s = play_game(n, pols_s, rules, pile, r_s)
                    mean_u = float(np.mean([U[s, res_s.final_gift_by_seat[s]] for s in range(n)]))
                    surp = (mean_u - rand_m) / (opt_m - rand_m) if opt_m > rand_m + 1e-9 else 0.0
                    all_same_u[sk].append(mean_u)
                    all_same_surp[sk].append(surp)
                    all_same_steals[sk].append(float(sum(res_s.steals_by_gift)))

        print(f"\n================ {env['label']} ({n_runs} runs, {time.time()-t_e:.1f}s) ================")
        print(f"{'Strategy':<26} | {'Mixed Mean (±SE)':>18} | {'Rank':>4} | {'All-Table':>10} | {'Surplus%':>8} | {'Steals':>6}")
        print("-" * 92)

        tourn_means = {k: float(np.mean(tourn_scores[k])) for k in strat_keys}
        tourn_ses = {k: float(np.std(tourn_scores[k], ddof=1) / np.sqrt(len(tourn_scores[k]))) for k in strat_keys}
        # Rank excluding oracle so non-oracle ranks are transparent, plus full rank
        ranks_all = {k: idx + 1 for idx, (k, _) in enumerate(sorted(tourn_means.items(), key=lambda kv: -kv[1]))}

        rows = []
        for sk, slbl in STRATEGIES:
            tm = tourn_means[sk]
            tse = tourn_ses[sk]
            am = float(np.mean(all_same_u[sk]))
            ase = float(np.std(all_same_u[sk], ddof=1) / np.sqrt(len(all_same_u[sk])))
            sp = float(np.mean(all_same_surp[sk]) * 100)
            st = float(np.mean(all_same_steals[sk]))
            print(f"{slbl:<26} | {tm:>8.4f} (±{tse:.4f}) | #{ranks_all[sk]:<3} | {am:>10.4f} | {sp:>7.1f}% | {st:>6.1f}")
            rows.append(
                {
                    "id": sk,
                    "label": slbl,
                    "tournament_mean": round(tm, 4),
                    "tournament_se": round(tse, 4),
                    "tournament_n": len(tourn_scores[sk]),
                    "tournament_rank": ranks_all[sk],
                    "all_table_mean": round(am, 4),
                    "all_table_se": round(ase, 4),
                    "surplus_pct": round(sp, 1),
                    "avg_steals": round(st, 1),
                }
            )
        all_out["environments"].append(
            {
                "id": env["id"],
                "label": env["label"],
                "desc": env["desc"],
                "n": n,
                "n_runs": n_runs,
                "seed": env["seed"],
                "rows": rows,
            }
        )

    print("\n================ AVERAGE RANK ACROSS 6 ENVIRONMENTS ================")
    for sk, slbl in STRATEGIES:
        avg_r = float(np.mean([next(r["tournament_rank"] for r in e["rows"] if r["id"] == sk) for e in all_out["environments"]]))
        print(f"  {slbl:<26}: avg rank = {avg_r:.2f}")

    OUT_PATH.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved cross-paper benchmark to {OUT_PATH} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
