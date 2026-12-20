"""Unified cross-paper benchmark replicating exact assumptions & rules of all 4 published models:
  1. Ghosh & Mahdian (2010) — SAGT ("Christmas Gift Exchange Games")
  2. Ghenis (2013) — analyze stuff ("How fair is White Elephant?")
  3. Casselman / FiveThirtyEight (2014) — YankeeSwap (multiplicative valuations, N=15)
  4. Quigley (2026) — arXiv:2604.05219 (N=29, unlimited steals, P1 final turn; Indep / Corr / Polarized)

Compares 7 strategies in BOTH:
  (A) Mixed-Table Head-to-Head Tournament (all strategies competing simultaneously at the same table,
      just like Casselman 2014 and Quigley 2026 — exact seat-controlled individual payoff!)
  (B) All-Same-Strategy Social Welfare (% of Hungarian optimal surplus captured).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from baselines import ghosh_mahdian_thresholds, make_policy
from engine import GameRules, GameStateView, PolicyFn, evaluate_game, hungarian_optimal_mean, play_game

OUT_PATH = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026/study_v2/literature_benchmark.json")


def make_quigley_threshold_policy(U_row: np.ndarray, tau: float = 0.6) -> PolicyFn:
    """Quigley (2026) Table 1 `threshold`: steal iff best target > fixed tau=0.6 (scaled to [0,1])."""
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
        return ("steal", bg, "", "") if U_row[bg] >= tau else ("open", None, "", "")
    return policy


def make_quigley_ev_oracle_policy(U_row: np.ndarray, true_mean: float) -> PolicyFn:
    """Quigley (2026) Table 1 `expected_value` (BASE full-info oracle): steal iff best > E[unopened]."""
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
        return ("steal", bg, "", "") if U_row[bg] >= true_mean else ("open", None, "", "")
    return policy


def make_eb_opt_general(
    U_row: np.ndarray,
    brought_gid: int,
    max_steals: int,
    prior_mean: float | None = None,
    kappa: float = 1.5,
    c_opt: float = 0.28,
    c_freeze: float = 0.25,
) -> PolicyFn:
    """Our 2026 EB-OPT strategy (supports both finite max_steals and unlimited max_steals,
    and both zero-prior 'own brought gift' and known budget prior)."""
    n = len(U_row)

    def policy(view: GameStateView):
        if view.is_player1_bonus_turn:
            my_g = next(g.gift_id for g in view.gifts if g.owner == view.seat)
            if not view.stealable_ids:
                return ("keep", my_g, "", "")
            bg = max(view.stealable_ids, key=lambda g: U_row[g])
            return ("steal", bg, "", "") if U_row[bg] > U_row[my_g] else ("keep", my_g, "", "")
        if not view.stealable_ids:
            return ("open", None, "", "")

        opened_vals = np.array([U_row[g] for g in view.opened_ids], dtype=float)
        k = len(opened_vals)
        if prior_mean is not None:
            mu_hat = (kappa * prior_mean + k * float(opened_vals.mean())) / (kappa + k)
            base_vals = np.append(opened_vals, [prior_mean])
        elif brought_gid not in view.opened_ids:
            bv = float(U_row[brought_gid])
            mu_hat = (1.0 * bv + k * float(opened_vals.mean())) / (1.0 + k)
            base_vals = np.append(opened_vals, [bv])
        else:
            mu_hat = float(opened_vals.mean())
            base_vals = opened_vals

        sigma_hat = float(np.std(base_vals, ddof=1)) if len(base_vals) >= 2 else max(1e-6, 0.30 * abs(mu_hat))
        frac_left = (len(view.unopened_ids) - 1) / max(1, n - 1)
        thresh = mu_hat - c_opt * sigma_hat * frac_left

        best_g, best_score = None, thresh
        for g in view.stealable_ids:
            v = float(U_row[g])
            st = view.gifts[g].steals
            if max_steals < 999 and st == max_steals - 1:
                score = v + c_freeze * sigma_hat if v >= mu_hat else v - 0.25 * sigma_hat * frac_left
            elif max_steals < 999:
                # Finite steal cap: tiny tie-break preferring lower steal count (normalized by max_steals)
                score = v - (0.12 * sigma_hat * (st / max_steals) if v >= mu_hat else 0.0)
            else:
                # Unlimited steals (Ghosh-Mahdian / Quigley): steal count never freezes a gift;
                # use pure valuation without unbounded steal-count penalty!
                score = v
            if score > best_score:
                best_score = score
                best_g = g

        return ("steal", best_g, "", "") if best_g is not None else ("open", None, "", "")

    return policy


# Define all 6 canonical environments from the 4 published papers
def gen_ghosh_mahdian(rng: np.random.Generator) -> np.ndarray:
    g = rng.random(10)
    return np.tile(g, (10, 1))


def gen_ghenis_2013(rng: np.random.Generator) -> np.ndarray:
    g = rng.random(6)
    return 0.5 * g[None, :] + 0.5 * rng.random((6, 6))


def gen_casselman_2014(rng: np.random.Generator) -> np.ndarray:
    g = rng.random(15)
    # Exact BenCasselman/YankeeSwap formula: g * runif(1, 1 - 0.9, 1 + 0.9)
    return g[None, :] * rng.uniform(0.1, 1.9, size=(15, 15))


def gen_quigley_indep(rng: np.random.Generator) -> np.ndarray:
    return rng.random((29, 29))


def gen_quigley_corr(rng: np.random.Generator) -> np.ndarray:
    # Exact Quigley (2026) Sec 4.2: v_ij = 0.7 * q_j + sqrt(1 - 0.49) * eps_ij
    q = rng.random(29)
    return 0.7 * q[None, :] + np.sqrt(1.0 - 0.49) * rng.random((29, 29))


def gen_quigley_polar(rng: np.random.Generator) -> np.ndarray:
    # Exact Quigley (2026) Sec 4.2: Camp A = q_j + N(0,0.2), Camp B = (1-q_j) + N(0,0.2), clipped to [0,1]
    q = rng.random(29)
    U = np.zeros((29, 29), dtype=float)
    half = 14
    U[:half, :] = q[None, :] + rng.normal(0.0, 0.2, size=(half, 29))
    U[half:, :] = (1.0 - q)[None, :] + rng.normal(0.0, 0.2, size=(29 - half, 29))
    return np.clip(U, 0.0, 1.0)


ENVIRONMENTS = [
    {
        "id": "ghosh_mahdian_2010",
        "label": "Ghosh & Mahdian (2010)",
        "desc": "N=10, common value U(0,1), max_steals=∞, once/round, no P1 bonus",
        "n": 10,
        "rules": GameRules(max_steals=999, steal_restriction="once_per_round", player1_final_turn=False),
        "gen": gen_ghosh_mahdian,
        "true_mean": 0.50,
        "u_max": 1.0,
        "tau": 0.60,
        "n_runs": 600,
    },
    {
        "id": "ghenis_2013",
        "label": "Ghenis (2013)",
        "desc": "N=6, additive 0.5g+0.5ε, max_steals=3, once/round, no P1 bonus",
        "n": 6,
        "rules": GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False),
        "gen": gen_ghenis_2013,
        "true_mean": 0.50,
        "u_max": 1.0,
        "tau": 0.60,
        "n_runs": 1000,
    },
    {
        "id": "casselman_2014",
        "label": "Casselman / 538 (2014)",
        "desc": "N=15, multiplicative g·U(0.1,1.9), max_steals=3, no-steal-back, no P1 bonus",
        "n": 15,
        "rules": GameRules(max_steals=3, steal_restriction="no_immediate_steal_back", player1_final_turn=False),
        "gen": gen_casselman_2014,
        "true_mean": 0.50,
        "u_max": 1.9,
        "tau": 0.60,
        "n_runs": 600,
    },
    {
        "id": "quigley_2026_indep",
        "label": "Quigley (2026) — Indep",
        "desc": "N=29, i.i.d. U(0,1), max_steals=∞, once/round, P1 final turn",
        "n": 29,
        "rules": GameRules(max_steals=999, steal_restriction="once_per_round", player1_final_turn=True),
        "gen": gen_quigley_indep,
        "true_mean": 0.50,
        "u_max": 1.0,
        "tau": 0.60,
        "n_runs": 400,
    },
    {
        "id": "quigley_2026_corr",
        "label": "Quigley (2026) — Corr ρ=.7",
        "desc": "N=29, 0.7q+√.51ε, max_steals=∞, once/round, P1 final turn",
        "n": 29,
        "rules": GameRules(max_steals=999, steal_restriction="once_per_round", player1_final_turn=True),
        "gen": gen_quigley_corr,
        "true_mean": 0.5 * (0.7 + np.sqrt(0.51)),
        "u_max": 0.7 + np.sqrt(0.51),
        "tau": 0.60 * (0.7 + np.sqrt(0.51)),
        "n_runs": 400,
    },
    {
        "id": "quigley_2026_polar",
        "label": "Quigley (2026) — Polarized",
        "desc": "N=29, 2 opposing camps ±N(0,0.2), max_steals=∞, once/round, P1 final turn",
        "n": 29,
        "rules": GameRules(max_steals=999, steal_restriction="once_per_round", player1_final_turn=True),
        "gen": gen_quigley_polar,
        "true_mean": 0.50,
        "u_max": 1.0,
        "tau": 0.60,
        "n_runs": 400,
    },
]

STRATEGIES = [
    ("naive_2013", "Ghenis 2013 Naive"),
    ("always_steal", "Always Steal"),
    ("ghosh_mahdian", "Ghosh-Mahdian (2010)"),
    ("casselman_mean", "Casselman Mean (2014)"),
    ("quigley_thresh", "Quigley Thresh (τ=.6)"),
    ("quigley_ev_oracle", "Quigley EV Oracle*"),
    ("eb_opt_zero", "NEW: EB-OPT (Zero-Prior)"),
    ("eb_opt_prior", "NEW: EB-OPT (Prior μ₀)"),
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
        return make_policy(sname, U_row, rng, max_steals=ms, u_min=0.0, u_max=env["u_max"])
    if sname == "quigley_thresh":
        return make_quigley_threshold_policy(U_row, tau=env["tau"])
    if sname == "quigley_ev_oracle":
        return make_quigley_ev_oracle_policy(U_row, true_mean=env["true_mean"])
    if sname == "eb_opt_zero":
        return make_eb_opt_general(U_row, brought_gid=brought_gid, max_steals=ms, prior_mean=None)
    if sname == "eb_opt_prior":
        return make_eb_opt_general(U_row, brought_gid=brought_gid, max_steals=ms, prior_mean=env["true_mean"])
    raise ValueError(sname)


def main():
    t0 = time.time()
    all_out = {"date": "2026-12-19", "environments": []}

    for env in ENVIRONMENTS:
        t_e = time.time()
        n = env["n"]
        rules = env["rules"]
        n_runs = env["n_runs"]
        rng = np.random.default_rng(202600 + abs(hash(env["id"])) % 10000)

        # (A) Mixed-table tournament (random strategy per seat, like Casselman & Quigley)
        tourn_scores: dict[str, list[float]] = {k: [] for k, _ in STRATEGIES}
        # (B) All-same-strategy social welfare
        all_same_u: dict[str, list[float]] = {k: [] for k, _ in STRATEGIES}
        all_same_surp: dict[str, list[float]] = {k: [] for k, _ in STRATEGIES}
        all_same_steals: dict[str, list[float]] = {k: [] for k, _ in STRATEGIES}

        strat_keys = [k for k, _ in STRATEGIES]

        for run in range(n_runs):
            U = env["gen"](rng)
            pile = rng.permutation(n).tolist()
            brought = rng.permutation(n).tolist()

            # Mixed-table tournament (balanced random assignment of strategies across seats)
            assigned = [strat_keys[int(rng.integers(0, len(strat_keys)))] for _ in range(n)]
            r_t = np.random.default_rng(1000000 + run)
            pols = [build_strat_policy(assigned[s], U[s], brought[s], env, r_t) for s in range(n)]
            res_t = play_game(n, pols, rules, pile, r_t)
            for s in range(n):
                tourn_scores[assigned[s]].append(float(U[s, res_t.final_gift_by_seat[s]]))

            # All-same-strategy table (on subset of 200 runs for N=29 speed, else all)
            if run < min(n_runs, 200):
                rand_m = float(U.mean())
                opt_m = hungarian_optimal_mean(U)
                for sk in strat_keys:
                    r_s = np.random.default_rng(2000000 + run * 20)
                    pols_s = [build_strat_policy(sk, U[s], brought[s], env, r_s) for s in range(n)]
                    res_s = play_game(n, pols_s, rules, pile, r_s)
                    mean_u = float(np.mean([U[s, res_s.final_gift_by_seat[s]] for s in range(n)]))
                    surp = (mean_u - rand_m) / (opt_m - rand_m) if opt_m > rand_m + 1e-9 else 0.0
                    all_same_u[sk].append(mean_u)
                    all_same_surp[sk].append(surp)
                    all_same_steals[sk].append(float(sum(res_s.steals_by_gift)))

        print(f"\n================ {env['label']} ({env['desc']}, {n_runs} runs, {time.time()-t_e:.1f}s) ================")
        print(f"{'Strategy':<26} | {'Mixed-Table Mean':>16} | {'Rank':>4} | {'All-Table Mean':>14} | {'Surplus%':>8} | {'Steals':>6}")
        print("-" * 88)

        tourn_means = {k: float(np.mean(tourn_scores[k])) for k in strat_keys}
        ranks = {k: idx + 1 for idx, (k, _) in enumerate(sorted(tourn_means.items(), key=lambda kv: -kv[1]))}

        rows = []
        for sk, slbl in STRATEGIES:
            tm = tourn_means[sk]
            am = float(np.mean(all_same_u[sk]))
            sp = float(np.mean(all_same_surp[sk]) * 100)
            st = float(np.mean(all_same_steals[sk]))
            star = " <-- #1" if ranks[sk] == 1 else ""
            print(f"{slbl:<26} | {tm:>16.4f} | #{ranks[sk]:<3} | {am:>14.4f} | {sp:>7.1f}% | {st:>6.1f}{star}")
            rows.append(
                {
                    "id": sk,
                    "label": slbl,
                    "tournament_mean": round(tm, 4),
                    "tournament_rank": ranks[sk],
                    "all_table_mean": round(am, 4),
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
                "rows": rows,
            }
        )

    # Overall average tournament rank across all 6 published environments!
    print("\n================ OVERALL LEADERBOARD ACROSS ALL 6 PUBLISHED ENVIRONMENTS ================")
    for sk, slbl in STRATEGIES:
        avg_r = float(np.mean([next(r["tournament_rank"] for r in e["rows"] if r["id"] == sk) for e in all_out["environments"]]))
        wins = sum(1 for e in all_out["environments"] if next(r["tournament_rank"] for r in e["rows"] if r["id"] == sk) == 1)
        top2 = sum(1 for e in all_out["environments"] if next(r["tournament_rank"] for r in e["rows"] if r["id"] == sk) <= 2)
        print(f"  {slbl:<26}: avg rank = {avg_r:.2f} | #1 finishes = {wins}/6 | top-2 finishes = {top2}/6")

    OUT_PATH.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved cross-paper benchmark to {OUT_PATH} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
