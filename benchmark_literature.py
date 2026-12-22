"""Harmonized cross-paper benchmark comparing 9 strategies across 6 environments
inspired by 4 published White Elephant models:
  1. Ghosh & Mahdian (FUN 2010 / Theory of Computing Systems 2011)
  2. Ghenis (2013) — analyze stuff ("How fair is White Elephant?")
  3. Casselman / FiveThirtyEight (2014) — YankeeSwap (multiplicative valuations, N=15)
  4. Quigley (2026) — arXiv:2604.05219 (N=29, unlimited steals, P1 final turn; Indep / Corr / Polarized)

Statistical rigor:
  - Fixed deterministic seeds (`202601..202606`)
  - Large run counts (10,000 for N=6; 6,000 for N=10; 5,000 for N=15; 2,000 for N=29)
  - Game-clustered standard errors (resampling complete games, not individual seats)
  - Paired game-clustered SE of #1 vs #2 legal strategy per environment
  - 1,000-replicate game bootstrap for average rank 95% CIs across the 6 environments
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from baselines import make_policy
from bayesian_strategies import make_eb_opt_policy
from engine import GameRules, GameStateView, PolicyFn, hungarian_optimal_mean, play_game

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "study_v2" / "literature_benchmark.json"


def make_quigley_threshold_policy(U_row: np.ndarray, tau: float = 0.6) -> PolicyFn:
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
    return g[None, :] * rng.uniform(0.1, 1.9, size=(15, 15))


def gen_quigley_indep(rng: np.random.Generator) -> np.ndarray:
    return rng.random((29, 29))


def gen_quigley_corr(rng: np.random.Generator) -> np.ndarray:
    q = rng.random(29)
    return 0.7 * q[None, :] + np.sqrt(1.0 - 0.49) * rng.random((29, 29))


def gen_quigley_polar(rng: np.random.Generator) -> np.ndarray:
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
        "n_runs": 6000,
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
        "n_runs": 10000,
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
        "gm_u_max": 1.0,
        "tau": 0.60,
        "n_runs": 5000,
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
        "n_runs": 2000,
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
        "tau": 0.60,
        "n_runs": 2000,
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
        "n_runs": 2000,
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


def build_strat_policy(sname: str, U_row: np.ndarray, brought_gid: int, env: dict, rng: np.random.Generator) -> PolicyFn:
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
    strat_keys = [k for k, _ in STRATEGIES]
    n_strats = len(strat_keys)
    k_to_idx = {k: i for i, k in enumerate(strat_keys)}
    all_out = {"date": "2026-12-22", "environments": [], "rank_bootstrap": {}}

    # Store per-game (sum, count) arrays for game-clustered bootstrap across all 6 environments
    env_game_sums = []
    env_game_cnts = []

    for env in ENVIRONMENTS:
        t_e = time.time()
        n = env["n"]
        rules = env["rules"]
        n_runs = env["n_runs"]
        rng = np.random.default_rng(env["seed"])

        game_sums = np.zeros((n_runs, n_strats), dtype=float)
        game_cnts = np.zeros((n_runs, n_strats), dtype=float)
        all_same_u: dict[str, list[float]] = {k: [] for k in strat_keys}
        all_same_surp: dict[str, list[float]] = {k: [] for k in strat_keys}
        all_same_steals: dict[str, list[float]] = {k: [] for k in strat_keys}

        for run in range(n_runs):
            U = env["gen"](rng)
            pile = rng.permutation(n).tolist()
            brought = rng.permutation(n).tolist()

            assigned_idx = rng.integers(0, n_strats, size=n)
            r_t = np.random.default_rng(env["seed"] * 100000 + run)
            pols = [build_strat_policy(strat_keys[int(assigned_idx[s])], U[s], brought[s], env, r_t) for s in range(n)]
            res_t = play_game(n, pols, rules, pile, r_t)
            for s in range(n):
                si = int(assigned_idx[s])
                game_sums[run, si] += float(U[s, res_t.final_gift_by_seat[s]])
                game_cnts[run, si] += 1.0

            if run < 250:
                rand_m = float(U.mean())
                opt_m = hungarian_optimal_mean(U)
                for sk in strat_keys:
                    r_s = np.random.default_rng(env["seed"] * 200000 + run)
                    pols_s = [build_strat_policy(sk, U[s], brought[s], env, r_s) for s in range(n)]
                    res_s = play_game(n, pols_s, rules, pile, r_s)
                    mean_u = float(np.mean([U[s, res_s.final_gift_by_seat[s]] for s in range(n)]))
                    surp = (mean_u - rand_m) / (opt_m - rand_m) if opt_m > rand_m + 1e-9 else float("nan")
                    all_same_u[sk].append(mean_u)
                    all_same_surp[sk].append(surp)
                    all_same_steals[sk].append(float(sum(res_s.steals_by_gift)))

        env_game_sums.append(game_sums)
        env_game_cnts.append(game_cnts)

        # Exact ratio-estimator mean + game-clustered bootstrap SE (1,000 game resamples)
        tot_sum = game_sums.sum(axis=0)
        tot_cnt = game_cnts.sum(axis=0)
        tourn_means = tot_sum / tot_cnt

        rng_b = np.random.default_rng(env["seed"] + 999)
        n_boot = 1000
        boot_means = np.zeros((n_boot, n_strats), dtype=float)
        for b in range(n_boot):
            idx = rng_b.integers(0, n_runs, size=n_runs)
            boot_means[b] = game_sums[idx].sum(axis=0) / np.maximum(1.0, game_cnts[idx].sum(axis=0))
        tourn_ses = boot_means.std(axis=0, ddof=1)

        # Top-2 legal strategies (excluding quigley_ev_oracle)
        legal_idx = [i for i, k in enumerate(strat_keys) if k != "quigley_ev_oracle"]
        legal_sorted = sorted(legal_idx, key=lambda i: -tourn_means[i])
        top1_i, top2_i = legal_sorted[0], legal_sorted[1]
        top_diff = float(tourn_means[top1_i] - tourn_means[top2_i])
        top_diff_se = float((boot_means[:, top1_i] - boot_means[:, top2_i]).std(ddof=1))

        ranks_all = {strat_keys[i]: r + 1 for r, i in enumerate(np.argsort(-tourn_means))}

        print(f"\n================ {env['label']} ({n_runs} runs, {time.time()-t_e:.1f}s) ================")
        print(f"Top-2 legal gap: {strat_keys[top1_i]} - {strat_keys[top2_i]} = +{top_diff:.4f} (game-clustered SE {top_diff_se:.4f})")
        rows = []
        for i, (sk, slbl) in enumerate(STRATEGIES):
            tm = float(tourn_means[i])
            tse = float(tourn_ses[i])
            am = float(np.mean(all_same_u[sk]))
            ase = float(np.std(all_same_u[sk], ddof=1) / np.sqrt(len(all_same_u[sk])))
            valid_surp = [x for x in all_same_surp[sk] if np.isfinite(x)]
            sp = round(float(np.mean(valid_surp) * 100), 1) if valid_surp else None
            st = float(np.mean(all_same_steals[sk]))
            print(f"  {slbl:<26} | {tm:>8.4f} (±{tse:.4f}) | #{ranks_all[sk]:<2} | all={am:.4f}")
            rows.append(
                {
                    "id": sk,
                    "label": slbl,
                    "tournament_mean": round(tm, 4),
                    "tournament_se": round(tse, 4),
                    "tournament_n_seats": int(tot_cnt[i]),
                    "tournament_rank": ranks_all[sk],
                    "all_table_mean": round(am, 4),
                    "all_table_se": round(ase, 4),
                    "surplus_pct": sp,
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
                "top_legal_gap": {
                    "first": strat_keys[top1_i],
                    "second": strat_keys[top2_i],
                    "diff": round(top_diff, 4),
                    "clustered_se": round(top_diff_se, 4),
                },
                "rows": rows,
            }
        )

    # Joint 1,000-replicate game-clustered bootstrap of average ranks across all 6 environments
    rng_rb = np.random.default_rng(202699)
    n_rb = 1000
    boot_avg_ranks = np.zeros((n_rb, n_strats), dtype=float)
    for b in range(n_rb):
        ranks_acc = np.zeros(n_strats, dtype=float)
        for gs, gc in zip(env_game_sums, env_game_cnts):
            nr = gs.shape[0]
            idx = rng_rb.integers(0, nr, size=nr)
            ms = gs[idx].sum(axis=0) / np.maximum(1.0, gc[idx].sum(axis=0))
            order = np.argsort(-ms)
            r_arr = np.empty(n_strats, dtype=float)
            r_arr[order] = np.arange(1, n_strats + 1)
            ranks_acc += r_arr
        boot_avg_ranks[b] = ranks_acc / len(env_game_sums)

    print("\n================ AVERAGE RANK (GAME-CLUSTERED 95% CI) ================")
    for i, (sk, slbl) in enumerate(STRATEGIES):
        obs_r = float(np.mean([next(r["tournament_rank"] for r in e["rows"] if r["id"] == sk) for e in all_out["environments"]]))
        lo, hi = np.percentile(boot_avg_ranks[:, i], [2.5, 97.5])
        all_out["rank_bootstrap"][sk] = {"avg_rank": round(obs_r, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2)}
        print(f"  {slbl:<26}: {obs_r:.2f}  [95% CI {lo:.2f}, {hi:.2f}]")

    OUT_PATH.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved cross-paper benchmark to {OUT_PATH} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
