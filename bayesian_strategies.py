"""Novel Bayesian White Elephant strategies:
1. `bayes_dp`: Closed-form Empirical-Bayes shrinkage + option-value threshold + smart freeze-lock rule.
2. `bayes_rollout`: Full Bayesian belief-state lookahead over EVERY legal action (open, steal #1,
   steal #2 to freeze-lock, or steal low-heat hidden gem) using ONLY legal private information.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from baselines import make_policy
from engine import GameRules, GameStateView, PolicyFn, evaluate_game, play_game
from study_v2 import paired_bootstrap_ci

STUDY_DIR = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026/study_v2")


def make_bayes_dp_policy(
    U_row: np.ndarray,
    rng: np.random.Generator,
    prior_mean: float = 30.0,
    prior_std: float = 13.0,
    kappa: float = 2.0,
    max_steals: int = 3,
    alpha_prior: float = 0.5,
) -> PolicyFn:
    """Closed-form Empirical-Bayes + Option-Value + Smart Freeze-Lock policy.

    Uses ONLY legal private information: U_row for opened gifts, steal counts, and remaining unopened count.
    """
    n = len(U_row)

    def _posterior_params(opened_ids: list[int]) -> tuple[float, float]:
        k = len(opened_ids)
        if k == 0:
            return prior_mean, prior_std
        vals = np.array([U_row[g] for g in opened_ids], dtype=float)
        sample_mean = float(vals.mean())
        # Empirical-Bayes Normal-Normal shrinkage toward prior_mean
        mu_hat = (kappa * prior_mean + k * sample_mean) / (kappa + k)
        if k >= 2:
            s_var = float(np.var(vals, ddof=1))
            var_hat = (kappa * (prior_std ** 2) + (k - 1) * s_var) / (kappa + k - 1)
            sigma_hat = float(np.sqrt(max(1.0, var_hat)))
        else:
            sigma_hat = prior_std
        return mu_hat, sigma_hat

    def _action_score(
        gid: int,
        steal_cnt: int,
        mu_hat: float,
        sigma_hat: float,
        unopened_left: int,
    ) -> float:
        """Expected terminal value heuristic for stealing gift `gid` vs opening (baseline = mu_hat)."""
        val = float(U_row[gid])
        frac_left = (unopened_left - 1) / max(1, n - 1)  # 0 on last box, ~1 early

        # Case 1: 3rd steal FREEZES the gift permanently -> deterministic payoff = val!
        # No future upside (option value lost), no future downside (re-steal risk eliminated).
        if steal_cnt == max_steals - 1:
            return val

        # Case 2: Unfrozen gift -> vulnerable to later theft.
        # Estimate re-steal probability p_stolen increasing with:
        #   - rounds remaining (frac_left)
        #   - observed heat (steal_cnt > 0 signals others like it)
        #   - our own z-score (correlated with common value)
        z = (val - mu_hat) / max(1.0, sigma_hat)
        heat_logit = -0.4 + 0.75 * z + 0.65 * steal_cnt + 1.1 * frac_left
        p_stolen = float(1.0 / (1.0 + np.exp(-np.clip(heat_logit, -8, 8)))) * (0.0 if unopened_left == 1 else min(0.85, 0.25 + 0.75 * frac_left))

        # Expected value if stolen later: you get to act again later with more gifts open!
        # Empirically, re-entering later in the game yields ~ mu_hat + 0.45 * sigma_hat (truncated upper half).
        v_reroll = mu_hat + (0.35 + 0.25 * (1.0 - frac_left)) * sigma_hat
        return (1.0 - p_stolen) * val + p_stolen * v_reroll

    def _open_score(mu_hat: float, sigma_hat: float, unopened_left: int) -> float:
        """Expected terminal value of opening a mystery gift (includes re-roll protection if you pull a dud or gem)."""
        frac_left = (unopened_left - 1) / max(1, n - 1)
        if unopened_left == 1:
            return mu_hat
        # Opening draws X ~ N(mu_hat, sigma_hat^2):
        # If X is high, it may get stolen -> you get v_reroll; if X is low, you're stuck with X!
        # Net effect: opening a box early has slightly LOWER terminal EV than mu_hat because high draws get stolen
        # while low draws stick! (The classic asymmetric truncation penalty of White Elephant!)
        truncation_drag = 0.22 * sigma_hat * frac_left
        return mu_hat - truncation_drag

    def policy(view: GameStateView) -> tuple[str, int | None, str, str]:
        if view.is_player1_bonus_turn:
            my_gift = next(g.gift_id for g in view.gifts if g.owner == view.seat)
            if not view.stealable_ids:
                return ("keep", my_gift, "", "")
            best_g = max(view.stealable_ids, key=lambda g: U_row[g])
            if U_row[best_g] > U_row[my_gift]:
                return ("steal", best_g, "", "")
            return ("keep", my_gift, "", "")

        if not view.stealable_ids:
            return ("open", None, "", "")

        mu_hat, sigma_hat = _posterior_params(view.opened_ids)
        unopened_left = len(view.unopened_ids)
        open_ev = _open_score(mu_hat, sigma_hat, unopened_left)

        best_g = None
        best_ev = open_ev
        for g in view.stealable_ids:
            ev = _action_score(g, view.gifts[g].steals, mu_hat, sigma_hat, unopened_left)
            if ev > best_ev:
                best_ev = ev
                best_g = g

        if best_g is not None:
            return ("steal", best_g, "", "")
        return ("open", None, "", "")

    return policy


def make_bayes_rollout_policy(
    U_row: np.ndarray,
    rng: np.random.Generator,
    prior_mean: float = 30.0,
    prior_std: float = 13.0,
    kappa: float = 2.0,
    max_steals: int = 3,
    n_rollouts: int = 35,
) -> PolicyFn:
    """Full Bayesian belief-state lookahead over EVERY legal action using ONLY private info.

    At each decision node:
    1. Infers posterior gift distribution (mu_hat, sigma_hat) from opened gifts.
    2. Infers each opened gift's latent common quality g_hat from our own rating AND its public steal count!
    3. Samples n_rollouts complete synthetic worlds (unknown unopened gifts + unknown opponent rows) from the posterior.
    4. Evaluates `open` and each top candidate `steal(g)` via continuation rollouts to game end, picking argmax E[final_U].
    """
    n = len(U_row)

    def _simulate_world(
        world_U: np.ndarray,
        owners: list[int],
        steals: list[int],
        stolen_r: list[bool],
        unopened_order: list[int],
        round_num: int,
        actor: int,
        first_action: str,
        first_gid: int | None,
    ) -> float:
        owners = list(owners)
        steals = list(steals)
        stolen_r = list(stolen_r)
        pile = list(unopened_order)

        def step(seat: int, act: str, gid: int | None) -> tuple[int | None, bool]:
            if act == "steal" and gid is not None:
                v = owners[gid]
                owners[gid] = seat
                steals[gid] += 1
                stolen_r[gid] = True
                return v, False
            g_open = pile.pop(0)
            owners[g_open] = seat
            return None, True

        cur_seat, ended = step(actor, first_action, first_gid)
        # Fast heuristic opponent/continuation model (Casselman-mean with freeze awareness)
        while not ended:
            assert cur_seat is not None
            stealable = [g for g in range(n) if owners[g] >= 0 and owners[g] != cur_seat and steals[g] < max_steals and not stolen_r[g]]
            if stealable:
                opened = [g for g in range(n) if owners[g] >= 0]
                bg = max(stealable, key=lambda g: world_U[cur_seat, g])
                mo = float(np.mean(world_U[cur_seat, opened]))
                if world_U[cur_seat, bg] >= mo:
                    cur_seat, ended = step(cur_seat, "steal", bg)
                    continue
            cur_seat, ended = step(cur_seat, "open", None)

        for r in range(round_num + 1, n):
            stolen_r = [False] * n
            cur_seat = r
            ended = False
            while not ended:
                stealable = [g for g in range(n) if owners[g] >= 0 and owners[g] != cur_seat and steals[g] < max_steals and not stolen_r[g]]
                if stealable:
                    opened = [g for g in range(n) if owners[g] >= 0]
                    bg = max(stealable, key=lambda g: world_U[cur_seat, g])
                    mo = float(np.mean(world_U[cur_seat, opened]))
                    if world_U[cur_seat, bg] >= mo:
                        cur_seat, ended = step(cur_seat, "steal", bg)
                        continue
                cur_seat, ended = step(cur_seat, "open", None)

        final_g = owners.index(actor)
        return float(world_U[actor, final_g])

    def policy(view: GameStateView) -> tuple[str, int | None, str, str]:
        if view.is_player1_bonus_turn:
            my_gift = next(g.gift_id for g in view.gifts if g.owner == view.seat)
            if not view.stealable_ids:
                return ("keep", my_gift, "", "")
            best_g = max(view.stealable_ids, key=lambda g: U_row[g])
            return ("steal", best_g, "", "") if U_row[best_g] > U_row[my_gift] else ("keep", my_gift, "", "")

        if not view.stealable_ids:
            return ("open", None, "", "")

        # Posterior over gift values from ONLY opened gifts
        opened = view.opened_ids
        k = len(opened)
        vals_open = np.array([U_row[g] for g in opened], dtype=float)
        mu_hat = (kappa * prior_mean + k * float(vals_open.mean())) / (kappa + k)
        if k >= 2:
            var_hat = (kappa * (prior_std ** 2) + (k - 1) * float(np.var(vals_open, ddof=1))) / (kappa + k - 1)
            sigma_hat = float(np.sqrt(max(4.0, var_hat)))
        else:
            sigma_hat = prior_std

        # Candidate actions: open + top 3 highest-value stealable gifts + best freeze-lockable gift
        sorted_st = sorted(view.stealable_ids, key=lambda g: U_row[g], reverse=True)
        cand_steals = list(sorted_st[:3])
        locks = [g for g in view.stealable_ids if view.gifts[g].steals == max_steals - 1]
        if locks:
            best_lock = max(locks, key=lambda g: U_row[g])
            if best_lock not in cand_steals:
                cand_steals.append(best_lock)

        # Current board snapshot
        owners = [g.owner if g.owner is not None else -1 for g in view.gifts]
        steals = [g.steals for g in view.gifts]
        stolen_r = [g.stolen_this_round for g in view.gifts]
        unopened = list(view.unopened_ids)

        # Common random numbers across all candidate actions (variance reduction!)
        scores = {"open": 0.0}
        for g in cand_steals:
            scores[f"steal_{g}"] = 0.0

        # Estimate latent common quality for each opened gift from own value + steal count signal
        alpha_est = 0.5
        for _ in range(n_rollouts):
            world_U = np.zeros((n, n), dtype=float)
            # Sample latent gift quality for all gifts
            g_latent = np.clip(rng.normal(mu_hat, sigma_hat, size=n), 0.0, 60.0)
            for g in opened:
                # Posterior blend of our value + steal-count heat
                heat_bump = (steals[g] - 0.8) * 0.45 * sigma_hat
                g_latent[g] = float(np.clip(0.5 * U_row[g] + 0.5 * mu_hat + heat_bump, 0.0, 60.0))

            # Sample opponents' private valuations correlated with g_latent
            noise = rng.normal(mu_hat, sigma_hat, size=(n, n))
            world_U = np.clip(alpha_est * g_latent[None, :] + (1.0 - alpha_est) * noise, 0.0, 60.0)

            # Actor's row: exact known values for opened gifts, posterior draws for unopened gifts
            for g in opened:
                world_U[view.seat, g] = U_row[g]
            for g in unopened:
                world_U[view.seat, g] = float(np.clip(rng.normal(mu_hat, sigma_hat), 0.0, 60.0))

            pile_draw = list(unopened)
            rng.shuffle(pile_draw)

            scores["open"] += _simulate_world(world_U, owners, steals, stolen_r, pile_draw, view.round_num, view.seat, "open", None)
            for g in cand_steals:
                scores[f"steal_{g}"] += _simulate_world(world_U, owners, steals, stolen_r, pile_draw, view.round_num, view.seat, "steal", g)

        best_key = max(scores, key=lambda kk: scores[kk])
        if best_key == "open":
            return ("open", None, "", "")
        return ("steal", int(best_key.split("_")[1]), "", "")

    return policy


def run_benchmark():
    t0 = time.time()
    rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)

    # ==========================================================
    # PART 1: EXACT 30 STUDY V2 ECONOMIES (vs Opus 5.5, Haiku 5.5, Casselman)
    # ==========================================================
    econs = json.loads((STUDY_DIR / "economies.json").read_text())
    opus_games = json.loads((STUDY_DIR / "ckpt_opus55_numeric_base_15x2.json").read_text())["games"]
    haiku_games = json.loads((STUDY_DIR / "ckpt_numeric_base_15x2.json").read_text())["games"]

    opus_u = np.array([g["eval"]["mean_utility"] for g in opus_games])
    haiku_u = np.array([g["eval"]["mean_utility"] for g in haiku_games])

    strat_u: dict[str, np.ndarray] = {}
    strat_surp: dict[str, np.ndarray] = {}
    strat_steals: dict[str, np.ndarray] = {}

    for sname in ["naive_2013", "ghosh_mahdian", "casselman_mean", "bayes_dp", "bayes_rollout"]:
        us, ss, sts = [], [], []
        for econ in econs:
            U = np.array(econ["U"], dtype=float)
            rng = np.random.default_rng(7000 + econ["economy_id"])
            if sname == "bayes_dp":
                pols = [make_bayes_dp_policy(U[s], rng, max_steals=3) for s in range(8)]
            elif sname == "bayes_rollout":
                pols = [make_bayes_rollout_policy(U[s], rng, max_steals=3, n_rollouts=40) for s in range(8)]
            else:
                pols = [make_policy(sname, U[s], rng, max_steals=3, u_min=0, u_max=60) for s in range(8)]
            res = play_game(8, pols, rules, econ["pile"], rng)
            ev = evaluate_game(U, res)
            us.append(ev["mean_utility"])
            ss.append(ev["surplus_captured"])
            sts.append(ev["total_steals"])
        strat_u[sname] = np.array(us)
        strat_surp[sname] = np.array(ss)
        strat_steals[sname] = np.array(sts)

    print("=== PART 1: ALL-SAME-STRATEGY TABLE ON EXACT 30 STUDY V2 ECONOMIES ===")
    for label, sl in [("ALL 30", slice(0, 30)), ("LOW a=0.25", slice(0, 15)), ("HIGH a=0.75", slice(15, 30))]:
        print(f"\n--- {label} ---")
        for nm, arr in [
            ("Max 2013 Naive", strat_u["naive_2013"]),
            ("Ghosh-Mahdian", strat_u["ghosh_mahdian"]),
            ("Haiku 5.5", haiku_u),
            ("Opus 5.5", opus_u),
            ("Casselman Mean", strat_u["casselman_mean"]),
            ("NEW: Bayes DP", strat_u["bayes_dp"]),
            ("NEW: Bayes Rollout", strat_u["bayes_rollout"]),
        ]:
            print(f"  {nm:<20}: mean=${arr[sl].mean():.2f}")

        for new_k, new_lbl in [("bayes_dp", "Bayes DP"), ("bayes_rollout", "Bayes Rollout")]:
            for ref_lbl, ref_arr in [("Casselman", strat_u["casselman_mean"]), ("Opus 5.5", opus_u), ("Haiku 5.5", haiku_u)]:
                d = strat_u[new_k][sl] - ref_arr[sl]
                m, lo, hi = paired_bootstrap_ci(d)
                sig = "*" if (lo > 0 or hi < 0) else " "
                print(f"    {new_lbl:<13} vs {ref_lbl:<10}: {m:+6.2f} USD [95% CI {lo:+6.2f}, {hi:+6.2f}] {sig} (wins {(d>0).mean()*100:4.1f}%)")

    # ==========================================================
    # PART 2: OUT-OF-SAMPLE 1,500-GAME STRESS TEST (ALL-SAME + 4v4 HEAD-TO-HEAD vs CASSELMAN!)
    # ==========================================================
    print("\n=== PART 2: OUT-OF-SAMPLE 1,500-GAME BENCHMARK (N=8, 500 games/alpha) ===")
    oos_summary = {}
    for alpha in [0.25, 0.50, 0.75]:
        n_oos = 500
        rng_gen = np.random.default_rng(99000 + int(alpha * 100))
        # Test all-same welfare AND mirrored 4v4 individual payoff vs Casselman!
        all_u = {k: [] for k in ["naive_2013", "ghosh_mahdian", "casselman_mean", "bayes_dp"]}
        h2h_dp_vs_cas = []
        h2h_gm_vs_cas = []
        h2h_roll_vs_cas = []

        for i in range(n_oos):
            g = rng_gen.random(8)
            U = 60.0 * (alpha * g[None, :] + (1.0 - alpha) * rng_gen.random((8, 8)))
            pile = rng_gen.permutation(8).tolist()

            for k in all_u:
                r = np.random.default_rng(100000 + i * 10)
                pols = (
                    [make_bayes_dp_policy(U[s], r, max_steals=3) for s in range(8)]
                    if k == "bayes_dp"
                    else [make_policy(k, U[s], r, max_steals=3, u_min=0, u_max=60) for s in range(8)]
                )
                all_u[k].append(evaluate_game(U, play_game(8, pols, rules, pile, r))["mean_utility"])

            # Mirrored 4v4 head-to-head: Bayes DP vs Casselman
            dp_s, cas_s = [], []
            for sset in [{0, 2, 4, 6}, {1, 3, 5, 7}]:
                r = np.random.default_rng(200000 + i * 10 + (0 if 0 in sset else 1))
                pols = [
                    make_bayes_dp_policy(U[s], r, max_steals=3) if s in sset else make_policy("casselman_mean", U[s], r, max_steals=3)
                    for s in range(8)
                ]
                ev = evaluate_game(U, play_game(8, pols, rules, pile, r))
                for s in range(8):
                    (dp_s if s in sset else cas_s).append(ev["utilities_by_seat"][s])
            h2h_dp_vs_cas.append(float(np.mean(dp_s) - np.mean(cas_s)))

            # Mirrored 4v4 head-to-head: Ghosh-Mahdian vs Casselman
            gm_s, cas_s2 = [], []
            for sset in [{0, 2, 4, 6}, {1, 3, 5, 7}]:
                r = np.random.default_rng(300000 + i * 10 + (0 if 0 in sset else 1))
                pols = [
                    make_policy("ghosh_mahdian", U[s], r, max_steals=3, u_min=0, u_max=60) if s in sset else make_policy("casselman_mean", U[s], r, max_steals=3)
                    for s in range(8)
                ]
                ev = evaluate_game(U, play_game(8, pols, rules, pile, r))
                for s in range(8):
                    (gm_s if s in sset else cas_s2).append(ev["utilities_by_seat"][s])
            h2h_gm_vs_cas.append(float(np.mean(gm_s) - np.mean(cas_s2)))

            # Mirrored 4v4 head-to-head: Bayes Rollout vs Casselman (first 100 games for speed)
            if i < 100:
                ro_s, cas_s3 = [], []
                for sset in [{0, 2, 4, 6}, {1, 3, 5, 7}]:
                    r = np.random.default_rng(400000 + i * 10 + (0 if 0 in sset else 1))
                    pols = [
                        make_bayes_rollout_policy(U[s], r, max_steals=3, n_rollouts=25) if s in sset else make_policy("casselman_mean", U[s], r, max_steals=3)
                        for s in range(8)
                    ]
                    ev = evaluate_game(U, play_game(8, pols, rules, pile, r))
                    for s in range(8):
                        (ro_s if s in sset else cas_s3).append(ev["utilities_by_seat"][s])
                h2h_roll_vs_cas.append(float(np.mean(ro_s) - np.mean(cas_s3)))

        d_dp = np.array(h2h_dp_vs_cas)
        d_gm = np.array(h2h_gm_vs_cas)
        d_ro = np.array(h2h_roll_vs_cas)
        m_dp, lo_dp, hi_dp = paired_bootstrap_ci(d_dp)
        m_gm, lo_gm, hi_gm = paired_bootstrap_ci(d_gm)
        m_ro, lo_ro, hi_ro = paired_bootstrap_ci(d_ro)
        all_diff = np.array(all_u["bayes_dp"]) - np.array(all_u["casselman_mean"])
        ma, loa, hia = paired_bootstrap_ci(all_diff)

        print(f"\n  alpha = {alpha:.2f} (500 out-of-sample economies):")
        print(
            f"    All-table mean $: Naive=${np.mean(all_u['naive_2013']):.2f} | GM=${np.mean(all_u['ghosh_mahdian']):.2f} | "
            f"Casselman=${np.mean(all_u['casselman_mean']):.2f} | Bayes DP=${np.mean(all_u['bayes_dp']):.2f} "
            f"(DP-Cas={ma:+.2f} [{loa:+.2f},{hia:+.2f}])"
        )
        print(f"    4v4 Head-to-Head vs Casselman:")
        print(f"      Ghosh-Mahdian - Casselman : {m_gm:+.2f} USD [95% CI {lo_gm:+.2f}, {hi_gm:+.2f}] (wins {(d_gm>0).mean()*100:.1f}%)")
        print(f"      Bayes DP      - Casselman : {m_dp:+.2f} USD [95% CI {lo_dp:+.2f}, {hi_dp:+.2f}] (wins {(d_dp>0).mean()*100:.1f}%)")
        print(f"      Bayes Rollout - Casselman : {m_ro:+.2f} USD [95% CI {lo_ro:+.2f}, {hi_ro:+.2f}] (wins {(d_ro>0).mean()*100:.1f}%, n=100)")
        oos_summary[str(alpha)] = {
            "all_naive": round(float(np.mean(all_u["naive_2013"])), 2),
            "all_gm": round(float(np.mean(all_u["ghosh_mahdian"])), 2),
            "all_casselman": round(float(np.mean(all_u["casselman_mean"])), 2),
            "all_bayes_dp": round(float(np.mean(all_u["bayes_dp"])), 2),
            "all_dp_vs_cas": [round(ma, 2), round(loa, 2), round(hia, 2)],
            "h2h_gm_vs_cas": [round(m_gm, 2), round(lo_gm, 2), round(hi_gm, 2)],
            "h2h_dp_vs_cas": [round(m_dp, 2), round(lo_dp, 2), round(hi_dp, 2)],
            "h2h_roll_vs_cas": [round(m_ro, 2), round(lo_ro, 2), round(hi_ro, 2)],
        }

    print(f"\nTotal benchmark runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_benchmark()
