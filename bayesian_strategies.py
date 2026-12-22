"""Canonical EB-OPT (Empirical-Bayes Option-Value with Smart Freeze-Locking) strategy
and reproducible out-of-sample / 30-economy / Prisoner's Dilemma sweep evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from baselines import make_policy
from engine import GameRules, GameStateView, PolicyFn, evaluate_game, play_game
from study_v2 import paired_bootstrap_ci

ROOT = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026")
STUDY_DIR = ROOT / "study_v2"


def make_eb_opt_policy(
    U_row: np.ndarray,
    max_steals: int = 3,
    prior_mean: float | None = 30.0,
    brought_gid: int | None = None,
    kappa: float = 1.5,
    c_opt: float = 0.28,
    c_freeze: float = 0.25,
    social_cost: float = 0.0,
) -> PolicyFn:
    """Canonical EB-OPT strategy (shared by paper, benchmarks, and web/sim.js).

    Uses only legal private information:
    - Opened gifts' valuations U_row[g] for g in opened_ids
    - Optional known budget/population mean prior_mean (shrunk with weight kappa), OR
      if prior_mean is None, shrinks toward the player's own brought gift (weight 1)
      until opened (inspired by Casselman's Strategy 7).
    - Steal counts and finite max_steals cap (smart freeze-locking when max_steals < 999).
    """
    n = len(U_row)

    def policy(view: GameStateView) -> tuple[str, int | None, str, str]:
        if view.is_player1_bonus_turn:
            my_g = next(g.gift_id for g in view.gifts if g.owner == view.seat)
            if not view.stealable_ids:
                return ("keep", my_g, "", "")
            bg = max(view.stealable_ids, key=lambda g: U_row[g])
            return ("steal", bg, "", "") if U_row[bg] > U_row[my_g] + social_cost else ("keep", my_g, "", "")

        if not view.stealable_ids:
            return ("open", None, "", "")

        opened_vals = np.array([U_row[g] for g in view.opened_ids], dtype=float)
        k = len(opened_vals)
        if prior_mean is not None:
            mu_hat = (kappa * prior_mean + k * float(opened_vals.mean())) / (kappa + k)
            base_vals = np.append(opened_vals, [prior_mean])
        elif brought_gid is not None and brought_gid not in view.opened_ids:
            bv = float(U_row[brought_gid])
            mu_hat = (1.0 * bv + k * float(opened_vals.mean())) / (1.0 + k)
            base_vals = np.append(opened_vals, [bv])
        else:
            mu_hat = float(opened_vals.mean())
            base_vals = opened_vals

        sigma_hat = float(np.std(base_vals, ddof=1)) if len(base_vals) >= 2 else max(1e-6, 0.30 * abs(mu_hat))
        frac_left = (len(view.unopened_ids) - 1) / max(1, n - 1)
        thresh = mu_hat - c_opt * sigma_hat * frac_left + social_cost

        best_g, best_score = None, thresh
        for g in view.stealable_ids:
            v = float(U_row[g])
            st = view.gifts[g].steals
            if max_steals < 999 and st == max_steals - 1:
                score = v + c_freeze * sigma_hat if v >= mu_hat else v - 0.25 * sigma_hat * frac_left
            elif max_steals < 999:
                score = v - (0.12 * sigma_hat * (st / max_steals) if v >= mu_hat else 0.0)
            else:
                score = v
            if score > best_score:
                best_score = score
                best_g = g

        return ("steal", best_g, "", "") if best_g is not None else ("open", None, "", "")

    return policy


def run_evaluation() -> dict:
    """Reproducible evaluation of EB-OPT vs strict Casselman, fixed $30 prior, and LLMs.
    Saves full JSON to study_v2/eb_opt_eval.json so every paper number is script-backed.
    """
    t0 = time.time()
    rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
    econs = json.loads((STUDY_DIR / "economies.json").read_text())

    # 1. All-same-strategy performance on the exact 30 economies (same box piles as LLMs)
    econ_30 = {}
    for sname in ["naive_2013", "ghosh_mahdian", "casselman_mean", "casselman_mean_ge", "fixed_mean", "eb_opt_prior", "eb_opt_zero"]:
        us, ss, sts = [], [], []
        for econ in econs:
            U = np.array(econ["U"], dtype=float)
            rng = np.random.default_rng(7000 + econ["economy_id"])
            brought = rng.permutation(8).tolist()
            if sname == "eb_opt_prior":
                pols = [make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0) for s in range(8)]
            elif sname == "eb_opt_zero":
                pols = [make_eb_opt_policy(U[s], max_steals=3, prior_mean=None, brought_gid=brought[s]) for s in range(8)]
            else:
                pols = [make_policy(sname, U[s], rng, max_steals=3, u_min=0.0, u_max=60.0) for s in range(8)]
            res = play_game(8, pols, rules, econ["pile"], rng)
            ev = evaluate_game(U, res)
            us.append(ev["mean_utility"])
            ss.append(ev["surplus_captured"])
            sts.append(ev["total_steals"])
        arr = np.array(us)
        econ_30[sname] = {
            "all": round(float(arr.mean()), 2),
            "low_consensus": round(float(arr[:15].mean()), 2),
            "high_consensus": round(float(arr[15:].mean()), 2),
            "surplus_all_pct": round(float(np.mean(ss) * 100), 1),
            "steals_all": round(float(np.mean(sts)), 2),
            "per_economy": [round(float(x), 4) for x in arr],
        }

    # Paired bootstrap diffs on the 30 economies
    pair_30 = {}
    eb_arr = np.array(econ_30["eb_opt_prior"]["per_economy"])
    for ref in ["casselman_mean", "casselman_mean_ge", "fixed_mean"]:
        r_arr = np.array(econ_30[ref]["per_economy"])
        for reg_k, sl in [("all", slice(0, 30)), ("low", slice(0, 15)), ("high", slice(15, 30))]:
            d = eb_arr[sl] - r_arr[sl]
            m, lo, hi = paired_bootstrap_ci(d)
            pair_30[f"eb_opt_vs_{ref}_{reg_k}"] = {
                "mean": round(m, 2),
                "lo": round(lo, 2),
                "hi": round(hi, 2),
                "wins": int((d > 1e-9).sum()),
                "ties": int((np.abs(d) <= 1e-9).sum()),
                "losses": int((d < -1e-9).sum()),
            }

    # 2. Out-of-sample 4v4 mirrored head-to-head + all-same welfare (seed 888888, 500 economies per alpha)
    oos = {}
    for alpha in [0.25, 0.50, 0.75]:
        n_oos = 500
        rng_gen = np.random.default_rng(888888 + int(round(alpha * 100)))
        all_u = {k: [] for k in ["casselman_mean", "fixed_mean", "eb_opt_prior", "eb_opt_zero"]}
        h2h_eb_vs_cas = []
        h2h_eb_vs_fixed = []
        h2h_fixed_vs_cas = []
        h2h_ebz_vs_cas = []

        for i in range(n_oos):
            g = rng_gen.random(8)
            U = 60.0 * (alpha * g[None, :] + (1.0 - alpha) * rng_gen.random((8, 8)))
            pile = rng_gen.permutation(8).tolist()
            brought = rng_gen.permutation(8).tolist()

            for k in all_u:
                r = np.random.default_rng(100000 + i * 10)
                if k == "eb_opt_prior":
                    pols = [make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0) for s in range(8)]
                elif k == "eb_opt_zero":
                    pols = [make_eb_opt_policy(U[s], max_steals=3, prior_mean=None, brought_gid=brought[s]) for s in range(8)]
                else:
                    pols = [make_policy(k, U[s], r, max_steals=3, u_min=0.0, u_max=60.0) for s in range(8)]
                all_u[k].append(evaluate_game(U, play_game(8, pols, rules, pile, r))["mean_utility"])

            def mirrored_4v4(make_a, make_b, seed_base):
                sa, sb = [], []
                for idx_set, sset in enumerate([{0, 2, 4, 6}, {1, 3, 5, 7}]):
                    r = np.random.default_rng(seed_base + i * 10 + idx_set)
                    pols = [make_a(s, r) if s in sset else make_b(s, r) for s in range(8)]
                    ev = evaluate_game(U, play_game(8, pols, rules, pile, r))
                    for s in range(8):
                        (sa if s in sset else sb).append(ev["utilities_by_seat"][s])
                return float(np.mean(sa) - np.mean(sb))

            h2h_eb_vs_cas.append(
                mirrored_4v4(
                    lambda s, r: make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0),
                    lambda s, r: make_policy("casselman_mean", U[s], r, max_steals=3, u_min=0.0, u_max=60.0),
                    200000,
                )
            )
            h2h_eb_vs_fixed.append(
                mirrored_4v4(
                    lambda s, r: make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0),
                    lambda s, r: make_policy("fixed_mean", U[s], r, max_steals=3, u_min=0.0, u_max=60.0),
                    300000,
                )
            )
            h2h_fixed_vs_cas.append(
                mirrored_4v4(
                    lambda s, r: make_policy("fixed_mean", U[s], r, max_steals=3, u_min=0.0, u_max=60.0),
                    lambda s, r: make_policy("casselman_mean", U[s], r, max_steals=3, u_min=0.0, u_max=60.0),
                    400000,
                )
            )
            h2h_ebz_vs_cas.append(
                mirrored_4v4(
                    lambda s, r: make_eb_opt_policy(U[s], max_steals=3, prior_mean=None, brought_gid=brought[s]),
                    lambda s, r: make_policy("casselman_mean", U[s], r, max_steals=3, u_min=0.0, u_max=60.0),
                    500000,
                )
            )

        def summ(arr):
            a = np.array(arr)
            m, lo, hi = paired_bootstrap_ci(a)
            return {"mean": round(m, 2), "lo": round(lo, 2), "hi": round(hi, 2), "se": round(float(a.std(ddof=1) / np.sqrt(len(a))), 3)}

        oos[f"{alpha:.2f}"] = {
            "n_economies": n_oos,
            "all_same": {k: round(float(np.mean(v)), 2) for k, v in all_u.items()},
            "all_same_eb_vs_cas": summ(np.array(all_u["eb_opt_prior"]) - np.array(all_u["casselman_mean"])),
            "all_same_eb_vs_fixed": summ(np.array(all_u["eb_opt_prior"]) - np.array(all_u["fixed_mean"])),
            "h2h_eb_vs_cas": summ(h2h_eb_vs_cas),
            "h2h_eb_vs_fixed": summ(h2h_eb_vs_fixed),
            "h2h_fixed_vs_cas": summ(h2h_fixed_vs_cas),
            "h2h_ebz_vs_cas": summ(h2h_ebz_vs_cas),
        }

    # 3. Prisoner's Dilemma sweep (varying c_opt from -0.50 patient to +0.50 aggressive at alpha=0.25, n=500)
    rng_pd = np.random.default_rng(888900)
    pd_sweep = []
    pd_econs = []
    for _ in range(500):
        g = rng_pd.random(8)
        U = 60.0 * (0.25 * g[None, :] + 0.75 * rng_pd.random((8, 8)))
        pile = rng_pd.permutation(8).tolist()
        pd_econs.append((U, pile))

    for c_opt_val in [-0.50, -0.25, 0.0, 0.28, 0.50]:
        coll_diff, h2h_diff = [], []
        for i, (U, pile) in enumerate(pd_econs):
            r1 = np.random.default_rng(600000 + i)
            u_pol = evaluate_game(U, play_game(8, [make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0, c_opt=c_opt_val) for s in range(8)], rules, pile, r1))["mean_utility"]
            u_cas = evaluate_game(U, play_game(8, [make_policy("casselman_mean", U[s], r1, max_steals=3, u_min=0.0, u_max=60.0) for s in range(8)], rules, pile, r1))["mean_utility"]
            coll_diff.append(u_pol - u_cas)

            sa, sb = [], []
            for idx_set, sset in enumerate([{0, 2, 4, 6}, {1, 3, 5, 7}]):
                r2 = np.random.default_rng(700000 + i * 2 + idx_set)
                pols = [
                    make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0, c_opt=c_opt_val)
                    if s in sset
                    else make_policy("casselman_mean", U[s], r2, max_steals=3, u_min=0.0, u_max=60.0)
                    for s in range(8)
                ]
                ev = evaluate_game(U, play_game(8, pols, rules, pile, r2))
                for s in range(8):
                    (sa if s in sset else sb).append(ev["utilities_by_seat"][s])
            h2h_diff.append(float(np.mean(sa) - np.mean(sb)))
        mc, loc, hic = paired_bootstrap_ci(np.array(coll_diff))
        mh, loh, hih = paired_bootstrap_ci(np.array(h2h_diff))
        pd_sweep.append(
            {
                "c_opt": c_opt_val,
                "collective_vs_cas": [round(mc, 2), round(loc, 2), round(hic, 2)],
                "h2h_vs_cas": [round(mh, 2), round(loh, 2), round(hih, 2)],
            }
        )

    out = {
        "date": "2026-12-22",
        "econ_30": {k: {kk: vv for kk, vv in v.items() if kk != "per_economy"} for k, v in econ_30.items()},
        "pair_30": pair_30,
        "oos_500": oos,
        "prisoners_dilemma_alpha25": pd_sweep,
        "runtime_sec": round(time.time() - t0, 1),
    }
    out_path = STUDY_DIR / "eb_opt_eval.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_evaluation()
