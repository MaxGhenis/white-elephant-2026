"""Canonical EB-OPT (Bayesian-inspired shrinkage + option-value + smart freeze-locking)
and large-sample reproducible evaluation including freeze-lock & updating ablations.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from baselines import make_policy
from engine import GameRules, GameStateView, PolicyFn, evaluate_game, play_game
from stats_utils import paired_bootstrap_ci

ROOT = Path(__file__).resolve().parent
STUDY_DIR = ROOT / "study_v2"


def make_eb_opt_policy(
    U_row: np.ndarray,
    max_steals: int = 3,
    prior_mean: float | None = 30.0,
    brought_gid: int | None = None,
    kappa: float = 1.5,
    c_opt: float = 0.28,
    c_freeze: float = 0.25,
    c_heat: float = 0.12,
    fixed_mu_only: bool = False,
    social_cost: float = 0.0,
) -> PolicyFn:
    """Canonical EB-OPT shrinkage heuristic (shared by paper, benchmarks, and web/sim.js).

    Uses only legal private information:
    - Opened gifts' valuations U_row[g] for g in opened_ids
    - Optional known budget/population mean prior_mean (shrunk with weight kappa), OR
      if prior_mean is None, shrinks toward the player's own brought gift (weight 1)
      until opened (building on Casselman's Strategy 7).
    - Steal counts and finite max_steals cap (smart freeze-locking when max_steals < 999).

    Ablation toggles:
    - c_freeze=0.0, c_heat=0.0 disables freeze-locking & steal-count heat adjustments.
    - fixed_mu_only=True holds mu_hat = prior_mean (disabling empirical-mean updating).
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
            mu_hat = float(prior_mean) if fixed_mu_only else (kappa * prior_mean + k * float(opened_vals.mean())) / (kappa + k)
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
                score = v + c_freeze * sigma_hat if v >= mu_hat else v - c_freeze * sigma_hat * frac_left
            elif max_steals < 999:
                score = v - (c_heat * sigma_hat * (st / max_steals) if v >= mu_hat else 0.0)
            else:
                score = v
            if score > best_score:
                best_score = score
                best_g = g

        return ("steal", best_g, "", "") if best_g is not None else ("open", None, "", "")

    return policy


def run_evaluation(n_oos: int = 5000) -> dict:
    """Reproducible evaluation of EB-OPT vs strict Casselman, fixed $30 prior, and ablations.
    Uses n_oos=5000 economies per consensus regime (10,000 mirrored games per head-to-head cell).
    """
    t0 = time.time()
    rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
    econs = json.loads((STUDY_DIR / "economies.json").read_text())

    # 1. Exact-pile performance on the 30 study economies (separate RNGs for policy vs brought gift!)
    econ_30 = {}
    for sname in ["naive_2013", "ghosh_mahdian", "casselman_mean", "casselman_mean_ge", "fixed_mean", "eb_opt_prior", "eb_opt_zero"]:
        us, ss, sts = [], [], []
        for econ in econs:
            U = np.array(econ["U"], dtype=float)
            rng_pol = np.random.default_rng(7000 + econ["economy_id"])
            rng_brought = np.random.default_rng(17000 + econ["economy_id"])
            brought = rng_brought.permutation(8).tolist()
            if sname == "eb_opt_prior":
                pols = [make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0) for s in range(8)]
            elif sname == "eb_opt_zero":
                pols = [make_eb_opt_policy(U[s], max_steals=3, prior_mean=None, brought_gid=brought[s]) for s in range(8)]
            else:
                pols = [make_policy(sname, U[s], rng_pol, max_steals=3, u_min=0.0, u_max=60.0) for s in range(8)]
            res = play_game(8, pols, rules, econ["pile"], rng_pol)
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

    # 2. Large-sample out-of-sample 4v4 mirrored head-to-head + full isolated ablations
    oos = {}
    for alpha in [0.25, 0.50, 0.75]:
        rng_gen = np.random.default_rng(20261200 + int(round(alpha * 100)))
        all_u = {
            k: []
            for k in [
                "casselman_mean",
                "fixed_mean",
                "eb_opt_prior",
                "eb_opt_zero",
                "fixed_opt_only",
                "fixed_freeze_only",
                "fixed_freeze_heat",
                "fixed_opt_freeze_heat",
            ]
        }
        h2h = {
            "eb_vs_cas": [],
            "eb_vs_fixed": [],
            "fixed_vs_cas": [],
            "ebz_vs_cas": [],
            "eb_nofreeze_only_vs_fixed": [],
            "eb_freeze_only_contrib": [],
            "eb_nofreeze_heat_vs_fixed": [],
            "eb_freeze_heat_contrib": [],
            "fixed_opt_only_vs_fixed": [],
            "fixed_freeze_only_vs_fixed": [],
            "fixed_freeze_heat_vs_fixed": [],
            "fixed_opt_freeze_heat_vs_fixed": [],
            "fixed_inc_freeze_heat_given_opt": [],
            "fixed_opt_freeze_heat_vs_eb": [],
        }

        for i in range(n_oos):
            g = rng_gen.random(8)
            U = 60.0 * (alpha * g[None, :] + (1.0 - alpha) * rng_gen.random((8, 8)))
            pile = rng_gen.permutation(8).tolist()
            brought = rng_gen.permutation(8).tolist()

            def build(k, s, r):
                if k == "eb_opt_prior":
                    return make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0)
                if k == "eb_opt_zero":
                    return make_eb_opt_policy(U[s], max_steals=3, prior_mean=None, brought_gid=brought[s])
                if k == "eb_opt_no_freeze_only":
                    return make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0, c_freeze=0.0, c_heat=0.12)
                if k == "eb_opt_no_freeze_heat":
                    return make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0, c_freeze=0.0, c_heat=0.0)
                if k == "fixed_opt_only":
                    return make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0, fixed_mu_only=True, c_opt=0.28, c_freeze=0.0, c_heat=0.0)
                if k == "fixed_freeze_only":
                    return make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0, fixed_mu_only=True, c_opt=0.0, c_freeze=0.25, c_heat=0.0)
                if k == "fixed_freeze_heat":
                    return make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0, fixed_mu_only=True, c_opt=0.0, c_freeze=0.25, c_heat=0.12)
                if k == "fixed_opt_freeze_heat":
                    return make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0, fixed_mu_only=True, c_opt=0.28, c_freeze=0.25, c_heat=0.12)
                return make_policy(k, U[s], r, max_steals=3, u_min=0.0, u_max=60.0)

            for k in all_u:
                r = np.random.default_rng(100000 + i)
                pols = [build(k, s, r) for s in range(8)]
                all_u[k].append(evaluate_game(U, play_game(8, pols, rules, pile, r))["mean_utility"])

            def mirrored_4v4(ka, kb, seed_base):
                sa, sb = [], []
                for idx_set, sset in enumerate([{0, 2, 4, 6}, {1, 3, 5, 7}]):
                    r = np.random.default_rng(seed_base + i * 2 + idx_set)
                    pols = [build(ka if s in sset else kb, s, r) for s in range(8)]
                    ev = evaluate_game(U, play_game(8, pols, rules, pile, r))
                    for s in range(8):
                        (sa if s in sset else sb).append(ev["utilities_by_seat"][s])
                return float(np.mean(sa) - np.mean(sb))

            d_eb_fix = mirrored_4v4("eb_opt_prior", "fixed_mean", 200000)
            d_nf_only = mirrored_4v4("eb_opt_no_freeze_only", "fixed_mean", 200000)
            d_nf_heat = mirrored_4v4("eb_opt_no_freeze_heat", "fixed_mean", 200000)
            d_f_opt = mirrored_4v4("fixed_opt_only", "fixed_mean", 700000)
            d_f_frz = mirrored_4v4("fixed_freeze_only", "fixed_mean", 700000)
            d_f_fh = mirrored_4v4("fixed_freeze_heat", "fixed_mean", 700000)
            d_f_all = mirrored_4v4("fixed_opt_freeze_heat", "fixed_mean", 700000)

            h2h["eb_vs_cas"].append(mirrored_4v4("eb_opt_prior", "casselman_mean", 300000))
            h2h["eb_vs_fixed"].append(d_eb_fix)
            h2h["eb_nofreeze_only_vs_fixed"].append(d_nf_only)
            h2h["eb_freeze_only_contrib"].append(d_eb_fix - d_nf_only)
            h2h["eb_nofreeze_heat_vs_fixed"].append(d_nf_heat)
            h2h["eb_freeze_heat_contrib"].append(d_eb_fix - d_nf_heat)
            h2h["fixed_vs_cas"].append(mirrored_4v4("fixed_mean", "casselman_mean", 400000))
            h2h["ebz_vs_cas"].append(mirrored_4v4("eb_opt_zero", "casselman_mean", 500000))
            h2h["fixed_opt_only_vs_fixed"].append(d_f_opt)
            h2h["fixed_freeze_only_vs_fixed"].append(d_f_frz)
            h2h["fixed_freeze_heat_vs_fixed"].append(d_f_fh)
            h2h["fixed_opt_freeze_heat_vs_fixed"].append(d_f_all)
            h2h["fixed_inc_freeze_heat_given_opt"].append(d_f_all - d_f_opt)
            h2h["fixed_opt_freeze_heat_vs_eb"].append(mirrored_4v4("fixed_opt_freeze_heat", "eb_opt_prior", 600000))

        def summ(arr):
            a = np.array(arr)
            m = float(a.mean())
            se = float(a.std(ddof=1) / np.sqrt(len(a)))
            return {"mean": round(m, 3), "se": round(se, 3), "lo": round(m - 1.96 * se, 3), "hi": round(m + 1.96 * se, 3)}

        oos[f"{alpha:.2f}"] = {
            "n_economies": n_oos,
            "n_mirrored_games_per_cell": 2 * n_oos,
            "all_same": {k: round(float(np.mean(v)), 2) for k, v in all_u.items()},
            "all_same_eb_vs_cas": summ(np.array(all_u["eb_opt_prior"]) - np.array(all_u["casselman_mean"])),
            "all_same_eb_vs_fixed": summ(np.array(all_u["eb_opt_prior"]) - np.array(all_u["fixed_mean"])),
            "all_same_fixed_opt_freeze_vs_fixed": summ(np.array(all_u["fixed_opt_freeze_heat"]) - np.array(all_u["fixed_mean"])),
            "h2h": {k: summ(v) for k, v in h2h.items()},
        }

    out = {
        "date": "2026-12-22",
        "n_oos_economies": n_oos,
        "econ_30": {k: {kk: vv for kk, vv in v.items() if kk != "per_economy"} for k, v in econ_30.items()},
        "pair_30": pair_30,
        "oos": oos,
        "runtime_sec": round(time.time() - t0, 1),
    }
    out_path = STUDY_DIR / "eb_opt_eval.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_evaluation()
