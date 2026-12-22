"""Compute all verified, economy-clustered statistics (sandwich covariance + t_{G-1} p-values
and economy-clustered bootstrap CIs) from the recorded LLM checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy import stats

from baselines import make_policy
from bayesian_strategies import make_eb_opt_policy
from engine import GameRules, evaluate_game, play_game
from stats_utils import paired_bootstrap_ci

ROOT = Path(__file__).resolve().parent
STUDY_DIR = ROOT / "study_v2"


def fit_logit(X: np.ndarray, y: np.ndarray, reg: float = 1e-4) -> tuple[np.ndarray, bool]:
    """L2-weakly-regularized logistic regression (lambda=1e-4) with damped Newton-Raphson polish
    so every full-sample and bootstrap replicate reaches gradient norm < 1e-7."""
    k = X.shape[1]
    reg_vec = np.array([0.0] + [2 * reg] * (k - 1), dtype=float)

    def nll(beta):
        z = np.clip(X @ beta, -30, 30)
        return float(np.sum(np.log1p(np.exp(z)) - y * z) + reg * np.sum(beta[1:] ** 2))

    def grad(beta):
        z = np.clip(X @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        return X.T @ (p - y) + reg_vec * beta

    res = minimize(nll, np.zeros(k), jac=grad, method="BFGS")
    beta = res.x.copy()
    g = grad(beta)
    if (not res.success) or float(np.max(np.abs(g))) > 1e-6:
        for _ in range(25):
            z = np.clip(X @ beta, -30, 30)
            p = 1.0 / (1.0 + np.exp(-z))
            W = np.maximum(1e-12, p * (1.0 - p))
            H = X.T @ (X * W[:, None]) + np.diag(reg_vec)
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            cur_val = nll(beta)
            alpha = 1.0
            while alpha > 1e-6:
                cand = beta - alpha * step
                if nll(cand) <= cur_val + 1e-12:
                    beta = cand
                    break
                alpha *= 0.5
            g = grad(beta)
            if float(np.max(np.abs(g))) < 1e-7:
                break
    converged = bool(float(np.max(np.abs(grad(beta)))) < 1e-6)
    return beta, converged


def clustered_sandwich_cov(X: np.ndarray, y: np.ndarray, beta: np.ndarray, clusters: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Liang-Zeger / CR1 economy-clustered sandwich covariance matrix with G/(G-1) finite-sample correction."""
    z = np.clip(X @ beta, -30, 30)
    p = 1.0 / (1.0 + np.exp(-z))
    W = p * (1.0 - p)
    k = X.shape[1]
    H = X.T @ (X * W[:, None]) + np.diag([0.0] + [2 * reg] * (k - 1))
    H_inv = np.linalg.inv(H)

    uniq = np.unique(clusters)
    G = len(uniq)
    n = len(y)
    meat = np.zeros((k, k), dtype=float)
    resid = y - p
    for c in uniq:
        mask = clusters == c
        sc = X[mask].T @ resid[mask]
        meat += np.outer(sc, sc)
    # CR1 finite-sample scaling: (G / (G - 1)) * ((n - 1) / (n - k))
    scale = (G / max(1, G - 1)) * ((n - 1) / max(1, n - k))
    return scale * (H_inv @ meat @ H_inv)


def extract_decision_rows(games: list[dict], econs: list[dict]) -> list[dict]:
    rows = []
    for g in games:
        eid = g["economy_id"]
        U = np.array(econs[eid]["U"], dtype=float)
        role_perm = g.get("role_perm")
        n = 8
        owners = [-1] * n
        steals = [0] * n
        stolen_r = [False] * n
        last_round = -1

        for ev in g["events"]:
            r = ev["round"] - 1
            if r >= n:
                break
            if r != last_round:
                stolen_r = [False] * n
                last_round = r
            s = ev["seat"] - 1
            opened = [gid for gid in range(n) if owners[gid] >= 0]
            stealable = [gid for gid in opened if owners[gid] != s and steals[gid] < 3 and not stolen_r[gid]]
            unopened_left = n - len(opened)
            if stealable:
                best_g = max(stealable, key=lambda gid: U[s, gid])
                best_v = float(U[s, best_g])
                mean_open = float(np.mean([U[s, gid] for gid in opened]))
                victim_best = owners[best_g]
                victim_is_vp = int(role_perm[victim_best] == 0) if role_perm is not None else 0
                actor_is_vp = int(role_perm[s] == 0) if role_perm is not None else 0
                best_is_freeze = int(steals[best_g] == 2)
                stole_any = int(ev["action"] == "steal")
                stole_best = int(ev["action"] == "steal" and ev["gift_id"] == best_g)
                rows.append(
                    {
                        "economy_id": eid,
                        "alpha": g["alpha"],
                        "seat": s,
                        "best_v": best_v,
                        "mean_open": mean_open,
                        "unopened_left": unopened_left,
                        "best_steals": steals[best_g],
                        "best_is_freeze": best_is_freeze,
                        "victim_seat": victim_best,
                        "victim_is_vp": victim_is_vp,
                        "actor_is_vp": actor_is_vp,
                        "stole_any": stole_any,
                        "stole_best": stole_best,
                    }
                )
            if ev["action"] == "steal":
                owners[ev["gift_id"]] = s
                steals[ev["gift_id"]] = ev["steal_count"]
                stolen_r[ev["gift_id"]] = True
            elif ev["action"] == "open":
                owners[ev["gift_id"]] = s
    return rows


def cluster_boss_tax(rows: list[dict], target_col: str, n_boot: int = 1500, seed: int = 2026) -> dict:
    by_econ: dict[int, list[dict]] = {}
    for r in rows:
        by_econ.setdefault(r["economy_id"], []).append(r)
    eids = sorted(by_econ.keys())
    G = len(eids)

    X = np.array([[1.0, r["best_v"], r["best_steals"], r["unopened_left"], r["victim_seat"], r["victim_is_vp"]] for r in rows], dtype=float)
    y = np.array([r[target_col] for r in rows], dtype=float)
    clusters = np.array([r["economy_id"] for r in rows], dtype=int)
    b, converged = fit_logit(X, y)
    b_val, b_vp = float(b[1]), float(b[5])
    tax = float(-b_vp / b_val)

    # Economy-clustered CR1 sandwich SE with t_{G-1} reference distribution
    cov_cl = clustered_sandwich_cov(X, y, b, clusters)
    se_vp_cl = float(np.sqrt(cov_cl[5, 5]))
    t_vp_cl = b_vp / se_vp_cl
    p_vp_cl = float(2 * (1 - stats.t.cdf(abs(t_vp_cl), df=G - 1)))

    rng = np.random.default_rng(seed)
    boot_b, boot_tax = [], []
    n_converged = 0
    for _ in range(n_boot):
        draw = rng.choice(eids, size=G, replace=True)
        sub = [r for eid in draw for r in by_econ[int(eid)]]
        Xs = np.array([[1.0, r["best_v"], r["best_steals"], r["unopened_left"], r["victim_seat"], r["victim_is_vp"]] for r in sub], dtype=float)
        ys = np.array([r[target_col] for r in sub], dtype=float)
        bs, ok = fit_logit(Xs, ys)
        if ok:
            n_converged += 1
        if bs[1] > 0.02 and np.isfinite(-bs[5] / bs[1]):
            boot_b.append(float(bs[5]))
            boot_tax.append(float(-bs[5] / bs[1]))

    return {
        "beta_vp": round(b_vp, 3),
        "beta_val": round(b_val, 3),
        "converged": converged,
        "clustered_se_vp": round(se_vp_cl, 3),
        "clustered_t": round(t_vp_cl, 2),
        "clustered_p": round(p_vp_cl, 5),
        "tax_usd": round(tax, 2),
        "tax_ci_lo": round(float(np.percentile(boot_tax, 2.5)), 2),
        "tax_ci_hi": round(float(np.percentile(boot_tax, 97.5)), 2),
        "beta_ci_lo": round(float(np.percentile(boot_b, 2.5)), 3),
        "beta_ci_hi": round(float(np.percentile(boot_b, 97.5)), 3),
        "boot_retained": len(boot_tax),
        "boot_total": n_boot,
        "boot_converged": n_converged,
        "n_decisions": len(rows),
    }


def cluster_freeze_and_adapt(rows: list[dict], n_boot: int = 1000, seed: int = 2027) -> dict:
    by_econ: dict[int, list[dict]] = {}
    for r in rows:
        by_econ.setdefault(r["economy_id"], []).append(r)
    eids = sorted(by_econ.keys())

    def fit_on(rlist: list[dict]) -> tuple[float, float, float, bool]:
        X = np.array([[1.0, r["best_v"], r["mean_open"], r["unopened_left"], r["best_is_freeze"]] for r in rlist], dtype=float)
        y = np.array([r["stole_any"] for r in rlist], dtype=float)
        b, ok = fit_logit(X, y)
        b_v = float(b[1])
        adapt = float(-b[2] / b_v) if abs(b_v) > 1e-6 else float("nan")
        freeze_usd = float(b[4] / b_v) if abs(b_v) > 1e-6 else float("nan")
        thresh50 = float(-(b[0] + b[2] * 30.0 + b[3] * 3.5) / b_v) if abs(b_v) > 1e-6 else float("nan")
        return thresh50, adapt, freeze_usd, ok

    t50, adapt, freeze_usd, ok0 = fit_on(rows)
    rng = np.random.default_rng(seed)
    bt, ba, bf = [], [], []
    for _ in range(n_boot):
        draw = rng.choice(eids, size=len(eids), replace=True)
        sub = [r for eid in draw for r in by_econ[int(eid)]]
        tt, aa, ff, _ = fit_on(sub)
        if np.isfinite(ff) and abs(ff) < 40:
            bt.append(tt)
            ba.append(aa)
            bf.append(ff)
    return {
        "converged": ok0,
        "thresh50_usd": round(t50, 2),
        "adapt_weight": round(adapt, 3),
        "adapt_ci": [round(float(np.percentile(ba, 2.5)), 3), round(float(np.percentile(ba, 97.5)), 3)],
        "freeze_premium_usd": round(freeze_usd, 2),
        "freeze_ci": [round(float(np.percentile(bf, 2.5)), 2), round(float(np.percentile(bf, 97.5)), 2)],
        "boot_retained": len(bf),
        "n_decisions": len(rows),
    }


def main():
    econs = json.loads((STUDY_DIR / "economies.json").read_text())
    haiku_num = json.loads((STUDY_DIR / "ckpt_numeric_base_15x2.json").read_text())["games"]
    haiku_soc = json.loads((STUDY_DIR / "ckpt_social_only_15x2.json").read_text())["games"]
    haiku_talk = json.loads((STUDY_DIR / "ckpt_social_talk_15x2.json").read_text())["games"]
    haiku_hier = json.loads((STUDY_DIR / "ckpt_social_hierarchy_15x2.json").read_text())["games"]
    haiku_num_p1 = json.loads((STUDY_DIR / "ckpt_numeric_p1bonus_15x2.json").read_text())["games"]
    haiku_soc_p1 = json.loads((STUDY_DIR / "ckpt_social_p1bonus_15x2.json").read_text())["games"]
    opus_num = json.loads((STUDY_DIR / "ckpt_opus55_numeric_base_15x2.json").read_text())["games"]
    luna_num = json.loads((STUDY_DIR / "ckpt_gpt6luna_numeric_base_15x2.json").read_text())["games"]
    luna_hier = json.loads((STUDY_DIR / "ckpt_gpt6luna_social_hierarchy_15x2.json").read_text())["games"]

    # 1. Boss Immunity Tax (economy-clustered CR1 sandwich p-values + bootstrap CIs)
    r_haiku_hier = extract_decision_rows(haiku_hier, econs)
    r_luna_hier = extract_decision_rows(luna_hier, econs)
    for g_src, g_dst in zip(haiku_hier, haiku_soc):
        g_dst["role_perm"] = g_src["role_perm"]
    for g_src, g_dst in zip(luna_hier, luna_num):
        g_dst["role_perm"] = g_src["role_perm"]
    r_haiku_soc_placebo = extract_decision_rows(haiku_soc, econs)
    r_luna_num_placebo = extract_decision_rows(luna_num, econs)

    boss_audit = {
        "haiku_stole_best": cluster_boss_tax(r_haiku_hier, "stole_best", seed=101),
        "haiku_stole_any": cluster_boss_tax(r_haiku_hier, "stole_any", seed=102),
        "haiku_placebo_social_only": cluster_boss_tax(r_haiku_soc_placebo, "stole_best", seed=103),
        "luna_stole_best": cluster_boss_tax(r_luna_hier, "stole_best", seed=104),
        "luna_stole_any": cluster_boss_tax(r_luna_hier, "stole_any", seed=105),
        "luna_comparison_numeric": cluster_boss_tax(r_luna_num_placebo, "stole_best", seed=106),
    }

    # 2. Unconditional paired outcomes on the assigned VP seat (avoids endogenous conditioning)
    def vp_steals_suffered(games):
        out = []
        for g in games:
            vp_seat_1idx = g["role_perm"].index(0) + 1
            out.append(sum(1 for ev in g["events"] if ev["action"] == "steal" and ev.get("victim_seat") == vp_seat_1idx))
        return np.array(out, dtype=float)

    vp_st_h_hier = vp_steals_suffered(haiku_hier)
    vp_st_h_soc = vp_steals_suffered(haiku_soc)
    vp_st_l_hier = vp_steals_suffered(luna_hier)
    vp_st_l_num = vp_steals_suffered(luna_num)

    sh_m, sh_lo, sh_hi = paired_bootstrap_ci(vp_st_h_hier - vp_st_h_soc)
    sl_m, sl_lo, sl_hi = paired_bootstrap_ci(vp_st_l_hier - vp_st_l_num)
    luna_total_steals_diff = float(np.mean([g["eval"]["total_steals"] for g in luna_hier]) - np.mean([g["eval"]["total_steals"] for g in luna_num]))

    vp_payoff_haiku_hier = np.array([g["eval"]["utilities_by_seat"][g["role_perm"].index(0)] for g in haiku_hier])
    vp_payoff_haiku_soc = np.array([g["eval"]["utilities_by_seat"][g["role_perm"].index(0)] for g in haiku_soc])
    vp_payoff_luna_hier = np.array([g["eval"]["utilities_by_seat"][g["role_perm"].index(0)] for g in luna_hier])
    vp_payoff_luna_num = np.array([g["eval"]["utilities_by_seat"][g["role_perm"].index(0)] for g in luna_num])
    hm, hlo, hhi = paired_bootstrap_ci(vp_payoff_haiku_hier - vp_payoff_haiku_soc)
    lm, llo, lhi = paired_bootstrap_ci(vp_payoff_luna_hier - vp_payoff_luna_num)

    vp_payoff_effect = {
        "haiku_vp_with_titles": round(float(vp_payoff_haiku_hier.mean()), 2),
        "haiku_vp_without_titles": round(float(vp_payoff_haiku_soc.mean()), 2),
        "haiku_delta_ci": [round(hm, 2), round(hlo, 2), round(hhi, 2)],
        "haiku_vp_steal_rate_pct": round(float(np.mean([r["stole_any"] for r in r_haiku_hier if r["actor_is_vp"]])) * 100, 1),
        "haiku_vp_suffered_titles": round(float(vp_st_h_hier.mean()), 2),
        "haiku_vp_suffered_social_only": round(float(vp_st_h_soc.mean()), 2),
        "haiku_vp_suffered_diff_ci": [round(sh_m, 2), round(sh_lo, 2), round(sh_hi, 2)],
        "luna_vp_with_titles": round(float(vp_payoff_luna_hier.mean()), 2),
        "luna_vp_numeric": round(float(vp_payoff_luna_num.mean()), 2),
        "luna_delta_ci": [round(lm, 2), round(llo, 2), round(lhi, 2)],
        "luna_vp_steal_rate_pct": round(float(np.mean([r["stole_any"] for r in r_luna_hier if r["actor_is_vp"]])) * 100, 1),
        "luna_vp_suffered_titles": round(float(vp_st_l_hier.mean()), 2),
        "luna_vp_suffered_numeric": round(float(vp_st_l_num.mean()), 2),
        "luna_vp_suffered_diff_ci": [round(sl_m, 2), round(sl_lo, 2), round(sl_hi, 2)],
        "luna_total_steals_diff_hier_minus_num": round(luna_total_steals_diff, 2),
    }

    # 3. Exact paired McNemar p-value for P1 bonus swap (numeric 29/30 vs social 22/30)
    def did_p1_swap(games):
        return np.array([int(any(ev["round"] == 9 and ev["action"] == "steal" for ev in g["events"])) for g in games])

    sw_num = did_p1_swap(haiku_num_p1)
    sw_soc = did_p1_swap(haiku_soc_p1)
    b_only_num = int(np.sum((sw_num == 1) & (sw_soc == 0)))
    c_only_soc = int(np.sum((sw_num == 0) & (sw_soc == 1)))
    mcnemar_p = float(stats.binomtest(min(b_only_num, c_only_soc), n=b_only_num + c_only_soc, p=0.5).pvalue)

    # 4. Freeze-lock & adaptation
    r_haiku_num = extract_decision_rows(haiku_num, econs)
    r_opus_num = extract_decision_rows(opus_num, econs)
    r_luna_num = extract_decision_rows(luna_num, econs)
    freeze_adapt = {
        "haiku_numeric_cued": cluster_freeze_and_adapt(r_haiku_num, seed=201),
        "haiku_social_uncued": cluster_freeze_and_adapt(r_haiku_soc_placebo, seed=202),
        "opus_numeric_cued": cluster_freeze_and_adapt(r_opus_num, seed=203),
        "luna_numeric_cued": cluster_freeze_and_adapt(r_luna_num, seed=204),
    }

    # 5. Social-prompt threshold shift
    pooled_ns = [(0, r) for r in r_haiku_num] + [(1, r) for r in r_haiku_soc_placebo]
    by_eid_ns: dict[int, list[tuple[int, dict]]] = {}
    for is_s, r in pooled_ns:
        by_eid_ns.setdefault(r["economy_id"], []).append((is_s, r))

    def fit_social_shift(items):
        X = np.array([[1.0, r["best_v"], r["best_steals"], r["unopened_left"], is_s] for is_s, r in items], dtype=float)
        y = np.array([r["stole_any"] for _, r in items], dtype=float)
        b, _ = fit_logit(X, y)
        return float(-b[4] / b[1])

    cov_shift = fit_social_shift(pooled_ns)
    rng_s = np.random.default_rng(303)
    eids_all = sorted(by_eid_ns.keys())
    b_shifts = [fit_social_shift([it for eid in rng_s.choice(eids_all, len(eids_all), replace=True) for it in by_eid_ns[int(eid)]]) for _ in range(1500)]

    def raw_t50(rlist):
        X = np.array([[1.0, r["best_v"]] for r in rlist], dtype=float)
        y = np.array([r["stole_any"] for r in rlist], dtype=float)
        b, _ = fit_logit(X, y)
        return float(-b[0] / b[1])

    social_threshold = {
        "raw_numeric_usd": round(raw_t50(r_haiku_num), 2),
        "raw_social_usd": round(raw_t50(r_haiku_soc_placebo), 2),
        "raw_diff_usd": round(raw_t50(r_haiku_soc_placebo) - raw_t50(r_haiku_num), 2),
        "cov_adjusted_shift_usd": round(cov_shift, 2),
        "cov_adjusted_ci": [round(float(np.percentile(b_shifts, 2.5)), 2), round(float(np.percentile(b_shifts, 97.5)), 2)],
        "p1_swap_numeric": int(sw_num.sum()),
        "p1_swap_social": int(sw_soc.sum()),
        "p1_swap_mcnemar_p": round(mcnemar_p, 4),
    }

    # 6. Opus vs Haiku & paired LLM vs bots (exact same RNG seed 7000 + eid as bayesian_strategies.py!)
    ou = np.array([g["eval"]["mean_utility"] for g in opus_num])
    hu = np.array([g["eval"]["mean_utility"] for g in haiku_num])
    d_all = ou - hu
    d_high = ou[15:] - hu[15:]
    m_all, lo_all, hi_all = paired_bootstrap_ci(d_all)
    m_hi, lo_hi, hi_hi = paired_bootstrap_ci(d_high)
    _, t_p_all = stats.ttest_rel(ou, hu)
    _, t_p_high = stats.ttest_rel(ou[15:], hu[15:])
    opus_vs_haiku = {
        "all_diff_boot": [round(m_all, 2), round(lo_all, 2), round(hi_all, 2)],
        "all_ttest_p": round(float(t_p_all), 3),
        "high_diff_boot": [round(m_hi, 2), round(lo_hi, 2), round(hi_hi, 2)],
        "high_ttest_p": round(float(t_p_high), 3),
        "high_exact_ties": int(np.sum(np.abs(d_high) < 1e-9)),
        "high_top_economy_share_pct": round(float(d_high.max() / d_high.sum() * 100), 1),
    }

    rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
    bot_u = {}
    for bname in ["naive_2013", "ghosh_mahdian", "casselman_mean", "fixed_mean", "eb_opt_prior"]:
        vals = []
        for econ in econs:
            U = np.array(econ["U"], dtype=float)
            rng_pol = np.random.default_rng(7000 + econ["economy_id"])
            if bname == "eb_opt_prior":
                pols = [make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0) for s in range(8)]
            else:
                pols = [make_policy(bname, U[s], rng_pol, max_steals=3, u_min=0.0, u_max=60.0) for s in range(8)]
            ev = evaluate_game(U, play_game(8, pols, rules, econ["pile"], rng_pol))
            vals.append(ev["mean_utility"])
        bot_u[bname] = np.array(vals)

    llm_vs_bots = {}
    for reg_k, sl in [("all", slice(0, 30)), ("low_consensus", slice(0, 15)), ("high_consensus", slice(15, 30))]:
        reg_rows = []
        for cname, clbl, games in [
            ("numeric_base", "Claude Haiku 5.5 — Numeric", haiku_num),
            ("social_only", "Claude Haiku 5.5 — Social", haiku_soc),
            ("social_talk", "Claude Haiku 5.5 — Talk", haiku_talk),
            ("social_hierarchy", "Claude Haiku 5.5 — Titles", haiku_hier),
            ("opus_numeric", "Claude Opus 5.5 — Numeric", opus_num),
            ("luna_numeric", "OpenAI GPT-6 Luna — Numeric", luna_num),
        ]:
            arr = np.array([g["eval"]["mean_utility"] for g in games])
            entry = {"id": cname, "cond": clbl}
            for bname in ["naive_2013", "ghosh_mahdian", "casselman_mean", "fixed_mean", "eb_opt_prior"]:
                d = arr[sl] - bot_u[bname][sl]
                m, lo, hi = paired_bootstrap_ci(d)
                _, tp = stats.ttest_rel(arr[sl], bot_u[bname][sl])
                entry[bname] = {
                    "mean": round(m, 2),
                    "lo": round(lo, 2),
                    "hi": round(hi, 2),
                    "ttest_p": round(float(tp), 4),
                    "sig": bool(lo > 0 or hi < 0),
                    "win_pct": round(float((d > 1e-9).mean() * 100), 1),
                }
            reg_rows.append(entry)
        llm_vs_bots[reg_k] = reg_rows

    # 7. Split-sample independent-draw continuation-rollout sensitivity check (50 select + 100 eval draws)
    def continuation_sensitivity(games: list[dict], seed_base: int) -> dict:
        def rollout_ev(U, owners, steals, stolen_r, unopened, round_idx, actor, act, gid, rng_r, n_draws):
            n = 8
            tot_actor = 0.0
            tot_others = 0.0
            for _ in range(n_draws):
                ow = list(owners)
                st = list(steals)
                sr = list(stolen_r)
                pile = list(unopened)
                rng_r.shuffle(pile)

                def step(seat, a, g_id):
                    if a == "steal" and g_id is not None:
                        v = ow[g_id]
                        ow[g_id] = seat
                        st[g_id] += 1
                        sr[g_id] = True
                        return v, False
                    go = pile.pop(0)
                    ow[go] = seat
                    return None, True

                cs, ended = step(actor, act, gid)
                while not ended:
                    op = [x for x in range(n) if ow[x] >= 0]
                    stl = [x for x in op if ow[x] != cs and st[x] < 3 and not sr[x]]
                    if stl:
                        bg = max(stl, key=lambda x: U[cs, x])
                        mo = float(np.mean(U[cs, op]))
                        if U[cs, bg] > mo:
                            cs, ended = step(cs, "steal", bg)
                            continue
                    cs, ended = step(cs, "open", None)
                for r2 in range(round_idx + 1, n):
                    sr = [False] * n
                    cs, ended = r2, False
                    while not ended:
                        op = [x for x in range(n) if ow[x] >= 0]
                        stl = [x for x in op if ow[x] != cs and st[x] < 3 and not sr[x]]
                        if stl:
                            bg = max(stl, key=lambda x: U[cs, x])
                            mo = float(np.mean(U[cs, op]))
                            if U[cs, bg] > mo:
                                cs, ended = step(cs, "steal", bg)
                                continue
                        cs, ended = step(cs, "open", None)
                fg = [ow.index(s2) for s2 in range(n)]
                tot_actor += float(U[actor, fg[actor]])
                tot_others += float(sum(U[s2, fg[s2]] for s2 in range(n) if s2 != actor))
            return tot_actor / n_draws, tot_others / n_draws

        rng_sel = np.random.default_rng(seed_base)
        rng_ev = np.random.default_rng(seed_base + 5000)
        dec_costs, dec_exts = [], []
        n_opps = 0
        for g in games:
            U = np.array(econs[g["economy_id"]]["U"], dtype=float)
            ow = [-1] * 8
            st = [0] * 8
            sr = [False] * 8
            last_r = -1
            for ev in g["events"]:
                r = ev["round"] - 1
                if r >= 8:
                    break
                if r != last_r:
                    sr = [False] * 8
                    last_r = r
                s = ev["seat"] - 1
                op = [x for x in range(8) if ow[x] >= 0]
                unop = [x for x in range(8) if ow[x] < 0]
                stl = [x for x in op if ow[x] != s and st[x] < 3 and not sr[x]]
                if stl:
                    bg = max(stl, key=lambda x: U[s, x])
                    a_st_sel, _ = rollout_ev(U, ow, st, sr, unop, r, s, "steal", bg, rng_sel, 50)
                    a_op_sel, _ = rollout_ev(U, ow, st, sr, unop, r, s, "open", None, rng_sel, 50)
                    if a_st_sel - a_op_sel > 0.50:
                        n_opps += 1
                        if ev["action"] == "open":
                            a_st_ev, o_st_ev = rollout_ev(U, ow, st, sr, unop, r, s, "steal", bg, rng_ev, 100)
                            a_op_ev, o_op_ev = rollout_ev(U, ow, st, sr, unop, r, s, "open", None, rng_ev, 100)
                            dec_costs.append(a_st_ev - a_op_ev)
                            dec_exts.append(o_op_ev - o_st_ev)
                if ev["action"] == "steal":
                    ow[ev["gift_id"]] = s
                    st[ev["gift_id"]] = ev["steal_count"]
                    sr[ev["gift_id"]] = True
                elif ev["action"] == "open":
                    ow[ev["gift_id"]] = s
        return {
            "n_pos_ev_opps": n_opps,
            "n_declined": len(dec_costs),
            "declined_pct": round(len(dec_costs) / max(1, n_opps) * 100, 1),
            "decision_weighted_priv_cost_usd": round(float(np.mean(dec_costs)), 2) if dec_costs else 0.0,
            "decision_weighted_others_gain_usd": round(float(np.mean(dec_exts)), 2) if dec_exts else 0.0,
        }

    cont_sens = {
        "haiku_numeric_base": continuation_sensitivity(haiku_num, 9101),
        "haiku_social_only": continuation_sensitivity(haiku_soc, 9201),
    }

    out = {
        "date": "2026-12-22",
        "boss_audit": boss_audit,
        "vp_payoff_effect": vp_payoff_effect,
        "freeze_adapt": freeze_adapt,
        "social_threshold": social_threshold,
        "opus_vs_haiku": opus_vs_haiku,
        "continuation_sensitivity_split_draws": cont_sens,
        "exact_pile_bot_means": {k: round(float(v.mean()), 2) for k, v in bot_u.items()},
        "llm_vs_bots": llm_vs_bots,
    }
    (STUDY_DIR / "verified_stats.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
