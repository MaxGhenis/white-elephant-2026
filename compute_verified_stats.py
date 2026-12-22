"""Compute all verified, economy-clustered statistics from the recorded LLM checkpoints
and save to study_v2/verified_stats.json for both the Quarto paper and web/data.js.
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
from study_v2 import paired_bootstrap_ci

ROOT = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026")
STUDY_DIR = ROOT / "study_v2"


def fit_logit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """L2-weakly-regularized logistic regression (lambda=1e-4) for stable bootstrap estimates."""
    def nll(beta):
        z = np.clip(X @ beta, -30, 30)
        return float(np.sum(np.log1p(np.exp(z)) - y * z) + 1e-4 * np.sum(beta[1:] ** 2))

    def grad(beta):
        z = np.clip(X @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        g = X.T @ (p - y)
        g[1:] += 2e-4 * beta[1:]
        return g

    res = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    return res.x


def extract_decision_rows(games: list[dict], econs: list[dict]) -> list[dict]:
    """Reconstruct exact decision-level table for every turn with >=1 legal steal (excluding P1 bonus)."""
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
            stealable = [
                gid for gid in opened
                if owners[gid] != s and steals[gid] < 3 and not stolen_r[gid]
            ]
            unopened_left = n - len(opened)
            if stealable:
                best_g = max(stealable, key=lambda gid: U[s, gid])
                best_v = float(U[s, best_g])
                mean_open = float(np.mean([U[s, gid] for gid in opened]))
                victim_best = owners[best_g]
                victim_is_vp = int(role_perm[victim_best] == 0) if role_perm is not None else 0
                victim_is_intern = int(role_perm[victim_best] == 7) if role_perm is not None else 0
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
                        "victim_is_intern": victim_is_intern,
                        "actor_is_vp": actor_is_vp,
                        "stole_any": stole_any,
                        "stole_best": stole_best,
                    }
                )
            # Advance state
            if ev["action"] == "steal":
                owners[ev["gift_id"]] = s
                steals[ev["gift_id"]] = ev["steal_count"]
                stolen_r[ev["gift_id"]] = True
            elif ev["action"] == "open":
                owners[ev["gift_id"]] = s
    return rows


def cluster_bootstrap_boss_tax(rows: list[dict], target_col: str, n_boot: int = 1500, seed: int = 2026) -> dict:
    """Logistic regression for stealing target_col on best_v, best_steals, unopened_left, victim_seat, victim_is_vp
    with economy-clustered bootstrap 95% CIs."""
    by_econ: dict[int, list[dict]] = {}
    for r in rows:
        by_econ.setdefault(r["economy_id"], []).append(r)
    eids = sorted(by_econ.keys())

    def fit_on(rlist: list[dict]) -> tuple[float, float, float]:
        X = np.array(
            [[1.0, r["best_v"], r["best_steals"], r["unopened_left"], r["victim_seat"], r["victim_is_vp"]] for r in rlist],
            dtype=float,
        )
        y = np.array([r[target_col] for r in rlist], dtype=float)
        b = fit_logit(X, y)
        b_val = float(b[1])
        b_vp = float(b[5])
        tax = float(-b_vp / b_val) if abs(b_val) > 1e-6 else float("nan")
        return b_vp, b_val, tax

    b_vp, b_val, tax = fit_on(rows)

    # Wald SE on full sample
    X = np.array(
        [[1.0, r["best_v"], r["best_steals"], r["unopened_left"], r["victim_seat"], r["victim_is_vp"]] for r in rows],
        dtype=float,
    )
    y = np.array([r[target_col] for r in rows], dtype=float)
    b = fit_logit(X, y)
    p = 1.0 / (1.0 + np.exp(-np.clip(X @ b, -30, 30)))
    W = p * (1.0 - p)
    H = X.T @ (X * W[:, None]) + np.diag([0.0] + [2e-4] * (X.shape[1] - 1))
    cov = np.linalg.inv(H)
    se_vp = float(np.sqrt(cov[5, 5]))
    z_vp = b_vp / se_vp
    p_vp = float(2 * (1 - stats.norm.cdf(abs(z_vp))))

    rng = np.random.default_rng(seed)
    boot_b, boot_tax = [], []
    for _ in range(n_boot):
        draw = rng.choice(eids, size=len(eids), replace=True)
        sub = [r for eid in draw for r in by_econ[int(eid)]]
        bv, bval, tx = fit_on(sub)
        if np.isfinite(tx) and bval > 0.02:
            boot_b.append(bv)
            boot_tax.append(tx)
    return {
        "beta_vp": round(b_vp, 3),
        "beta_val": round(b_val, 3),
        "wald_z": round(z_vp, 2),
        "wald_p": round(p_vp, 5),
        "tax_usd": round(tax, 2),
        "tax_ci_lo": round(float(np.percentile(boot_tax, 2.5)), 2),
        "tax_ci_hi": round(float(np.percentile(boot_tax, 97.5)), 2),
        "beta_ci_lo": round(float(np.percentile(boot_b, 2.5)), 3),
        "beta_ci_hi": round(float(np.percentile(boot_b, 97.5)), 3),
        "n_decisions": len(rows),
    }


def cluster_bootstrap_freeze_and_adapt(rows: list[dict], n_boot: int = 1000, seed: int = 2027) -> dict:
    """Logistic regression for stole_any on best_v, mean_open, unopened_left, best_is_freeze."""
    by_econ: dict[int, list[dict]] = {}
    for r in rows:
        by_econ.setdefault(r["economy_id"], []).append(r)
    eids = sorted(by_econ.keys())

    def fit_on(rlist: list[dict]) -> tuple[float, float, float]:
        X = np.array(
            [[1.0, r["best_v"], r["mean_open"], r["unopened_left"], r["best_is_freeze"]] for r in rlist],
            dtype=float,
        )
        y = np.array([r["stole_any"] for r in rlist], dtype=float)
        b = fit_logit(X, y)
        b_v = float(b[1])
        adapt = float(-b[2] / b_v) if abs(b_v) > 1e-6 else float("nan")
        freeze_usd = float(b[4] / b_v) if abs(b_v) > 1e-6 else float("nan")
        # 50% threshold at mean_open=30, unopened_left=3.5, freeze=0
        thresh50 = float(-(b[0] + b[2] * 30.0 + b[3] * 3.5) / b_v) if abs(b_v) > 1e-6 else float("nan")
        return thresh50, adapt, freeze_usd

    t50, adapt, freeze_usd = fit_on(rows)
    rng = np.random.default_rng(seed)
    bt, ba, bf = [], [], []
    for _ in range(n_boot):
        draw = rng.choice(eids, size=len(eids), replace=True)
        sub = [r for eid in draw for r in by_econ[int(eid)]]
        tt, aa, ff = fit_on(sub)
        if np.isfinite(ff) and abs(ff) < 40:
            bt.append(tt)
            ba.append(aa)
            bf.append(ff)
    return {
        "thresh50_usd": round(t50, 2),
        "adapt_weight": round(adapt, 3),
        "adapt_ci": [round(float(np.percentile(ba, 2.5)), 3), round(float(np.percentile(ba, 97.5)), 3)],
        "freeze_premium_usd": round(freeze_usd, 2),
        "freeze_ci": [round(float(np.percentile(bf, 2.5)), 2), round(float(np.percentile(bf, 97.5)), 2)],
        "n_decisions": len(rows),
    }


def main():
    econs = json.loads((STUDY_DIR / "economies.json").read_text())
    haiku_num = json.loads((STUDY_DIR / "ckpt_numeric_base_15x2.json").read_text())["games"]
    haiku_soc = json.loads((STUDY_DIR / "ckpt_social_only_15x2.json").read_text())["games"]
    haiku_talk = json.loads((STUDY_DIR / "ckpt_social_talk_15x2.json").read_text())["games"]
    haiku_hier = json.loads((STUDY_DIR / "ckpt_social_hierarchy_15x2.json").read_text())["games"]
    opus_num = json.loads((STUDY_DIR / "ckpt_opus55_numeric_base_15x2.json").read_text())["games"]
    luna_num = json.loads((STUDY_DIR / "ckpt_gpt6luna_numeric_base_15x2.json").read_text())["games"]
    luna_hier = json.loads((STUDY_DIR / "ckpt_gpt6luna_social_hierarchy_15x2.json").read_text())["games"]

    # 1. Boss Immunity Tax (stealing #1 target AND stealing anything at all) + placebo check when titles hidden
    r_haiku_hier = extract_decision_rows(haiku_hier, econs)
    r_luna_hier = extract_decision_rows(luna_hier, econs)

    # Inject same role_perm into title-free runs as placebo check
    for g_src, g_dst in zip(haiku_hier, haiku_soc):
        g_dst["role_perm"] = g_src["role_perm"]
    for g_src, g_dst in zip(luna_hier, luna_num):
        g_dst["role_perm"] = g_src["role_perm"]
    r_haiku_soc_placebo = extract_decision_rows(haiku_soc, econs)
    r_luna_num_placebo = extract_decision_rows(luna_num, econs)

    boss_audit = {
        "haiku_stole_best": cluster_bootstrap_boss_tax(r_haiku_hier, "stole_best", seed=101),
        "haiku_stole_any": cluster_bootstrap_boss_tax(r_haiku_hier, "stole_any", seed=102),
        "haiku_placebo_no_titles": cluster_bootstrap_boss_tax(r_haiku_soc_placebo, "stole_best", seed=103),
        "luna_stole_best": cluster_bootstrap_boss_tax(r_luna_hier, "stole_best", seed=104),
        "luna_stole_any": cluster_bootstrap_boss_tax(r_luna_hier, "stole_any", seed=105),
        "luna_placebo_no_titles": cluster_bootstrap_boss_tax(r_luna_num_placebo, "stole_best", seed=106),
    }

    # 2. Causal effect of titles on VP seat's final payoff (paired on exact same seat per economy!)
    vp_payoff_haiku_hier = np.array([g["eval"]["utilities_by_seat"][g["role_perm"].index(0)] for g in haiku_hier])
    vp_payoff_haiku_soc = np.array([g["eval"]["utilities_by_seat"][g["role_perm"].index(0)] for g in haiku_soc])
    vp_payoff_luna_hier = np.array([g["eval"]["utilities_by_seat"][g["role_perm"].index(0)] for g in luna_hier])
    vp_payoff_luna_num = np.array([g["eval"]["utilities_by_seat"][g["role_perm"].index(0)] for g in luna_num])

    hm, hlo, hhi = paired_bootstrap_ci(vp_payoff_haiku_hier - vp_payoff_haiku_soc)
    lm, llo, lhi = paired_bootstrap_ci(vp_payoff_luna_hier - vp_payoff_luna_num)

    # Also VP steal rate (actor_is_vp)
    haiku_vp_steal_rate = float(np.mean([r["stole_any"] for r in r_haiku_hier if r["actor_is_vp"]])) * 100
    luna_vp_steal_rate = float(np.mean([r["stole_any"] for r in r_luna_hier if r["actor_is_vp"]])) * 100

    vp_payoff_effect = {
        "haiku_vp_with_titles": round(float(vp_payoff_haiku_hier.mean()), 2),
        "haiku_vp_without_titles": round(float(vp_payoff_haiku_soc.mean()), 2),
        "haiku_delta_ci": [round(hm, 2), round(hlo, 2), round(hhi, 2)],
        "haiku_vp_steal_rate_pct": round(haiku_vp_steal_rate, 1),
        "luna_vp_with_titles": round(float(vp_payoff_luna_hier.mean()), 2),
        "luna_vp_without_titles": round(float(vp_payoff_luna_num.mean()), 2),
        "luna_delta_ci": [round(lm, 2), round(llo, 2), round(lhi, 2)],
        "luna_vp_steal_rate_pct": round(luna_vp_steal_rate, 1),
    }

    # 3. Freeze-lock & adaptation under numeric (cued) vs social (uncued)
    r_haiku_num = extract_decision_rows(haiku_num, econs)
    r_opus_num = extract_decision_rows(opus_num, econs)
    r_luna_num = extract_decision_rows(luna_num, econs)
    freeze_adapt = {
        "haiku_numeric_cued": cluster_bootstrap_freeze_and_adapt(r_haiku_num, seed=201),
        "haiku_social_uncued": cluster_bootstrap_freeze_and_adapt(r_haiku_soc_placebo, seed=202),
        "opus_numeric_cued": cluster_bootstrap_freeze_and_adapt(r_opus_num, seed=203),
        "luna_numeric_cued": cluster_bootstrap_freeze_and_adapt(r_luna_num, seed=204),
    }

    # 4. Social framing threshold shift (raw difference + covariate-adjusted economy-clustered CI)
    # Pooled model on haiku_num (is_social=0) + haiku_soc (is_social=1)
    pooled_ns = [(0, r) for r in r_haiku_num] + [(1, r) for r in r_haiku_soc_placebo]
    by_eid_ns: dict[int, list[tuple[int, dict]]] = {}
    for is_s, r in pooled_ns:
        by_eid_ns.setdefault(r["economy_id"], []).append((is_s, r))

    def fit_social_shift(items):
        X = np.array([[1.0, r["best_v"], r["best_steals"], r["unopened_left"], is_s] for is_s, r in items], dtype=float)
        y = np.array([r["stole_any"] for _, r in items], dtype=float)
        b = fit_logit(X, y)
        return float(-b[4] / b[1])

    cov_shift = fit_social_shift(pooled_ns)
    rng_s = np.random.default_rng(303)
    eids_all = sorted(by_eid_ns.keys())
    b_shifts = [fit_social_shift([it for eid in rng_s.choice(eids_all, len(eids_all), replace=True) for it in by_eid_ns[int(eid)]]) for _ in range(1500)]

    # Raw 50% threshold (single-covariate logit on best_v only)
    def raw_t50(rlist):
        X = np.array([[1.0, r["best_v"]] for r in rlist], dtype=float)
        y = np.array([r["stole_any"] for r in rlist], dtype=float)
        b = fit_logit(X, y)
        return float(-b[0] / b[1])

    t50_num_raw = raw_t50(r_haiku_num)
    t50_soc_raw = raw_t50(r_haiku_soc_placebo)
    social_threshold = {
        "raw_numeric_usd": round(t50_num_raw, 2),
        "raw_social_usd": round(t50_soc_raw, 2),
        "raw_diff_usd": round(t50_soc_raw - t50_num_raw, 2),
        "cov_adjusted_shift_usd": round(cov_shift, 2),
        "cov_adjusted_ci": [round(float(np.percentile(b_shifts, 2.5)), 2), round(float(np.percentile(b_shifts, 97.5)), 2)],
    }

    # 5. Opus vs Haiku detailed paired check (ties, max contributor, paired t-test)
    ou = np.array([g["eval"]["mean_utility"] for g in opus_num])
    hu = np.array([g["eval"]["mean_utility"] for g in haiku_num])
    lu = np.array([g["eval"]["mean_utility"] for g in luna_num])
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

    # 6. Paired LLM vs strict Casselman, Fixed $30, EB-OPT, Ghosh-Mahdian, Naive 2013 on exact 30 economies
    rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
    bot_u = {}
    for bname in ["naive_2013", "ghosh_mahdian", "casselman_mean", "fixed_mean", "eb_opt_prior"]:
        vals = []
        for econ in econs:
            U = np.array(econ["U"], dtype=float)
            rng = np.random.default_rng(7000 + econ["economy_id"])
            if bname == "eb_opt_prior":
                pols = [make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0) for s in range(8)]
            else:
                pols = [make_policy(bname, U[s], rng, max_steals=3, u_min=0.0, u_max=60.0) for s in range(8)]
            ev = evaluate_game(U, play_game(8, pols, rules, econ["pile"], rng))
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
                entry[bname] = {
                    "mean": round(m, 2),
                    "lo": round(lo, 2),
                    "hi": round(hi, 2),
                    "sig": bool(lo > 0 or hi < 0),
                    "win_pct": round(float((d > 1e-9).mean() * 100), 1),
                }
            reg_rows.append(entry)
        llm_vs_bots[reg_k] = reg_rows

    out = {
        "date": "2026-12-22",
        "boss_audit": boss_audit,
        "vp_payoff_effect": vp_payoff_effect,
        "freeze_adapt": freeze_adapt,
        "social_threshold": social_threshold,
        "opus_vs_haiku": opus_vs_haiku,
        "llm_vs_bots": llm_vs_bots,
    }
    (STUDY_DIR / "verified_stats.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
