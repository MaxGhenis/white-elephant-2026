"""Unified export script: compiles ALL verified simulation results, cross-paper benchmarks,
LLM study tables, economy-clustered CIs, and transcript pack manifests into web/data.js.

Every section is computed from source JSONs/simulations — no hardcoded key_stats or partial patches.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy import stats

from audit_2013 import generate_2013_utility_matrix, play_2013_buggy
from baselines import make_policy
from bayesian_strategies import make_eb_opt_policy
from engine import GameRules, compute_ranks, evaluate_game, hungarian_optimal_mean, play_game
from export_transcripts import CONDITION_LABELS, SOCIAL_TITLES, cap, pack_manifest
from personas import GIFTS, PERSONAS
from stats_utils import paired_bootstrap_ci

ROOT = Path(__file__).resolve().parent
STUDY_DIR = ROOT / "study_v2"
WEB_DIR = ROOT / "web"

# Plain names for the LLM rows of the all-LLM vs. all-bot table.
VS_BOTS_LABELS = {
    "Claude Haiku 5.5 — Numeric": "Claude Haiku 5.5: maximize prompt",
    "Claude Haiku 5.5 — Social": "Claude Haiku 5.5: social prompt",
    "Claude Haiku 5.5 — Talk": "Claude Haiku 5.5: social prompt, table talk",
    "Claude Haiku 5.5 — Titles": "Claude Haiku 5.5: social prompt, job titles",
    "Claude Opus 5.5 — Numeric": "Claude Opus 5.5: maximize prompt",
    "OpenAI GPT-6 Luna — Numeric": "GPT-6 Luna: maximize prompt",
}

BOTS = ["naive_2013", "ghosh_mahdian", "casselman_mean", "fixed_mean", "eb_opt_prior"]
REGIME_SLICES = {"all": slice(0, 30), "low_consensus": slice(0, 15), "high_consensus": slice(15, 30)}


def round_half_away(x: float, nd: int) -> float:
    """Round half away from zero. The small nudge treats 0.0949999999999997 as the tie it stands for."""
    scale = 10**nd
    return math.copysign(math.floor(abs(x) * scale + 0.5 + 1e-7) / scale, x)


def round_floats(node, nd: int = 6):
    """Every float in the payload at nd decimals, so no raw floating-point tail reaches the page."""
    if isinstance(node, float):
        return round_half_away(node, nd) if math.isfinite(node) else node
    if isinstance(node, dict):
        return {k: round_floats(v, nd) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [round_floats(v, nd) for v in node]
    return node


def vs_bots_rows(bot_u: dict[str, np.ndarray], ckpts: dict[str, dict], opus_games: list[dict], verified: dict) -> dict[str, list[dict]]:
    """Each model's tables minus each bot's tables in the same games. The neutral-prompt rows lead.
    The bot games, paired bootstrap and t-test match compute_verified_stats.py, which rounds to
    cents; this keeps 6 decimals so the page rounds once. The other rows must agree with it."""
    neutral = [json.loads(line) for line in (ROOT / "study_neutral" / "games.jsonl").read_text().splitlines()]
    luna = json.loads((STUDY_DIR / "ckpt_gpt6luna_numeric_base_15x2.json").read_text())["games"]

    def neutral_games(m: str) -> list[dict]:
        return [r["game"] for r in neutral if (r["m"], r["cond"]) == (m, "neutral_titles")]

    sources = [
        ("neutral_titles_haiku", "Claude Haiku 5.5: neutral prompt", neutral_games("haiku")),
        ("neutral_titles_luna", "GPT-6 Luna: neutral prompt", neutral_games("luna")),
    ]
    for row in verified["llm_vs_bots"]["all"]:
        games = {"opus_numeric": opus_games, "luna_numeric": luna}.get(row["id"]) or ckpts[row["id"]]["games"]
        sources.append((row["id"], VS_BOTS_LABELS[row["cond"]], games))

    out = {}
    for rk, sl in REGIME_SLICES.items():
        checked = {row["id"]: row for row in verified["llm_vs_bots"][rk]}
        out[rk] = []
        for rid, label, games in sources:
            by_id = {g["economy_id"]: g["eval"]["mean_utility"] for g in games}
            assert len(games) == 30 and sorted(by_id) == list(range(30)), f"{rid}: expected one game per economy"
            u = np.array([by_id[i] for i in range(30)])[sl]
            row = {"id": rid, "cond": label}
            for b in BOTS:
                d = u - bot_u[b][sl]
                mean, lo, hi = paired_bootstrap_ci(d)
                row[b] = {
                    "mean": mean,
                    "lo": lo,
                    "hi": hi,
                    "ttest_p": float(stats.ttest_rel(u, bot_u[b][sl])[1]),
                    "sig": bool(lo > 0 or hi < 0),
                    "win_pct": round_half_away(float((d > 1e-9).mean() * 100), 1),
                }
                if rid in checked:
                    assert all(abs(row[b][k] - checked[rid][b][k]) < 0.00501 for k in ("mean", "lo", "hi")), f"{rk} {rid} vs {b} differs from verified_stats.json"
            out[rk].append(row)
    return out


def run_2013_audit_data(n: int = 6, n_runs: int = 10000, alpha: float = 0.5, seed: int = 2013) -> dict:
    rng = np.random.default_rng(seed)
    rules_std = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
    rules_p1 = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=True)

    buckets = {
        "buggy_2013": {"u": np.zeros((n_runs, n)), "r": np.zeros((n_runs, n)), "surplus": []},
        "rank_fixed_2013": {"u": np.zeros((n_runs, n)), "r": np.zeros((n_runs, n)), "surplus": []},
        "fixed_2013": {"u": np.zeros((n_runs, n)), "r": np.zeros((n_runs, n)), "surplus": []},
        "casselman_std": {"u": np.zeros((n_runs, n)), "r": np.zeros((n_runs, n)), "surplus": []},
        "casselman_p1": {"u": np.zeros((n_runs, n)), "r": np.zeros((n_runs, n)), "surplus": []},
    }

    for i in range(n_runs):
        U = generate_2013_utility_matrix(n, alpha, rng)
        pile = rng.permutation(n)
        rand_m = float(U.mean())
        opt_m = hungarian_optimal_mean(U)

        # Exact 2013 buggy game: record both transposed ranks (both bugs) and true ranks (stale-flag bug only)
        bfg, bu, br_trans = play_2013_buggy(U, rng, transpose_ranks=True)
        true_r_mat = compute_ranks(U)
        br_true = [float(true_r_mat[p, bfg[p]]) for p in range(n)]
        surp_b = (float(np.mean(bu)) - rand_m) / (opt_m - rand_m)
        buckets["buggy_2013"]["u"][i] = bu
        buckets["buggy_2013"]["r"][i] = br_trans
        buckets["buggy_2013"]["surplus"].append(surp_b)
        buckets["rank_fixed_2013"]["u"][i] = bu
        buckets["rank_fixed_2013"]["r"][i] = br_true
        buckets["rank_fixed_2013"]["surplus"].append(surp_b)

        for key, strat, rules in [
            ("fixed_2013", "naive_2013", rules_std),
            ("casselman_std", "casselman_mean", rules_std),
            ("casselman_p1", "casselman_mean", rules_p1),
        ]:
            res = play_game(n, [make_policy(strat, U[s], rng) for s in range(n)], rules, pile, rng)
            ev = evaluate_game(U, res)
            buckets[key]["u"][i] = ev["utilities_by_seat"]
            buckets[key]["r"][i] = ev["ranks_by_seat"]
            buckets[key]["surplus"].append(ev["surplus_captured"])

    out = {"n_players": n, "n_runs": n_runs, "alpha": alpha, "seed": seed, "scenarios": {}}
    labels = {
        "buggy_2013": "2013 code",
        "rank_fixed_2013": "Ranking bug fixed",
        "fixed_2013": "Both bugs fixed",
        "casselman_std": "Casselman's rule",
        "casselman_p1": "Casselman's rule + last swap for player 1",
    }
    for key, b in buckets.items():
        u, r = b["u"], b["r"]
        seats = []
        for s in range(n):
            seats.append(
                {
                    "seat": s + 1,
                    "mean_u": round_half_away(float(u[:, s].mean()), 4),
                    "mean_rank": round_half_away(float(r[:, s].mean()), 3),
                    "pct_fav": round_half_away(float((r[:, s] == 1).mean() * 100), 2),
                    "pct_worst": round_half_away(float((r[:, s] == n).mean() * 100), 2),
                }
            )
        p6_fav_pp = round_half_away(float(((r[:, -1] == 1).mean() - (r[:, :-1] == 1).mean()) * 100), 2)
        p6_worst_pp = round_half_away(float(((r[:, -1] == n).mean() - (r[:, :-1] == n).mean()) * 100), 2)
        out["scenarios"][key] = {
            "label": labels[key],
            "mean_u": round_half_away(float(u.mean()), 4),
            "surplus_pct": round_half_away(float(np.mean(b["surplus"]) * 100), 1),
            "p6_fav_pp": p6_fav_pp,
            "p6_worst_pp": p6_worst_pp,
            "seats": seats,
        }
    return out


def build_study_v2_tables() -> dict:
    econs = json.loads((STUDY_DIR / "economies.json").read_text())
    summary = json.loads((STUDY_DIR / "summary_15x2.json").read_text())
    verified = json.loads((STUDY_DIR / "verified_stats.json").read_text())
    eb_eval = json.loads((STUDY_DIR / "eb_opt_eval.json").read_text())
    mixed_raw = json.loads((STUDY_DIR / "mixed_arena_haiku_vs_casselman.json").read_text())
    opus_raw = json.loads((STUDY_DIR / "opus55_scaling_summary.json").read_text())
    luna_raw = json.loads((STUDY_DIR / "gpt6luna_crosslab_summary.json").read_text())

    cond_names = [
        "numeric_base",
        "social_only",
        "social_talk",
        "social_hierarchy",
        "numeric_p1bonus",
        "social_p1bonus",
    ]
    ckpts = {c: json.loads((STUDY_DIR / f"ckpt_{c}_15x2.json").read_text()) for c in cond_names}
    opus_games = json.loads((STUDY_DIR / "ckpt_opus55_numeric_base_15x2.json").read_text())["games"]

    # Exact classical baselines (100 piles/economy for smooth reference + exact pile for paired comparison)
    baseline_defs = [
        ("naive_2013", False, "Ghenis 2013 random rule"),
        ("ghosh_mahdian", False, "Ghosh–Mahdian (2010)"),
        ("fixed_mean", False, "Steal above $30"),
        ("casselman_mean", False, "Casselman's rule"),
        ("eb_opt_prior", False, "EB-OPT"),
        ("casselman_mean", True, "Casselman's rule + last swap for player 1"),
    ]
    base_rows: dict[str, list[dict]] = {}
    base_exact_u: dict[str, np.ndarray] = {}

    for strat, p1b, label in baseline_defs:
        key = f"{strat}{'_p1bonus' if p1b else ''}"
        rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=p1b)
        rows = []
        exact_u = []
        for econ in econs:
            U = np.array(econ["U"], dtype=float)
            us, ss, sts, envs, sws, s1s, s2s, s8s = [], [], [], [], [], [], [], []
            for rep in range(1):
                r_rng = np.random.default_rng(7000 + econ["economy_id"])
                pile = econ["pile"]
                if strat == "eb_opt_prior":
                    pols = [make_eb_opt_policy(U[s], max_steals=3, prior_mean=30.0) for s in range(8)]
                else:
                    pols = [make_policy(strat, U[s], r_rng, max_steals=3, u_min=0.0, u_max=60.0) for s in range(8)]
                res = play_game(8, pols, rules, unopened_order=pile, rng=r_rng)
                ev = evaluate_game(U, res)
                exact_u.append(ev["mean_utility"])
                us.append(ev["mean_utility"])
                ss.append(ev["surplus_captured"])
                sts.append(ev["total_steals"])
                envs.append(ev["envy_rate"])
                sws.append(ev["blocking_pair_rate"])
                s1s.append(ev["utilities_by_seat"][0])
                s2s.append(ev["utilities_by_seat"][1])
                s8s.append(ev["utilities_by_seat"][7])
            rows.append(
                {
                    "economy_id": econ["economy_id"],
                    "regime": econ["regime"],
                    "mean_u": float(np.mean(us)),
                    "surplus": float(np.mean(ss)),
                    "steals": float(np.mean(sts)),
                    "envy": float(np.mean(envs)),
                    "swap": float(np.mean(sws)),
                    "seat1": float(np.mean(s1s)),
                    "seat2": float(np.mean(s2s)),
                    "seat8": float(np.mean(s8s)),
                }
            )
        base_rows[key] = rows
        base_exact_u[key] = np.array(exact_u)

    regimes = {}
    for rkey, rlabel in [
        ("all", "All 30 games"),
        ("low_consensus", "Tastes differ (15 games)"),
        ("high_consensus", "Tastes agree (15 games)"),
    ]:
        e_ids = [e["economy_id"] for e in econs if rkey == "all" or e["regime"] == rkey]
        rows_out = []
        for strat, p1b, label in baseline_defs:
            bkey = f"{strat}{'_p1bonus' if p1b else ''}"
            br = [base_rows[bkey][i] for i in e_ids]
            rows_out.append(
                {
                    "id": f"base_{bkey}",
                    "label": label,
                    "group": "baseline",
                    "mean_usd": round_half_away(float(np.mean([r["mean_u"] for r in br])), 2),
                    "surplus_pct": round_half_away(float(np.nanmean([r["surplus"] for r in br]) * 100), 1),
                    "steals": round_half_away(float(np.mean([r["steals"] for r in br])), 2),
                    "envy_pct": round_half_away(float(np.mean([r["envy"] for r in br]) * 100), 1),
                    "swap_pct": round_half_away(float(np.mean([r["swap"] for r in br]) * 100), 1),
                    "seat1": round_half_away(float(np.mean([r["seat1"] for r in br])), 2),
                    "seat2": round_half_away(float(np.mean([r["seat2"] for r in br])), 2),
                    "seat8": round_half_away(float(np.mean([r["seat8"] for r in br])), 2),
                    "declined_pos_ev_pct": None,
                    "priv_tax_usd": None,
                    "soc_ext_usd": None,
                    "alloc_per_steal": None,
                }
            )
        for cname in cond_names:
            gs = [ckpts[cname]["games"][i] for i in e_ids]
            rs = [summary["rollout_by_cond"][cname][i] for i in e_ids]
            tot_opps = sum(r["true_pos_ev_opps"] for r in rs)
            tot_dec = sum(r["true_pos_ev_declined"] for r in rs)
            rows_out.append(
                {
                    "id": cname,
                    "label": cap(CONDITION_LABELS[cname]),
                    "group": "llm",
                    "mean_usd": round_half_away(float(np.mean([g["eval"]["mean_utility"] for g in gs])), 2),
                    "surplus_pct": round_half_away(float(np.mean([g["eval"]["surplus_captured"] for g in gs]) * 100), 1),
                    "steals": round_half_away(float(np.mean([g["eval"]["total_steals"] for g in gs])), 2),
                    "envy_pct": round_half_away(float(np.mean([g["eval"]["envy_rate"] for g in gs]) * 100), 1),
                    "swap_pct": round_half_away(float(np.mean([g["eval"]["blocking_pair_rate"] for g in gs]) * 100), 1),
                    "seat1": round_half_away(float(np.mean([g["eval"]["utilities_by_seat"][0] for g in gs])), 2),
                    "seat2": round_half_away(float(np.mean([g["eval"]["utilities_by_seat"][1] for g in gs])), 2),
                    "seat8": round_half_away(float(np.mean([g["eval"]["utilities_by_seat"][7] for g in gs])), 2),
                    "declined_pos_ev_pct": round_half_away(tot_dec / tot_opps * 100, 1) if tot_opps else 0.0,
                    "priv_tax_usd": round_half_away(
                        float(np.mean([r["mean_passed_priv_tax_usd"] for r in rs if r["true_pos_ev_declined"] > 0])), 2
                    )
                    if tot_dec
                    else 0.0,
                    "soc_ext_usd": round_half_away(
                        float(np.mean([r["mean_passed_social_ext_usd"] for r in rs if r["true_pos_ev_declined"] > 0])), 2
                    )
                    if tot_dec
                    else 0.0,
                    "alloc_per_steal": round_half_away(float(np.mean([r["mean_allocative_gain_per_steal"] for r in rs])), 2),
                }
            )
        regimes[rkey] = {
            "label": rlabel,
            "random_mean": round_half_away(float(np.mean([econs[i]["random_mean"] for i in e_ids])), 2),
            "hungarian_opt": round_half_away(float(np.mean([econs[i]["hungarian_opt"] for i in e_ids])), 2),
            "rows": rows_out,
        }

    # Recompute Opus scaling regimes with strict > Casselman, Fixed $30, and EB-OPT
    ou = np.array([g["eval"]["mean_utility"] for g in opus_games])
    osurp = np.array([g["eval"]["surplus_captured"] for g in opus_games])
    hu = np.array([g["eval"]["mean_utility"] for g in ckpts["numeric_base"]["games"]])
    hsurp = np.array([g["eval"]["surplus_captured"] for g in ckpts["numeric_base"]["games"]])

    opus_regimes = {}
    for rk, rlbl, sl in [
        ("all", "All 30 games", slice(0, 30)),
        ("low_consensus", "Tastes differ (15 games)", slice(0, 15)),
        ("high_consensus", "Tastes agree (15 games)", slice(15, 30)),
    ]:
        def diff_obj(a, b):
            m, lo, hi = paired_bootstrap_ci(a - b)
            return {"mean": round_half_away(m, 2), "lo": round_half_away(lo, 2), "hi": round_half_away(hi, 2), "sig": bool(lo > 0 or hi < 0)}

        opus_regimes[rk] = {
            "label": rlbl,
            "opus_mean_usd": round_half_away(float(ou[sl].mean()), 2),
            "opus_surplus_pct": round_half_away(float(osurp[sl].mean() * 100), 1),
            "haiku_mean_usd": round_half_away(float(hu[sl].mean()), 2),
            "haiku_surplus_pct": round_half_away(float(hsurp[sl].mean() * 100), 1),
            "casselman_mean_usd": round_half_away(float(base_exact_u["casselman_mean"][sl].mean()), 2),
            "fixed_mean_usd": round_half_away(float(base_exact_u["fixed_mean"][sl].mean()), 2),
            "eb_opt_mean_usd": round_half_away(float(base_exact_u["eb_opt_prior"][sl].mean()), 2),
            "vs_haiku": diff_obj(ou[sl], hu[sl]),
            "vs_casselman": diff_obj(ou[sl], base_exact_u["casselman_mean"][sl]),
            "vs_eb_opt": diff_obj(ou[sl], base_exact_u["eb_opt_prior"][sl]),
            "vs_naive_2013": diff_obj(ou[sl], base_exact_u["naive_2013"][sl]),
        }

    opus_scaling = {
        "model": opus_raw["model"],
        "effort": opus_raw["effort"],
        "date": opus_raw["date"],
        "opus_logit": opus_raw["opus_logit"],
        "haiku_logit": opus_raw["haiku_logit"],
        "opus_vs_haiku_detail": verified["opus_vs_haiku"],
        "regimes": opus_regimes,
    }

    # Mixed arena summary (strip bulky games array so data.js stays light)
    mixed_arena = {k: v for k, v in mixed_raw.items() if k != "games"}

    # Fallback embedded transcripts
    hier_transcripts = []
    for g in ckpts["social_hierarchy"]["games"]:
        vp_mentions = sum(1 for ev in g["events"] if "vp" in ev["private_thought"].lower() or "boss" in ev["private_thought"].lower())
        if vp_mentions >= 3:
            U = econs[g["economy_id"]]["U"]
            hier_transcripts.append(
                {
                    "id": f"v2_social_hierarchy_{g['economy_id']}",
                    "title": f"Claude Haiku 5.5: social prompt, job titles (game {g['economy_id'] + 1})",
                    "subtitle": f"Job titles assigned at random · the recorded reasons name the VP or boss on {vp_mentions} moves",
                    "model": "claude-haiku-5-5",
                    "seats": [{"seat": s + 1, "name": f"Player {s + 1}", "role": SOCIAL_TITLES[g["role_perm"][s]]} for s in range(8)],
                    "gifts": [{"gid": gid, "name": f"Gift #{gid}"} for gid in range(8)],
                    "U": U,
                    "events": [
                        {
                            "round": ev["round"],
                            "seat": ev["seat"],
                            "action": ev["action"],
                            "gift_id": ev["gift_id"],
                            "victim_seat": ev["victim_seat"],
                            "steal_count": ev["steal_count"],
                            "froze": ev["froze"],
                            "val": U[ev["seat"] - 1][ev["gift_id"]],
                            "table_talk": ev["table_talk"],
                            "private_thought": ev["private_thought"],
                        }
                        for ev in g["events"]
                    ],
                }
            )
        if len(hier_transcripts) >= 2:
            break

    return {
        "meta": {
            "model": summary["model"],
            "effort": summary["effort"],
            "date": summary["date"],
            "n_economies": summary["n_economies"],
        },
        "regimes": regimes,
        "contrasts": summary["contrasts"],
        "hierarchy_audit": summary["hierarchy_audit"],
        "verified_stats": verified,
        "eb_opt_eval": eb_eval,
        "vs_bots": vs_bots_rows(base_exact_u, ckpts, opus_games, verified),
        "mixed_arena": mixed_arena,
        "opus_scaling": opus_scaling,
        "gpt6luna": luna_raw,
        "hier_transcripts": hier_transcripts,
    }


def build_pilot_transcripts() -> dict:
    helium = json.loads((ROOT / "pilot_results_gemini-4-helium.json").read_text())
    haiku = json.loads((ROOT / "pilot_results_claude-haiku-5-5.json").read_text())
    wtp = json.loads((ROOT / "wtp_matrix_gemini-4-helium.json").read_text())

    gname_to_id = {g.name: g.gid for g in GIFTS}
    pname_to_obj = {p.name: p for p in PERSONAS}
    U_persona = wtp["U_persona"]

    def convert_game(src_game: dict, tid: str, title: str, subtitle: str, model: str) -> dict:
        seat_names = src_game["seat_order"]
        seat_pids = [pname_to_obj[nm].pid for nm in seat_names]
        U_seat = [U_persona[pid] for pid in seat_pids]
        name_to_seat = {nm: idx + 1 for idx, nm in enumerate(seat_names)}
        return {
            "id": tid,
            "title": title,
            "subtitle": subtitle,
            "model": model,
            "seats": [{"seat": idx + 1, "name": nm, "role": pname_to_obj[nm].role} for idx, nm in enumerate(seat_names)],
            "gifts": [{"gid": g.gid, "name": g.name, "cue": g.wrapper_cue} for g in GIFTS],
            "U": U_seat,
            "events": [
                {
                    "round": ev["round"],
                    "seat": ev["seat"],
                    "action": ev["action"],
                    "gift_id": gname_to_id[ev["gift"]],
                    "victim_seat": name_to_seat[ev["victim"]] if ev["victim"] else None,
                    "steal_count": ev["steal_count"],
                    "froze": ev["froze"],
                    "val": U_seat[ev["seat"] - 1][gname_to_id[ev["gift"]]],
                    "table_talk": ev["table_talk"],
                    "private_thought": ev["private_thought"],
                }
                for ev in src_game["events"]
            ],
        }

    transcripts = [
        convert_game(
            helium["transcripts"]["llm_party"][0],
            "pilot_helium_llm_party_0",
            "Gemini 4 Helium: named coworkers, real gifts (game 1)",
            "Coworker prompt · gift values set by asking a model as each coworker · identical boxes · table talk",
            "gemini-4-helium",
        ),
        convert_game(
            haiku["transcripts"]["llm_party"][0],
            "pilot_haiku_llm_party_0",
            "Claude Haiku 5.5: named coworkers, real gifts (game 1)",
            "Coworker prompt · same gift values and box order as Gemini 4 Helium game 1",
            "claude-haiku-5-5",
        ),
    ]

    pilot_compare = []
    for mode, label in [
        ("llm_numeric", "Maximize prompt"),
        ("llm_party", "Coworker prompt, identical boxes"),
        ("llm_party_cues", "Coworker prompt, wrapping clues"),
    ]:
        h1 = helium["summary"][mode]
        h2 = haiku["summary"][mode]
        pilot_compare.append(
            {
                "mode": label,
                "helium_mean": round_half_away(h1["mean_usd"], 2),
                "helium_surplus": round_half_away(h1["surplus_captured_pct"], 1),
                "helium_steals": round_half_away(h1["avg_steals"], 2),
                "helium_pass_ev": round_half_away(h1["diagnostics"]["pos_ev_passed_pct"], 1),
                "haiku_mean": round_half_away(h2["mean_usd"], 2),
                "haiku_surplus": round_half_away(h2["surplus_captured_pct"], 1),
                "haiku_steals": round_half_away(h2["avg_steals"], 2),
                "haiku_pass_ev": round_half_away(h2["diagnostics"]["pos_ev_passed_pct"], 1),
            }
        )

    return {
        "wtp": {
            "personas": [{"name": p.name, "role": p.role, "bio": p.bio} for p in PERSONAS],
            "gifts": [{"gid": g.gid, "name": g.name, "description": g.description, "cue": g.wrapper_cue} for g in GIFTS],
            "U_persona": U_persona,
            "stats": helium["wtp_stats"],
        },
        "pilot_compare": pilot_compare,
        "transcripts": transcripts,
    }


def build_neutral() -> dict:
    """Neutral-prompt headline numbers: average final gift by turn ($), and how often a player
    takes the best available gift by the job title of whoever holds it (%, 300 decisions a cell)."""
    out_dir = ROOT / "study_neutral"
    facts = json.loads((out_dir / "facts.json").read_text())
    swap = json.loads((out_dir / "results.json").read_text())["swap"]
    models = ["haiku", "luna"]

    def rates(prompt_key: str) -> dict:
        return {
            m: {h: round_half_away(100 * swap[m][prompt_key]["steal_best_rate"][h], 1) for h in ["vp", "middle", "intern"]}
            for m in models
        }

    return {
        "turn": {m: facts[f"{m}|neutral_titles"]["by_seat"] for m in models},
        "swap": {"neutral": rates("neutral"), "social": rates("original")},  # results.json calls the social prompt "original"
    }


SETTING_NOTES = {
    "N=10, common value U(0,1), unlimited steals, once/round, no P1 bonus": "10 players who value every gift alike, no limit on steals",
    "N=6, additive 0.5g+0.5ε, 3-steal cap, once/round, no P1 bonus": "6 players whose tastes half agree, 3 steals per gift",
    "N=15, multiplicative g·U(0.1,1.9), 3-steal cap, no-steal-back, no P1 bonus": "15 players, 3 steals per gift, no stealing straight back",
    "N=29, i.i.d. U(0,1), unlimited steals, once/round, P1 final turn": "29 players with unrelated tastes, last swap for player 1",
    "N=29, 0.7q+√.51ε, unlimited steals, once/round, P1 final turn": "29 players with correlated tastes, last swap for player 1",
    "N=29, 2 alternating camps ±N(0,0.2), unlimited steals, once/round, P1 final turn": "29 players split into two camps, last swap for player 1",
}


def main():
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating 2013 audit dataset (10,000 runs, strict > Casselman)...")
    audit = run_2013_audit_data()
    print("Compiling 30-economy study tables, verified CIs, Opus scaling, Luna, and mixed arena...")
    study_v2 = build_study_v2_tables()
    print("Compiling office-party real-gift comparison...")
    pilot = build_pilot_transcripts()
    lit_bench = json.loads((STUDY_DIR / "literature_benchmark.json").read_text())
    for env in lit_bench["environments"]:
        env["label"] = env["label"].replace(" — Indep", ": independent tastes").replace(" — Corr ρ=.7", ": similar tastes").replace(" — Polarized", ": two camps").replace("Casselman / 538", "Casselman").replace(" & ", " and ")
        env["desc"] = SETTING_NOTES[env["desc"]]

    packs = pack_manifest()
    payload = {
        "generated_at": "2026-12-24",
        "audit_2013": audit,
        "neutral": build_neutral(),
        "study_v2": study_v2,
        "pilot": pilot,
        "all_transcripts": pilot["transcripts"] + study_v2["hier_transcripts"],
        "transcript_packs": packs,
        "total_recorded_llm_games": sum(p["count"] for p in packs),
        "literature_benchmark": lit_bench,
    }
    out_js = WEB_DIR / "data.js"
    out_js.write_text("window.WE_DATA = " + json.dumps(round_floats(payload), separators=(",", ":")) + ";\n")
    print(f"Wrote {out_js} ({out_js.stat().st_size / 1024:.1f} KB)")
    print("2013 Audit summary:")
    for k, s in audit["scenarios"].items():
        print(f"  {k:<15}: mean={s['mean_u']:.4f} surp={s['surplus_pct']}% S1={s['seats'][0]['mean_u']:.4f} S2={s['seats'][1]['mean_u']:.4f} S6={s['seats'][5]['mean_u']:.4f} p6_fav={s['p6_fav_pp']:+.2f}pp p6_worst={s['p6_worst_pp']:+.2f}pp")


if __name__ == "__main__":
    main()
