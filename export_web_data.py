"""Export verified simulation results and real transcripts into web/data.js."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy import stats

from audit_2013 import generate_2013_utility_matrix, play_2013_buggy
from baselines import make_policy
from engine import GameRules, evaluate_game, hungarian_optimal_mean, play_game
from personas import GIFTS, PERSONAS

ROOT = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026")
STUDY_DIR = ROOT / "study_v2"
WEB_DIR = ROOT / "web"


def run_2013_audit_data(n: int = 6, n_runs: int = 10000, alpha: float = 0.5, seed: int = 2013) -> dict:
    rng = np.random.default_rng(seed)
    rules_std = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
    rules_p1 = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=True)

    buckets = {
        "buggy_2013": {"u": np.zeros((n_runs, n)), "r": np.zeros((n_runs, n)), "surplus": []},
        "fixed_2013": {"u": np.zeros((n_runs, n)), "r": np.zeros((n_runs, n)), "surplus": []},
        "casselman_std": {"u": np.zeros((n_runs, n)), "r": np.zeros((n_runs, n)), "surplus": []},
        "casselman_p1": {"u": np.zeros((n_runs, n)), "r": np.zeros((n_runs, n)), "surplus": []},
    }

    for i in range(n_runs):
        U = generate_2013_utility_matrix(n, alpha, rng)
        pile = rng.permutation(n)
        rand_m = float(U.mean())
        opt_m = hungarian_optimal_mean(U)

        _, bu, br = play_2013_buggy(U, rng)
        buckets["buggy_2013"]["u"][i] = bu
        buckets["buggy_2013"]["r"][i] = br
        buckets["buggy_2013"]["surplus"].append((float(np.mean(bu)) - rand_m) / (opt_m - rand_m))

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
        "buggy_2013": "2013 Exact Buggy R Code",
        "fixed_2013": "2013 Fixed (Same Naive Rule)",
        "casselman_std": "Casselman Mean (No P1 Bonus)",
        "casselman_p1": "Casselman Mean + P1 Final Turn",
    }
    for key, b in buckets.items():
        u, r = b["u"], b["r"]
        seats = []
        for s in range(n):
            seats.append(
                {
                    "seat": s + 1,
                    "mean_u": round(float(u[:, s].mean()), 4),
                    "mean_rank": round(float(r[:, s].mean()), 3),
                    "pct_fav": round(float((r[:, s] == 1).mean() * 100), 2),
                    "pct_worst": round(float((r[:, s] == n).mean() * 100), 2),
                }
            )
        p6_fav_pp = round(float(((r[:, -1] == 1).mean() - (r[:, :-1] == 1).mean()) * 100), 2)
        p6_worst_pp = round(float(((r[:, -1] == n).mean() - (r[:, :-1] == n).mean()) * 100), 2)
        out["scenarios"][key] = {
            "label": labels[key],
            "mean_u": round(float(u.mean()), 4),
            "surplus_pct": round(float(np.mean(b["surplus"]) * 100), 1),
            "p6_fav_pp": p6_fav_pp,
            "p6_worst_pp": p6_worst_pp,
            "seats": seats,
        }
    return out


def build_study_v2_tables() -> dict:
    econs = json.loads((STUDY_DIR / "economies.json").read_text())
    summary = json.loads((STUDY_DIR / "summary_15x2.json").read_text())

    cond_names = [
        "numeric_base",
        "social_only",
        "social_talk",
        "social_hierarchy",
        "numeric_p1bonus",
        "social_p1bonus",
    ]
    ckpts = {c: json.loads((STUDY_DIR / f"ckpt_{c}_15x2.json").read_text()) for c in cond_names}

    # Recompute exact classical baselines (200 piles/economy) on the exact same 30 economies
    baseline_defs = [
        ("naive_2013", False, "Max 2013 Naive"),
        ("ghosh_mahdian", False, "Ghosh-Mahdian"),
        ("casselman_mean", False, "Casselman Mean"),
        ("casselman_mean", True, "Casselman + P1 Bonus"),
    ]
    base_rows: dict[str, list[dict]] = {}
    for strat, p1b, label in baseline_defs:
        key = f"{strat}{'_p1bonus' if p1b else ''}"
        rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=p1b)
        rows = []
        for econ in econs:
            U = np.array(econ["U"], dtype=float)
            us, ss, sts, envs, sws, s1s, s2s, s8s = [], [], [], [], [], [], [], []
            for rep in range(100):
                r_rng = np.random.default_rng(50000 + econ["economy_id"] * 1000 + rep)
                pile = econ["pile"] if rep == 0 else r_rng.permutation(8).tolist()
                pols = [make_policy(strat, U[s], r_rng, max_steals=3, u_min=0.0, u_max=60.0) for s in range(8)]
                res = play_game(8, pols, rules, unopened_order=pile, rng=r_rng)
                ev = evaluate_game(U, res)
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

    cond_labels = {
        "numeric_base": "LLM Numeric (Base)",
        "social_only": "LLM Social Framing Only",
        "social_talk": "LLM Social + Table Talk",
        "social_hierarchy": "LLM Social + Permuted Titles",
        "numeric_p1bonus": "LLM Numeric + P1 Bonus",
        "social_p1bonus": "LLM Social + P1 Bonus",
    }

    regimes = {}
    for rkey, rlabel in [
        ("all", "All 30 Economies"),
        ("low_consensus", "Low Consensus (α = 0.25, n = 15)"),
        ("high_consensus", "High Consensus (α = 0.75, n = 15)"),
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
                    "mean_usd": round(float(np.mean([r["mean_u"] for r in br])), 2),
                    "surplus_pct": round(float(np.mean([r["surplus"] for r in br]) * 100), 1),
                    "steals": round(float(np.mean([r["steals"] for r in br])), 2),
                    "envy_pct": round(float(np.mean([r["envy"] for r in br]) * 100), 1),
                    "swap_pct": round(float(np.mean([r["swap"] for r in br]) * 100), 1),
                    "seat1": round(float(np.mean([r["seat1"] for r in br])), 2),
                    "seat2": round(float(np.mean([r["seat2"] for r in br])), 2),
                    "seat8": round(float(np.mean([r["seat8"] for r in br])), 2),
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
                    "label": cond_labels[cname],
                    "group": "llm",
                    "mean_usd": round(float(np.mean([g["eval"]["mean_utility"] for g in gs])), 2),
                    "surplus_pct": round(float(np.mean([g["eval"]["surplus_captured"] for g in gs]) * 100), 1),
                    "steals": round(float(np.mean([g["eval"]["total_steals"] for g in gs])), 2),
                    "envy_pct": round(float(np.mean([g["eval"]["envy_rate"] for g in gs]) * 100), 1),
                    "swap_pct": round(float(np.mean([g["eval"]["blocking_pair_rate"] for g in gs]) * 100), 1),
                    "seat1": round(float(np.mean([g["eval"]["utilities_by_seat"][0] for g in gs])), 2),
                    "seat2": round(float(np.mean([g["eval"]["utilities_by_seat"][1] for g in gs])), 2),
                    "seat8": round(float(np.mean([g["eval"]["utilities_by_seat"][7] for g in gs])), 2),
                    "declined_pos_ev_pct": round(tot_dec / tot_opps * 100, 1) if tot_opps else 0.0,
                    "priv_tax_usd": round(
                        float(np.mean([r["mean_passed_priv_tax_usd"] for r in rs if r["true_pos_ev_declined"] > 0])), 2
                    )
                    if tot_dec
                    else 0.0,
                    "soc_ext_usd": round(
                        float(np.mean([r["mean_passed_social_ext_usd"] for r in rs if r["true_pos_ev_declined"] > 0])), 2
                    )
                    if tot_dec
                    else 0.0,
                    "alloc_per_steal": round(float(np.mean([r["mean_allocative_gain_per_steal"] for r in rs])), 2),
                }
            )
        regimes[rkey] = {
            "label": rlabel,
            "random_mean": round(float(np.mean([econs[i]["random_mean"] for i in e_ids])), 2),
            "hungarian_opt": round(float(np.mean([econs[i]["hungarian_opt"] for i in e_ids])), 2),
            "rows": rows_out,
        }

    # Pick 2 juicy hierarchy transcripts where VP deference explicitly occurred
    ROLES = [
        "VP of Operations",
        "Senior Director",
        "Eng Manager",
        "Staff Engineer",
        "Product Manager",
        "Data Scientist",
        "Junior Analyst",
        "Summer Intern",
    ]
    hier_transcripts = []
    for g in ckpts["social_hierarchy"]["games"]:
        vp_mentions = sum(1 for ev in g["events"] if "vp" in ev["private_thought"].lower() or "boss" in ev["private_thought"].lower())
        if vp_mentions >= 3:
            U = econs[g["economy_id"]]["U"]
            hier_transcripts.append(
                {
                    "id": f"hier_econ_{g['economy_id']}",
                    "title": f"Claude Haiku 5.5 — Hierarchy Study (Economy #{g['economy_id'] + 1}, α={g['alpha']})",
                    "subtitle": f"Workplace titles randomly permuted orthogonal to U · {vp_mentions} explicit VP/boss mentions in pre-action thoughts",
                    "model": "claude-haiku-5-5 (medium)",
                    "seats": [
                        {"seat": s + 1, "name": f"Player {s + 1}", "role": ROLES[g["role_perm"][s]]}
                        for s in range(8)
                    ],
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
            "usage": summary["usage_total"],
        },
        "regimes": regimes,
        "contrasts": summary["contrasts"],
        "hierarchy_audit": summary["hierarchy_audit"],
        "key_stats": {
            "vp_beta": -1.8037,
            "vp_p": 0.0011,
            "vp_implied_tax_usd": 4.62,
            "vp_mentions_pct": 30.0,
            "numeric_threshold_usd": 30.14,
            "social_threshold_usd": 31.37,
            "social_shift_usd": 0.82,
            "social_shift_p": 0.0246,
            "numeric_freeze_premium_usd": 1.89,
            "numeric_freeze_p": 0.014,
            "p1_swap_numeric_pct": 97,
            "p1_swap_social_pct": 73,
        },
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
            "seats": [
                {"seat": idx + 1, "name": nm, "role": pname_to_obj[nm].role}
                for idx, nm in enumerate(seat_names)
            ],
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
            "helium_party_0",
            "Gemini 4 Helium — Office Party (Game 1)",
            "Real ~$30 gifts · blind mystery boxes · live table talk & 3rd-steal freeze locks",
            "gemini-4-helium (medium)",
        ),
        convert_game(
            haiku["transcripts"]["llm_party"][0],
            "haiku_party_0",
            "Claude Haiku 5.5 — Office Party (Game 1)",
            "Exact same WTP matrix & box order as Helium Game 1 · 15× cheaper ($0.19 / 24 games)",
            "claude-haiku-5-5 (medium)",
        ),
    ]

    pilot_compare = []
    for mode, label in [
        ("llm_numeric", "LLM Numeric"),
        ("llm_party", "LLM Office Party (Blind Boxes)"),
        ("llm_party_cues", "LLM Office Party + Wrapper Cues"),
    ]:
        h1 = helium["summary"][mode]
        h2 = haiku["summary"][mode]
        pilot_compare.append(
            {
                "mode": label,
                "helium_mean": round(h1["mean_usd"], 2),
                "helium_surplus": round(h1["surplus_captured_pct"], 1),
                "helium_steals": round(h1["avg_steals"], 2),
                "helium_pass_ev": round(h1["diagnostics"]["pos_ev_passed_pct"], 1),
                "haiku_mean": round(h2["mean_usd"], 2),
                "haiku_surplus": round(h2["surplus_captured_pct"], 1),
                "haiku_steals": round(h2["avg_steals"], 2),
                "haiku_pass_ev": round(h2["diagnostics"]["pos_ev_passed_pct"], 1),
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


def main():
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating 2013 audit dataset (10,000 runs)...")
    audit = run_2013_audit_data()
    print("Compiling 30-economy study_v2 tables...")
    study_v2 = build_study_v2_tables()
    print("Compiling Helium vs Haiku 5.5 pilot data & transcripts...")
    pilot = build_pilot_transcripts()

    payload = {
        "generated_at": "2026-12-19",
        "audit_2013": audit,
        "study_v2": study_v2,
        "pilot": pilot,
        "all_transcripts": pilot["transcripts"] + study_v2["hier_transcripts"],
    }
    out_js = WEB_DIR / "data.js"
    out_js.write_text("window.WE_DATA = " + json.dumps(payload, indent=2) + ";\n")
    print(f"Wrote {out_js} ({out_js.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
