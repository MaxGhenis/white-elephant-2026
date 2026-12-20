"""Intelligence-scaling test: Claude Opus 5.5 vs Claude Haiku 5.5 vs Classical Bots on all 30 economies.

Same exact `numeric_base` prompt, effort="medium", identical 30 U matrices (15 alpha=0.25, 15 alpha=0.75),
and identical mystery-box piles — pure within-family capability scaling ($0.10/$0.50 -> $4/$20).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
import httpx
import numpy as np
from scipy.optimize import minimize
from scipy import stats

from baselines import make_policy
from engine import GameResult, GameRules, GiftState, TurnEvent, evaluate_game, play_game
from llm_sim import UsageTracker, call_anthropic_json
from study_v2 import (
    build_prompt,
    compute_rollout_diagnostics,
    paired_bootstrap_ci,
    serialize_result,
)

STUDY_DIR = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026/study_v2")
MODEL = "claude-opus-5-5"
EFFORT = "medium"
PRICING = (4.0, 20.0)


async def run_one_opus_game(
    client: httpx.AsyncClient,
    econ: dict,
    sem: asyncio.Semaphore,
    usage: UsageTracker,
) -> dict:
    U = np.array(econ["U"], dtype=float)
    n = U.shape[0]
    pile = list(econ["pile"])
    role_perm = list(econ["role_perm"])
    rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)

    gifts = [GiftState(gift_id=g) for g in range(n)]
    events: list[TurnEvent] = []
    step_num = 0

    for round_num in range(n):
        for g in gifts:
            g.stolen_this_round = False
            g.just_stolen = False
        current_seat = round_num
        chain_len = 0

        while True:
            stealable_ids = [g.gift_id for g in gifts if g.is_stealable(rules, current_seat)]
            unopened_ids = [g_id for g_id in pile if gifts[g_id].owner is None]
            opened_ids = [g.gift_id for g in gifts if g.owner is not None]
            effective_stealable = [] if chain_len >= rules.max_chain_len else stealable_ids

            if not effective_stealable:
                action, chosen_id, talk, thought = "open", unopened_ids[0], "", "No stealable gifts; forced open."
            else:
                system, prompt = build_prompt(
                    condition="numeric_base",
                    seat=current_seat,
                    n=n,
                    round_num=round_num,
                    is_p1_bonus=False,
                    chain_len=chain_len,
                    gifts=gifts,
                    effective_stealable=effective_stealable,
                    unopened_ids=unopened_ids,
                    opened_ids=opened_ids,
                    events=events,
                    my_vals=U[current_seat],
                    rules=rules,
                    role_perm=role_perm,
                )
                prompt_opus = prompt.replace('"private_thought"', '"reasoning"')
                resp = await call_anthropic_json(
                    client,
                    prompt_opus,
                    system,
                    model=MODEL,
                    effort=EFFORT,
                    max_tokens=3072,
                    sem=sem,
                    usage=usage,
                )
                action = str(resp.get("action", "open")).strip().lower()
                raw_gid = resp.get("gift_id")
                chosen_id = int(raw_gid) if raw_gid is not None else None
                talk = ""
                thought = str(resp.get("reasoning") or resp.get("private_thought", "")).strip()

            if action == "steal" and chosen_id in effective_stealable:
                gift = gifts[chosen_id]
                victim = gift.owner
                assert victim is not None
                for g in gifts:
                    g.just_stolen = False
                gift.owner = current_seat
                gift.steals += 1
                gift.stolen_this_round = True
                gift.just_stolen = True
                froze = gift.steals >= rules.max_steals

                events.append(
                    TurnEvent(
                        round_num=round_num,
                        step_num=step_num,
                        seat=current_seat,
                        action="steal",
                        gift_id=chosen_id,
                        victim_seat=victim,
                        steal_count_after=gift.steals,
                        froze_gift=froze,
                        stealable_gift_ids=list(effective_stealable),
                        unopened_count_before=len(unopened_ids),
                        table_talk=talk,
                        private_thought=thought,
                    )
                )
                step_num += 1
                current_seat = victim
                chain_len += 1
            else:
                open_id = unopened_ids[0]
                gift = gifts[open_id]
                gift.owner = current_seat
                for g in gifts:
                    g.just_stolen = False

                events.append(
                    TurnEvent(
                        round_num=round_num,
                        step_num=step_num,
                        seat=current_seat,
                        action="open",
                        gift_id=open_id,
                        victim_seat=None,
                        steal_count_after=0,
                        froze_gift=False,
                        stealable_gift_ids=list(effective_stealable),
                        unopened_count_before=len(unopened_ids),
                        table_talk=talk,
                        private_thought=thought,
                    )
                )
                step_num += 1
                break

    final_gift_by_seat = [-1] * n
    for g in gifts:
        assert g.owner is not None
        final_gift_by_seat[g.owner] = g.gift_id
    res = GameResult(
        final_gift_by_seat=final_gift_by_seat,
        steals_by_gift=[g.steals for g in gifts],
        events=events,
    )
    return serialize_result(econ, res)


def fit_adaptation_logit(games: list[dict], econs: list[dict]) -> dict:
    """Measure how much a model's steal decision responds to best_val, mean_opened (adaptation!), and freeze-lock."""
    rows, ys = [], []
    for g in games:
        U = np.array(econs[g["economy_id"]]["U"], dtype=float)
        owners = [-1] * 8
        steals = [0] * 8
        for ev in g["events"]:
            actor = ev["seat"] - 1
            if ev["stealable_ids"]:
                best_g = max(ev["stealable_ids"], key=lambda gid: U[actor, gid])
                opened = [gid for gid in range(8) if owners[gid] >= 0]
                mean_open = float(np.mean(U[actor, opened]))
                unopened = sum(1 for o in owners if o < 0)
                is_freeze = 1.0 if steals[best_g] == 2 else 0.0
                rows.append([1.0, U[actor, best_g], mean_open, is_freeze, unopened])
                ys.append(1 if ev["action"] == "steal" else 0)
            if ev["action"] == "steal":
                owners[ev["gift_id"]] = actor
                steals[ev["gift_id"]] += 1
            elif ev["action"] == "open":
                owners[ev["gift_id"]] = actor

    X = np.array(rows)
    y = np.array(ys)

    def nll(b):
        z = np.clip(X @ b, -30, 30)
        return np.sum(np.log1p(np.exp(z)) - y * z)

    def grad(b):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        return X.T @ (p - y)

    res = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    b = res.x
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    cov = np.linalg.inv((X.T * (p * (1 - p))) @ X)
    se = np.sqrt(np.diag(cov))
    pv = 2 * (1 - stats.norm.cdf(np.abs(b / se)))
    # How much threshold moves per +$1 in mean(opened): -b[2]/b[1] (1.0 = pure Casselman adaptation, 0.0 = rigid $30 prior!)
    adapt_weight = float(-b[2] / b[1])
    freeze_usd = float(b[3] / b[1])
    thresh_at_30 = float(-(b[0] + b[2] * 30.0 + b[4] * 4.0) / b[1])
    return {
        "n_decisions": len(y),
        "threshold_at_mean30_usd": round(thresh_at_30, 2),
        "empirical_mean_adaptation_weight": round(adapt_weight, 3),
        "empirical_mean_p": round(float(pv[2]), 4),
        "freeze_lock_premium_usd": round(freeze_usd, 2),
        "freeze_lock_p": round(float(pv[3]), 4),
    }


async def main():
    t0 = time.time()
    econs = json.loads((STUDY_DIR / "economies.json").read_text())
    haiku_games = json.loads((STUDY_DIR / "ckpt_numeric_base_15x2.json").read_text())["games"]

    ckpt = STUDY_DIR / "ckpt_opus55_numeric_base_15x2.json"
    if ckpt.exists():
        saved = json.loads(ckpt.read_text())
        opus_games = saved["games"]
        u_dict = saved["usage"]
        print(f"[CACHE] Loaded {len(opus_games)} Opus 5.5 games from {ckpt}")
    else:
        usage = UsageTracker()
        sem = asyncio.Semaphore(25)
        done_n = 0
        print(f"[RUN] Launching 30 economies of numeric_base on {MODEL} (effort={EFFORT}, sem=25)...", flush=True)

        async with httpx.AsyncClient() as client:
            async def _task(econ: dict):
                nonlocal done_n
                g = await run_one_opus_game(client, econ, sem, usage)
                done_n += 1
                if done_n % 5 == 0 or done_n == len(econs):
                    c = (usage.input_tokens * PRICING[0] + usage.output_tokens * PRICING[1]) / 1e6
                    print(f"  progress: {done_n}/{len(econs)} games ({time.time()-t0:.1f}s, ~${c:.2f} so far)", flush=True)
                return g

            opus_games = await asyncio.gather(*[_task(e) for e in econs])
        opus_games.sort(key=lambda g: g["economy_id"])
        cost = (usage.input_tokens * PRICING[0] + usage.output_tokens * PRICING[1]) / 1e6
        u_dict = {
            "calls": usage.calls,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "thinking_tokens": usage.thinking_tokens,
            "estimated_cost_usd": round(cost, 4),
        }
        ckpt.write_text(
            json.dumps(
                {
                    "condition": "numeric_base",
                    "model": MODEL,
                    "effort": EFFORT,
                    "date": "2026-12-19",
                    "usage": u_dict,
                    "games": opus_games,
                },
                indent=2,
            )
        )
        print(f"Finished 30 {MODEL} games in {time.time()-t0:.1f}s | usage: {u_dict}")

    # Exact same-pile Casselman & Naive baselines
    rules_std = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
    cas_u, gm_u, naive_u = [], [], []
    for econ in econs:
        U = np.array(econ["U"], dtype=float)
        rng = np.random.default_rng(7000 + econ["economy_id"])
        cas_u.append(evaluate_game(U, play_game(8, [make_policy("casselman_mean", U[s], rng, max_steals=3, u_min=0, u_max=60) for s in range(8)], rules_std, econ["pile"], rng))["mean_utility"])
        gm_u.append(evaluate_game(U, play_game(8, [make_policy("ghosh_mahdian", U[s], rng, max_steals=3, u_min=0, u_max=60) for s in range(8)], rules_std, econ["pile"], rng))["mean_utility"])
        nv = [
            evaluate_game(U, play_game(8, [make_policy("naive_2013", U[s], np.random.default_rng(7000 + econ["economy_id"]*200 + r), max_steals=3, u_min=0, u_max=60) for s in range(8)], rules_std, econ["pile"], np.random.default_rng(7000 + econ["economy_id"]*200 + r)))["mean_utility"]
            for r in range(100)
        ]
        naive_u.append(float(np.mean(nv)))

    opus_u = np.array([g["eval"]["mean_utility"] for g in opus_games])
    haiku_u = np.array([g["eval"]["mean_utility"] for g in haiku_games])
    opus_s = np.array([g["eval"]["surplus_captured"] for g in opus_games])
    haiku_s = np.array([g["eval"]["surplus_captured"] for g in haiku_games])
    cas_u = np.array(cas_u)
    gm_u = np.array(gm_u)
    naive_u = np.array(naive_u)

    # Rollout regret for Opus vs Haiku
    opus_roll = [compute_rollout_diagnostics(econs[g["economy_id"]], g["events"], rules_std, n_rollouts=25) for g in opus_games]
    haiku_roll = [compute_rollout_diagnostics(econs[g["economy_id"]], g["events"], rules_std, n_rollouts=25) for g in haiku_games]

    opus_logit = fit_adaptation_logit(opus_games, econs)
    haiku_logit = fit_adaptation_logit(haiku_games, econs)

    print("\n================ INTELLIGENCE SCALING: CLAUDE OPUS 5.5 vs CLAUDE HAIKU 5.5 (numeric_base) ================")
    for rkey, label, sl in [
        ("all", "ALL 30 ECONOMIES", slice(0, 30)),
        ("low_consensus", "LOW CONSENSUS (alpha=0.25, n=15)", slice(0, 15)),
        ("high_consensus", "HIGH CONSENSUS (alpha=0.75, n=15)", slice(15, 30)),
    ]:
        print(f"\n--- {label} ---")
        print(
            f"  Opus 5.5  : mean=${opus_u[sl].mean():.2f} | surplus={opus_s[sl].mean()*100:.1f}% | "
            f"steals={np.mean([g['eval']['total_steals'] for g in opus_games[sl]]):.2f} | "
            f"mean_regret=${np.mean([r['mean_priv_regret_usd'] for r in opus_roll[sl]]):.2f}"
        )
        print(
            f"  Haiku 5.5 : mean=${haiku_u[sl].mean():.2f} | surplus={haiku_s[sl].mean()*100:.1f}% | "
            f"steals={np.mean([g['eval']['total_steals'] for g in haiku_games[sl]]):.2f} | "
            f"mean_regret=${np.mean([r['mean_priv_regret_usd'] for r in haiku_roll[sl]]):.2f}"
        )
        print(f"  Casselman : mean=${cas_u[sl].mean():.2f} (exact same pile)")

        for cmp_name, base_arr in [("Haiku 5.5", haiku_u), ("Casselman Mean", cas_u), ("Ghosh-Mahdian", gm_u), ("Max 2013 Naive", naive_u)]:
            diff = opus_u[sl] - base_arr[sl]
            m, lo, hi = paired_bootstrap_ci(diff)
            win = float((diff > 0).mean() * 100)
            sig = "*" if (lo > 0 or hi < 0) else " "
            print(f"  Opus 5.5 vs {cmp_name:<15}: {m:+6.2f} USD [95% CI {lo:+6.2f}, {hi:+6.2f}] {sig} (wins {win:4.1f}%)")

    print("\n--- Strategic Adaptation Diagnostics (Logit) ---")
    print("  Haiku 5.5:", haiku_logit)
    print("  Opus 5.5 :", opus_logit)

    summary_out = {
        "model": MODEL,
        "effort": EFFORT,
        "date": "2026-12-19",
        "usage": u_dict,
        "opus_logit": opus_logit,
        "haiku_logit": haiku_logit,
        "regimes": {},
    }
    for rkey, label, sl in [
        ("all", "All 30 Economies", slice(0, 30)),
        ("low_consensus", "Low Consensus (α = 0.25, n = 15)", slice(0, 15)),
        ("high_consensus", "High Consensus (α = 0.75, n = 15)", slice(15, 30)),
    ]:
        def _cmp(arr):
            d = opus_u[sl] - arr[sl]
            m, lo, hi = paired_bootstrap_ci(d)
            return {"mean": round(m, 2), "lo": round(lo, 2), "hi": round(hi, 2), "win_pct": round(float((d > 0).mean()*100), 1), "sig": bool(lo > 0 or hi < 0)}

        summary_out["regimes"][rkey] = {
            "label": label,
            "opus_mean_usd": round(float(opus_u[sl].mean()), 2),
            "opus_surplus_pct": round(float(opus_s[sl].mean() * 100), 1),
            "opus_steals": round(float(np.mean([g["eval"]["total_steals"] for g in opus_games[sl]])), 2),
            "opus_regret_usd": round(float(np.mean([r["mean_priv_regret_usd"] for r in opus_roll[sl]])), 2),
            "opus_envy_pct": round(float(np.mean([g["eval"]["envy_rate"] for g in opus_games[sl]]) * 100), 1),
            "opus_seat1": round(float(np.mean([g["eval"]["utilities_by_seat"][0] for g in opus_games[sl]])), 2),
            "opus_seat8": round(float(np.mean([g["eval"]["utilities_by_seat"][7] for g in opus_games[sl]])), 2),
            "haiku_mean_usd": round(float(haiku_u[sl].mean()), 2),
            "haiku_surplus_pct": round(float(haiku_s[sl].mean() * 100), 1),
            "haiku_regret_usd": round(float(np.mean([r["mean_priv_regret_usd"] for r in haiku_roll[sl]])), 2),
            "casselman_mean_usd": round(float(cas_u[sl].mean()), 2),
            "vs_haiku": _cmp(haiku_u),
            "vs_casselman": _cmp(cas_u),
            "vs_ghosh_mahdian": _cmp(gm_u),
            "vs_naive_2013": _cmp(naive_u),
        }

    out_summary = STUDY_DIR / "opus55_scaling_summary.json"
    out_summary.write_text(json.dumps(summary_out, indent=2))
    print(f"\nSaved Opus 5.5 scaling summary to {out_summary}")


if __name__ == "__main__":
    asyncio.run(main())
