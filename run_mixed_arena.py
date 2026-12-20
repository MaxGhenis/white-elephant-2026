"""Mirrored same-table head-to-head arena: 4 Claude Haiku 5.5 agents vs 4 Casselman Mean bots.

For every one of the 30 economies (15 low consensus alpha=0.25, 15 high consensus alpha=0.75):
  - Game A: Seats 1,3,5,7 = LLM (numeric_base); Seats 2,4,6,8 = Casselman Mean bot
  - Game B: Seats 2,4,6,8 = LLM (numeric_base); Seats 1,3,5,7 = Casselman Mean bot
Because every seat (1..8) and every utility row U_i is played once by LLM and once by Casselman
in each economy, seat-order and row-level variance cancel out exactly.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
import httpx
import numpy as np

from engine import GameResult, GameRules, GiftState, TurnEvent, evaluate_game
from llm_sim import UsageTracker, call_anthropic_json
from study_v2 import EFFORT, MODEL, build_prompt, paired_bootstrap_ci

STUDY_DIR = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026/study_v2")


async def run_one_mixed_game(
    client: httpx.AsyncClient,
    econ: dict,
    llm_seats: set[int],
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

            is_llm = current_seat in llm_seats
            if not effective_stealable:
                action, chosen_id, talk, thought = (
                    "open",
                    unopened_ids[0],
                    "",
                    "No stealable gifts; forced open." if is_llm else "Bot: no stealable gifts; open.",
                )
            elif is_llm:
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
                resp = await call_anthropic_json(
                    client, prompt, system, model=MODEL, effort=EFFORT, sem=sem, usage=usage
                )
                action = str(resp.get("action", "open")).strip().lower()
                raw_gid = resp.get("gift_id")
                chosen_id = int(raw_gid) if raw_gid is not None else None
                talk = ""
                thought = str(resp.get("private_thought", "")).strip()
            else:
                # Casselman Mean Threshold (Strategy #5)
                best_g = max(effective_stealable, key=lambda g: U[current_seat, g])
                best_v = float(U[current_seat, best_g])
                mean_open = float(np.mean([U[current_seat, g] for g in opened_ids]))
                if best_v >= mean_open:
                    action, chosen_id, talk = "steal", best_g, ""
                    thought = f"Casselman bot: best stealable Gift #{best_g} (${best_v:.1f}) >= opened mean (${mean_open:.1f}) -> steal."
                else:
                    action, chosen_id, talk = "open", unopened_ids[0], ""
                    thought = f"Casselman bot: best stealable Gift #{best_g} (${best_v:.1f}) < opened mean (${mean_open:.1f}) -> open."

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
    ev = evaluate_game(U, res)
    return {
        "economy_id": econ["economy_id"],
        "regime": econ["regime"],
        "alpha": econ["alpha"],
        "llm_seats": sorted(llm_seats),
        "eval": ev,
        "final_gift_by_seat": final_gift_by_seat,
        "steals_by_gift": res.steals_by_gift,
        "events": [
            {
                "round": e.round_num + 1,
                "seat": e.seat + 1,
                "is_llm": (e.seat in llm_seats),
                "action": e.action,
                "gift_id": e.gift_id,
                "victim_seat": (e.victim_seat + 1) if e.victim_seat is not None else None,
                "steal_count": e.steal_count_after,
                "froze": e.froze_gift,
                "table_talk": e.table_talk,
                "private_thought": e.private_thought,
            }
            for e in res.events
        ],
    }


async def main():
    t0 = time.time()
    econs = json.loads((STUDY_DIR / "economies.json").read_text())
    usage = UsageTracker()
    sem = asyncio.Semaphore(40)

    seat_sets = [
        ("A", {0, 2, 4, 6}),  # Seats 1, 3, 5, 7 = LLM
        ("B", {1, 3, 5, 7}),  # Seats 2, 4, 6, 8 = LLM
    ]
    print(f"Running 60 mirrored same-table games (30 economies x 2) on {MODEL} vs Casselman Mean...")
    async with httpx.AsyncClient() as client:
        tasks = [
            run_one_mixed_game(client, econ, sset, sem, usage)
            for econ in econs
            for _, sset in seat_sets
        ]
        games = await asyncio.gather(*tasks)

    dt = time.time() - t0
    u_dict = usage.to_dict(MODEL)
    print(f"Finished 60 mixed-table games in {dt:.1f}s | usage: {u_dict}")

    # Pair A + B per economy so every seat 1..8 is played once by LLM and once by Casselman
    by_econ: dict[int, list[dict]] = {}
    for g in games:
        by_econ.setdefault(g["economy_id"], []).append(g)

    llm_econ_u = np.zeros(len(econs))
    bot_econ_u = np.zeros(len(econs))
    llm_by_seat = np.zeros((len(econs), 8))
    bot_by_seat = np.zeros((len(econs), 8))
    llm_steals_tot = 0
    bot_steals_tot = 0
    llm_froze_tot = 0
    bot_froze_tot = 0

    for eid, pair in sorted(by_econ.items()):
        assert len(pair) == 2
        for g in pair:
            lset = set(g["llm_seats"])
            utils = g["eval"]["utilities_by_seat"]
            for s in range(8):
                if s in lset:
                    llm_by_seat[eid, s] = utils[s]
                else:
                    bot_by_seat[eid, s] = utils[s]
            for ev in g["events"]:
                if ev["action"] == "steal":
                    if ev["is_llm"]:
                        llm_steals_tot += 1
                        if ev["froze"]:
                            llm_froze_tot += 1
                    else:
                        bot_steals_tot += 1
                        if ev["froze"]:
                            bot_froze_tot += 1
        llm_econ_u[eid] = llm_by_seat[eid].mean()
        bot_econ_u[eid] = bot_by_seat[eid].mean()

    summary_regimes = {}
    print("\n=== MIRRORED SAME-TABLE ARENA: CLAUDE HAIKU 5.5 vs CASSELMAN MEAN (4v4, 60 games) ===")
    for rkey, label, sl in [
        ("all", "ALL 30 ECONOMIES", slice(0, 30)),
        ("low_consensus", "LOW CONSENSUS (alpha=0.25, n=15)", slice(0, 15)),
        ("high_consensus", "HIGH CONSENSUS (alpha=0.75, n=15)", slice(15, 30)),
    ]:
        diff = llm_econ_u[sl] - bot_econ_u[sl]
        m, lo, hi = paired_bootstrap_ci(diff)
        win_pct = float((diff > 0).mean() * 100)
        lm = float(llm_econ_u[sl].mean())
        bm = float(bot_econ_u[sl].mean())
        print(
            f"  {label:<34}: LLM=${lm:.2f} vs Bot=${bm:.2f} | delta={m:+.2f} [95% CI {lo:+.2f}, {hi:+.2f}] | LLM wins {win_pct:.1f}% of economies"
        )
        summary_regimes[rkey] = {
            "label": label,
            "llm_mean_usd": round(lm, 2),
            "bot_mean_usd": round(bm, 2),
            "delta_usd": round(m, 2),
            "ci_lo": round(lo, 2),
            "ci_hi": round(hi, 2),
            "llm_win_pct": round(win_pct, 1),
        }

    print("\n=== SEAT-BY-SEAT HEAD-TO-HEAD (All 30 Economies, Exact Mirrored Seats) ===")
    seat_breakdown = []
    for s in range(8):
        d_s = llm_by_seat[:, s] - bot_by_seat[:, s]
        m, lo, hi = paired_bootstrap_ci(d_s)
        print(
            f"  Seat {s+1}: LLM=${llm_by_seat[:, s].mean():5.2f} vs Bot=${bot_by_seat[:, s].mean():5.2f} | "
            f"delta={m:+5.2f} [95% CI {lo:+5.2f}, {hi:+5.2f}]"
        )
        seat_breakdown.append(
            {
                "seat": s + 1,
                "llm_usd": round(float(llm_by_seat[:, s].mean()), 2),
                "bot_usd": round(float(bot_by_seat[:, s].mean()), 2),
                "delta_usd": round(m, 2),
                "ci_lo": round(lo, 2),
                "ci_hi": round(hi, 2),
            }
        )

    print(
        f"\nSteals made: LLM={llm_steals_tot} ({llm_froze_tot} freeze-locks) vs "
        f"Casselman Bot={bot_steals_tot} ({bot_froze_tot} freeze-locks)"
    )

    out_path = STUDY_DIR / "mixed_arena_haiku_vs_casselman.json"
    out_path.write_text(
        json.dumps(
            {
                "model": MODEL,
                "effort": EFFORT,
                "opponent": "casselman_mean",
                "date": "2026-12-19",
                "n_economies": len(econs),
                "n_games": len(games),
                "usage": u_dict,
                "regimes": summary_regimes,
                "by_seat": seat_breakdown,
                "steals": {
                    "llm_steals": llm_steals_tot,
                    "llm_freeze_locks": llm_froze_tot,
                    "bot_steals": bot_steals_tot,
                    "bot_freeze_locks": bot_froze_tot,
                },
                "games": games,
            },
            indent=2,
        )
    )
    print(f"Saved mixed arena results to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
