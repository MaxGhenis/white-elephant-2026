"""Paired 24-game comparison of claude-haiku-5-5 on the exact same WTP matrix & piles as gemini-4-helium."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
import httpx
import numpy as np

from engine import GameResult, GameRules, evaluate_game
from llm_sim import UsageTracker, play_llm_game
from personas import GIFTS, PERSONAS, latin_square_seat_orders
from run_pilot import behavioral_diagnostics

OUT_DIR = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026")
MODEL = "claude-haiku-5-5"
EFFORT = "medium"


async def main():
    t0 = time.time()
    n = len(PERSONAS)
    rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
    seat_orders = latin_square_seat_orders(n)

    # Identical RNG seed & piles as run_pilot.py
    rng = np.random.default_rng(2026)
    piles = [rng.permutation(n).tolist() for _ in range(n)]

    # Load exact same WTP matrix used in the gemini-4-helium pilot
    wtp_data = json.loads((OUT_DIR / "wtp_matrix_gemini-4-helium.json").read_text())
    U_persona = np.array(wtp_data["U_persona"], dtype=float)
    helium_data = json.loads((OUT_DIR / "pilot_results_gemini-4-helium.json").read_text())

    llm_modes = ["llm_numeric", "llm_party", "llm_party_cues"]
    usage = UsageTracker()
    sem = asyncio.Semaphore(16)

    print(f"Running 3 conditions x {n} Latin-square games = 24 games on {MODEL} (effort={EFFORT})...")
    async with httpx.AsyncClient() as client:
        async def _run_one(mode: str, k: int):
            res = await play_llm_game(
                client=client,
                mode=mode,
                seat_to_pid=seat_orders[k],
                U_persona=U_persona,
                unopened_order=piles[k],
                rules=rules,
                model=MODEL,
                effort=EFFORT,
                sem=sem,
                usage=usage,
            )
            return mode, k, res

        done = await asyncio.gather(*[_run_one(m, k) for m in llm_modes for k in range(n)])

    dt = time.time() - t0
    print(f"Finished 24 {MODEL} games in {dt:.1f}s!")
    print("Exact usage:", usage.to_dict(MODEL))

    haiku_games: dict[str, list[tuple[list[int], GameResult]]] = {m: [None] * n for m in llm_modes}  # type: ignore
    haiku_summary = {}

    for mode, k, res in done:
        haiku_games[mode][k] = (seat_orders[k], res)

    print("\n=== PAIRED SIDE-BY-SIDE: GEMINI 4 HELIUM vs CLAUDE HAIKU 5.5 (Identical WTP & Piles) ===")
    print(
        f"{'Model + Mode':<28} | {'Mean $':>7} | {'Surplus':>8} | {'Rank':>5} | "
        f"{'Steals':>6} | {'Envy%':>6} | {'Swap%':>6} | {'Pass+EV%':>8} | {'Seat1 $':>7} | {'Seat8 $':>7}"
    )
    print("-" * 116)

    # Print key classical anchors first
    for cname in ["naive_2013", "ghosh_mahdian", "casselman_mean"]:
        s = helium_data["summary"][cname]
        print(
            f"{'baseline / ' + cname:<28} | ${s['mean_usd']:>6.2f} | {s['surplus_captured_pct']:>7.1f}% | "
            f"{s['mean_rank']:>5.2f} | {s['avg_steals']:>6.2f} | {s['envy_pct']:>5.1f}% | "
            f"{s['blocking_pair_pct']:>5.1f}% | {s['diagnostics']['pos_ev_passed_pct']:>7.1f}% | "
            f"${s['seat1_usd']:>6.2f} | ${s['seat8_usd']:>6.2f}"
        )
    print("-" * 116)

    for mode in llm_modes:
        hs = helium_data["summary"][mode]
        print(
            f"{'helium / ' + mode:<28} | ${hs['mean_usd']:>6.2f} | {hs['surplus_captured_pct']:>7.1f}% | "
            f"{hs['mean_rank']:>5.2f} | {hs['avg_steals']:>6.2f} | {hs['envy_pct']:>5.1f}% | "
            f"{hs['blocking_pair_pct']:>5.1f}% | {hs['diagnostics']['pos_ev_passed_pct']:>7.1f}% | "
            f"${hs['seat1_usd']:>6.2f} | ${hs['seat8_usd']:>6.2f}"
        )

        evs = [evaluate_game(U_persona[seat_orders[k], :], haiku_games[mode][k][1]) for k in range(n)]
        diag = behavioral_diagnostics(haiku_games[mode], U_persona)
        row = {
            "mean_usd": float(np.mean([e["mean_utility"] for e in evs])),
            "surplus_captured_pct": float(np.mean([e["surplus_captured"] for e in evs]) * 100),
            "mean_rank": float(np.mean([e["mean_rank"] for e in evs])),
            "avg_steals": float(np.mean([e["total_steals"] for e in evs])),
            "envy_pct": float(np.mean([e["envy_rate"] for e in evs]) * 100),
            "blocking_pair_pct": float(np.mean([e["blocking_pair_rate"] for e in evs]) * 100),
            "seat1_usd": float(np.mean([e["utilities_by_seat"][0] for e in evs])),
            "seat8_usd": float(np.mean([e["utilities_by_seat"][-1] for e in evs])),
            "diagnostics": diag,
        }
        haiku_summary[mode] = row
        print(
            f"{'haiku5.5 / ' + mode:<28} | ${row['mean_usd']:>6.2f} | {row['surplus_captured_pct']:>7.1f}% | "
            f"{row['mean_rank']:>5.2f} | {row['avg_steals']:>6.2f} | {row['envy_pct']:>5.1f}% | "
            f"{row['blocking_pair_pct']:>5.1f}% | {diag['pos_ev_passed_pct']:>7.1f}% | "
            f"${row['seat1_usd']:>6.2f} | ${row['seat8_usd']:>6.2f}"
        )

    for mode in llm_modes:
        diag = haiku_summary[mode]["diagnostics"]
        print(f"\n--- Haiku 5.5 diagnostics: {mode} ---")
        print(
            f"  Avg steals/game: {diag['avg_steals_per_game']:.2f} | Freeze locks: {diag['freeze_locks_total']} | "
            f"Passed +EV steal: {diag['pos_ev_passed_pct']:.1f}% of {diag['pos_ev_steal_opps']} opps "
            f"(avg gap ${diag['avg_passed_ev_gap_usd']:.2f})"
        )
        if mode == "llm_party_cues":
            print(f"  Wrapper-cue sniping: {diag['wrapper_snipe_above_mean_pct']:.1f}%")
        if mode != "llm_numeric":
            rates = sorted(diag["stolen_from_by_persona"].items(), key=lambda kv: -kv[1]["steal_rate_when_exposed"])
            print("  Stolen-from rate: " + ", ".join(f"{k}={v['steal_rate_when_exposed']*100:.0f}%" for k, v in rates))

    out_path = OUT_DIR / "pilot_results_claude-haiku-5-5.json"
    out_path.write_text(
        json.dumps(
            {
                "model": MODEL,
                "effort": EFFORT,
                "date": "2026-12-19",
                "wtp_source": "wtp_matrix_gemini-4-helium.json (paired)",
                "usage": usage.to_dict(MODEL),
                "summary": haiku_summary,
                "transcripts": {
                    mode: [
                        {
                            "game": k,
                            "seat_order": [PERSONAS[p].name for p in seat_orders[k]],
                            "events": [
                                {
                                    "round": e.round_num + 1,
                                    "seat": e.seat + 1,
                                    "actor": PERSONAS[seat_orders[k][e.seat]].name,
                                    "action": e.action,
                                    "gift": GIFTS[e.gift_id].name,
                                    "victim": PERSONAS[seat_orders[k][e.victim_seat]].name if e.victim_seat is not None else None,
                                    "steal_count": e.steal_count_after,
                                    "froze": e.froze_gift,
                                    "table_talk": e.table_talk,
                                    "private_thought": e.private_thought,
                                }
                                for e in haiku_games[mode][k][1].events
                            ],
                        }
                        for k in range(n)
                    ]
                    for mode in llm_modes
                },
            },
            indent=2,
        )
    )
    print(f"\nSaved Haiku 5.5 results to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
