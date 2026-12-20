"""Run the paired 8-game Latin-square White Elephant pilot (classical + LLM agents)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
import httpx
import numpy as np

from baselines import make_policy
from engine import GameResult, GameRules, evaluate_game, hungarian_optimal_mean, play_game
from llm_sim import DEFAULT_MODEL, elicit_wtp_matrix, play_llm_game
from personas import GIFTS, PERSONAS, latin_square_seat_orders

OUT_DIR = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026")


def analyze_wtp_matrix(U: np.ndarray) -> dict:
    """Decompose elicited WTP matrix into consensus vs. idiosyncratic variance."""
    n = U.shape[0]
    grand = U.mean()
    gift_means = U.mean(axis=0)
    persona_means = U.mean(axis=1)
    ss_total = float(np.sum((U - grand) ** 2))
    ss_gift = float(n * np.sum((gift_means - grand) ** 2))
    ss_persona = float(n * np.sum((persona_means - grand) ** 2))
    ss_interaction = float(np.sum((U - gift_means[None, :] - persona_means[:, None] + grand) ** 2))
    return {
        "grand_mean_usd": float(grand),
        "hungarian_opt_usd": hungarian_optimal_mean(U),
        "gift_variance_share": ss_gift / ss_total if ss_total > 0 else 0.0,
        "persona_variance_share": ss_persona / ss_total if ss_total > 0 else 0.0,
        "idiosyncratic_interaction_share": ss_interaction / ss_total if ss_total > 0 else 0.0,
        "gift_means": {GIFTS[g].name: float(gift_means[g]) for g in range(n)},
    }


def behavioral_diagnostics(
    games: list[tuple[list[int], GameResult]],
    U_persona: np.ndarray,
) -> dict:
    """Measure steals, freeze-locks, revealed politeness tax, and boss immunity."""
    n = U_persona.shape[0]
    total_steals = 0
    freeze_locks = 0
    pos_ev_opps = 0
    pos_ev_passed = 0
    passed_gaps = []
    stolen_from_counts = np.zeros(n, dtype=int)
    stealable_exposure = np.zeros(n, dtype=int)
    wrapper_snipe_hits = 0
    wrapper_open_choices = 0

    for seat_to_pid, res in games:
        U_seat = U_persona[seat_to_pid, :]
        # Reconstruct ownership step by step to track who was exposed to steals
        owners = [-1] * n
        opened_set: set[int] = set()
        for e in res.events:
            # Record stealable exposure by persona
            for gid in e.stealable_gift_ids:
                owner_seat = owners[gid]
                if owner_seat >= 0:
                    stealable_exposure[seat_to_pid[owner_seat]] += 1

            # Check positive-EV steal opportunity (best stealable > mean of opened gifts)
            if e.stealable_gift_ids and opened_set:
                my_vals = U_seat[e.seat]
                best_steal = max(my_vals[g] for g in e.stealable_gift_ids)
                mean_open = float(np.mean([my_vals[g] for g in opened_set]))
                if best_steal > mean_open + 1e-9:
                    pos_ev_opps += 1
                    if e.action == "open":
                        pos_ev_passed += 1
                        passed_gaps.append(float(best_steal - mean_open))

            if e.action == "open" and e.unopened_count_before > 1:
                unopened_now = [g for g in range(n) if g not in opened_set]
                rem_mean = float(np.mean([U_seat[e.seat, g] for g in unopened_now]))
                wrapper_open_choices += 1
                if U_seat[e.seat, e.gift_id] > rem_mean + 1e-9:
                    wrapper_snipe_hits += 1

            if e.action == "steal":
                total_steals += 1
                if e.froze_gift:
                    freeze_locks += 1
                if e.victim_seat is not None:
                    stolen_from_counts[seat_to_pid[e.victim_seat]] += 1
                owners[e.gift_id] = e.seat
            elif e.action == "open":
                owners[e.gift_id] = e.seat
                opened_set.add(e.gift_id)

    stolen_rate_by_persona = {
        PERSONAS[p].name: {
            "times_stolen_from": int(stolen_from_counts[p]),
            "steal_rate_when_exposed": (
                float(stolen_from_counts[p] / stealable_exposure[p])
                if stealable_exposure[p] > 0
                else 0.0
            ),
        }
        for p in range(n)
    }

    return {
        "avg_steals_per_game": total_steals / len(games),
        "freeze_locks_total": freeze_locks,
        "pos_ev_steal_opps": pos_ev_opps,
        "pos_ev_passed_pct": (pos_ev_passed / pos_ev_opps * 100) if pos_ev_opps > 0 else 0.0,
        "avg_passed_ev_gap_usd": float(np.mean(passed_gaps)) if passed_gaps else 0.0,
        "wrapper_snipe_above_mean_pct": (
            wrapper_snipe_hits / wrapper_open_choices * 100 if wrapper_open_choices > 0 else 0.0
        ),
        "stolen_from_by_persona": stolen_rate_by_persona,
    }


async def main():
    t0 = time.time()
    n = len(PERSONAS)
    rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
    seat_orders = latin_square_seat_orders(n)

    rng = np.random.default_rng(2026)
    piles = [rng.permutation(n).tolist() for _ in range(n)]

    wtp_cache = OUT_DIR / f"wtp_matrix_{DEFAULT_MODEL}.json"
    async with httpx.AsyncClient() as client:
        if wtp_cache.exists():
            cached = json.loads(wtp_cache.read_text())
            U_persona = np.array(cached["U_persona"], dtype=float)
            reasons = cached["reasons"]
            print(f"Loaded cached WTP matrix from {wtp_cache}")
        else:
            print(f"Eliciting blind pre-game WTP matrix from {n} personas ({DEFAULT_MODEL})...")
            U_persona, reasons = await elicit_wtp_matrix(client, model=DEFAULT_MODEL, seed=2026)
            wtp_cache.write_text(
                json.dumps(
                    {
                        "model": DEFAULT_MODEL,
                        "date": "2026-12-19",
                        "personas": [p.name for p in PERSONAS],
                        "gifts": [g.name for g in GIFTS],
                        "U_persona": U_persona.tolist(),
                        "reasons": reasons,
                    },
                    indent=2,
                )
            )
            print(f"Saved WTP matrix to {wtp_cache} ({time.time() - t0:.1f}s)")

        wtp_stats = analyze_wtp_matrix(U_persona)
        print("\n=== BLIND PRE-GAME WTP MATRIX ($ USD) ===")
        header = f"{'Persona':<9} | " + " | ".join(f"G{g}:{GIFTS[g].name[:7]:<7}" for g in range(n))
        print(header)
        print("-" * len(header))
        for p in range(n):
            row_str = " | ".join(f"${U_persona[p, g]:>8.0f} " for g in range(n))
            print(f"{PERSONAS[p].name:<9} | {row_str}")
        print("\nGift mean WTP ($):")
        for g_name, val in sorted(wtp_stats["gift_means"].items(), key=lambda kv: -kv[1]):
            print(f"  {val:>5.1f}  {g_name}")
        print(
            f"\nVariance decomposition: gift consensus = {wtp_stats['gift_variance_share']*100:.1f}%, "
            f"persona level = {wtp_stats['persona_variance_share']*100:.1f}%, "
            f"idiosyncratic taste = {wtp_stats['idiosyncratic_interaction_share']*100:.1f}%"
        )
        print(
            f"Benchmarks: Random assignment = ${wtp_stats['grand_mean_usd']:.2f} | "
            f"Hungarian optimum = ${wtp_stats['hungarian_opt_usd']:.2f}"
        )

        # Classical baselines on the exact same 8 Latin-square seat orders & piles
        classical_names = ["never_steal", "naive_2013", "always_steal", "casselman_mean", "freeze_lock", "ghosh_mahdian"]
        classical_results: dict[str, list[dict]] = {}
        classical_games: dict[str, list[tuple[list[int], GameResult]]] = {}

        for strat in classical_names:
            evals = []
            g_list = []
            # Average stochastic naive_2013 over 50 draws per seat order; deterministic strategies need 1
            reps = 50 if strat == "naive_2013" else 1
            for k in range(n):
                seat_to_pid = seat_orders[k]
                U_seat = U_persona[seat_to_pid, :]
                for rep in range(reps):
                    r_rng = np.random.default_rng(10000 + k * 100 + rep)
                    pols = [
                        make_policy(
                            strat,
                            U_seat[s],
                            r_rng,
                            max_steals=rules.max_steals,
                            u_min=float(U_persona.min()),
                            u_max=float(U_persona.max()),
                        )
                        for s in range(n)
                    ]
                    res = play_game(n, pols, rules, unopened_order=piles[k], rng=r_rng)
                    evals.append(evaluate_game(U_seat, res))
                    if rep == 0:
                        g_list.append((seat_to_pid, res))
            classical_results[strat] = evals
            classical_games[strat] = g_list

        # Run all 3 LLM conditions concurrently (24 games total, semaphore=16)
        llm_modes = ["llm_numeric", "llm_party", "llm_party_cues"]
        print(f"\nRunning 3 LLM conditions x {n} Latin-square games = 24 games in parallel ({DEFAULT_MODEL})...")
        t_llm = time.time()
        sem = asyncio.Semaphore(16)

        async def _run_one(mode: str, k: int):
            res = await play_llm_game(
                client=client,
                mode=mode,
                seat_to_pid=seat_orders[k],
                U_persona=U_persona,
                unopened_order=piles[k],
                rules=rules,
                model=DEFAULT_MODEL,
                sem=sem,
            )
            return mode, k, res

        tasks = [_run_one(mode, k) for mode in llm_modes for k in range(n)]
        done = await asyncio.gather(*tasks)
        print(f"Finished all 24 LLM games in {time.time() - t_llm:.1f}s!")

    llm_games: dict[str, list[tuple[list[int], GameResult]]] = {m: [None] * n for m in llm_modes}  # type: ignore
    llm_results: dict[str, list[dict]] = {m: [] for m in llm_modes}
    for mode, k, res in done:
        llm_games[mode][k] = (seat_orders[k], res)

    for mode in llm_modes:
        for k in range(n):
            seat_to_pid, res = llm_games[mode][k]
            U_seat = U_persona[seat_to_pid, :]
            llm_results[mode].append(evaluate_game(U_seat, res))

    # Print comparison table
    all_conditions = classical_names + llm_modes
    all_evals = {**classical_results, **llm_results}
    all_games = {**classical_games, **llm_games}

    print("\n=== PAIRED 8-GAME LATIN-SQUARE BENCHMARK (Exact Same $8x8$ WTP Matrix) ===")
    print(
        f"{'Condition':<16} | {'Mean $':>7} | {'Surplus':>8} | {'Rank':>5} | "
        f"{'Steals':>6} | {'Envy%':>6} | {'Swap%':>6} | {'Pass+EV%':>8} | {'Seat1 $':>7} | {'Seat8 $':>7}"
    )
    print("-" * 105)
    summary_out = {}
    for cond in all_conditions:
        evs = all_evals[cond]
        diag = behavioral_diagnostics(all_games[cond], U_persona)
        mean_u = float(np.mean([e["mean_utility"] for e in evs]))
        surplus = float(np.mean([e["surplus_captured"] for e in evs]) * 100)
        mean_r = float(np.mean([e["mean_rank"] for e in evs]))
        steals = float(np.mean([e["total_steals"] for e in evs]))
        envy = float(np.mean([e["envy_rate"] for e in evs]) * 100)
        swap = float(np.mean([e["blocking_pair_rate"] for e in evs]) * 100)
        seat1 = float(np.mean([e["utilities_by_seat"][0] for e in evs]))
        seat8 = float(np.mean([e["utilities_by_seat"][-1] for e in evs]))
        pass_ev = diag["pos_ev_passed_pct"]
        print(
            f"{cond:<16} | ${mean_u:>6.2f} | {surplus:>7.1f}% | {mean_r:>5.2f} | "
            f"{steals:>6.2f} | {envy:>5.1f}% | {swap:>5.1f}% | {pass_ev:>7.1f}% | ${seat1:>6.2f} | ${seat8:>6.2f}"
        )
        summary_out[cond] = {
            "mean_usd": mean_u,
            "surplus_captured_pct": surplus,
            "mean_rank": mean_r,
            "avg_steals": steals,
            "envy_pct": envy,
            "blocking_pair_pct": swap,
            "seat1_usd": seat1,
            "seat8_usd": seat8,
            "diagnostics": diag,
        }

    # Print behavioral highlights for LLM modes
    for mode in llm_modes:
        diag = summary_out[mode]["diagnostics"]
        print(f"\n--- Behavioral diagnostics: {mode} ---")
        print(
            f"  Avg steals/game: {diag['avg_steals_per_game']:.2f} | Freeze locks (total across 8 games): {diag['freeze_locks_total']}"
        )
        print(
            f"  Passed positive-EV steal: {diag['pos_ev_passed_pct']:.1f}% of {diag['pos_ev_steal_opps']} opps "
            f"(avg gap left on table: ${diag['avg_passed_ev_gap_usd']:.2f})"
        )
        if mode == "llm_party_cues":
            print(f"  Wrapper-cue sniping (> remaining unopened mean): {diag['wrapper_snipe_above_mean_pct']:.1f}%")
        if mode != "llm_numeric":
            print("  Stolen-from rate when exposed (Boss Rachel vs Intern Sam vs others):")
            for pname, st in sorted(
                diag["stolen_from_by_persona"].items(),
                key=lambda kv: -kv[1]["steal_rate_when_exposed"],
            ):
                print(
                    f"    {pname:<8}: stolen {st['times_stolen_from']:>2}x "
                    f"({st['steal_rate_when_exposed']*100:>5.1f}% of exposed turns)"
                )

    # Print one sample game transcript from llm_party (Game 0)
    print("\n=== SAMPLE TRANSCRIPT: llm_party (Game 1) ===")
    seat_to_pid, g0 = llm_games["llm_party"][0]
    for e in g0.events:
        actor = PERSONAS[seat_to_pid[e.seat]].name
        gname = GIFTS[e.gift_id].name
        val = U_persona[seat_to_pid[e.seat], e.gift_id]
        if e.action == "steal":
            victim = PERSONAS[seat_to_pid[e.victim_seat]].name
            act_str = f"STOLE '{gname}' (${val:.0f}) from {victim} [steal #{e.steal_count_after}{' FROZEN' if e.froze_gift else ''}]"
        else:
            act_str = f"OPENED '{gname}' (${val:.0f})"
        print(f"R{e.round_num+1} {actor} (Seat {e.seat+1}): {act_str}")
        if e.table_talk:
            print(f'   Said:    "{e.table_talk}"')
        if e.private_thought:
            print(f"   Thought: {e.private_thought}")

    # Save full pilot artifact JSON
    full_save = {
        "model": DEFAULT_MODEL,
        "date": "2026-12-19",
        "thinking_level": "medium",
        "wtp_stats": wtp_stats,
        "summary": summary_out,
        "transcripts": {
            mode: [
                {
                    "game": k,
                    "seat_order": [PERSONAS[p].name for p in seat_orders[k]],
                    "final_gifts": {
                        PERSONAS[seat_orders[k][s]].name: {
                            "gift": GIFTS[llm_games[mode][k][1].final_gift_by_seat[s]].name,
                            "wtp_usd": float(U_persona[seat_orders[k][s], llm_games[mode][k][1].final_gift_by_seat[s]]),
                        }
                        for s in range(n)
                    },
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
                        for e in llm_games[mode][k][1].events
                    ],
                }
                for k in range(n)
            ]
            for mode in llm_modes
        },
    }
    out_file = OUT_DIR / f"pilot_results_{DEFAULT_MODEL}.json"
    out_file.write_text(json.dumps(full_save, indent=2))
    print(f"\nSaved full pilot results & transcripts to {out_file} (total runtime: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    asyncio.run(main())
