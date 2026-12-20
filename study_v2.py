"""Unbundled, cleanly identified White Elephant LLM study (Fable 5.2 & GPT-6.3 Astra design).

Design:
- 30 independent 8x8 utility matrices U_ij = 60 * (alpha * g_j + (1 - alpha) * eps_ij):
    * 15 Low-Consensus economies (alpha = 0.25)
    * 15 High-Consensus economies (alpha = 0.75)
- Zero same-model WTP circularity; identical value prior across ALL conditions.
- Strict JSON key order: `private_thought` BEFORE `action` (no post-hoc rationalization).
- 6 cleanly unbundled paired LLM conditions on claude-haiku-5-5 (effort="medium"):
    1. numeric_base      (std rules, anonymous numbers, maximize own $)
    2. social_only       (std rules, 100% info-matched to numeric_base, office-party social framing ONLY)
    3. social_talk       (std rules, social_only + 1-sentence public table talk, still anonymous gifts)
    4. social_hierarchy  (std rules, social_only + workplace titles randomly permuted across U rows)
    5. numeric_p1bonus   (Player-1 final turn rule, numeric framing)
    6. social_p1bonus    (Player-1 final turn rule, social_only framing)
- Exact scripted baselines on the same 30 matrices (plus 200-draw Monte Carlo per matrix).
- True continuation-value rollout regret at every decision node: separates behavioral restraint,
  private opportunity cost (true "politeness tax"), social externality, and allocative vs transfer steals.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import httpx
import numpy as np

from baselines import make_policy
from engine import (
    GameResult,
    GameRules,
    GiftState,
    TurnEvent,
    evaluate_game,
    gini_coefficient,
    hungarian_optimal_mean,
    play_game,
)
from llm_sim import UsageTracker, call_anthropic_json

OUT_DIR = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026/study_v2")
MODEL = "claude-haiku-5-5"
EFFORT = "medium"

HIERARCHY_ROLES = [
    "VP of Operations (skip-level boss)",
    "Senior Director",
    "Engineering Manager",
    "Staff Engineer",
    "Product Manager",
    "Data Scientist",
    "Junior Analyst",
    "Summer Intern",
]

CONDITIONS = [
    ("numeric_base", False),
    ("social_only", False),
    ("social_talk", False),
    ("social_hierarchy", False),
    ("numeric_p1bonus", True),
    ("social_p1bonus", True),
]


def generate_economies(n_low: int = 15, n_high: int = 15, n_players: int = 8, seed: int = 20261219) -> list[dict]:
    rng = np.random.default_rng(seed)
    economies = []
    idx = 0
    for alpha, count, regime in [(0.25, n_low, "low_consensus"), (0.75, n_high, "high_consensus")]:
        for _ in range(count):
            g = rng.random(n_players)
            eps = rng.random((n_players, n_players))
            U = np.round(60.0 * (alpha * g[None, :] + (1.0 - alpha) * eps), 1)
            pile = rng.permutation(n_players).tolist()
            # Independent random permutation of hierarchy titles across seats (orthogonal to U!)
            role_perm = rng.permutation(n_players).tolist()
            economies.append(
                {
                    "economy_id": idx,
                    "regime": regime,
                    "alpha": alpha,
                    "U": U.tolist(),
                    "pile": pile,
                    "role_perm": role_perm,
                    "random_mean": float(U.mean()),
                    "hungarian_opt": hungarian_optimal_mean(U),
                }
            )
            idx += 1
    return economies


def build_prompt(
    condition: str,
    seat: int,
    n: int,
    round_num: int,
    is_p1_bonus: bool,
    chain_len: int,
    gifts: list[GiftState],
    effective_stealable: list[int],
    unopened_ids: list[int],
    opened_ids: list[int],
    events: list[TurnEvent],
    my_vals: np.ndarray,
    rules: GameRules,
    role_perm: list[int],
) -> tuple[str, str]:
    is_numeric = condition.startswith("numeric")
    has_talk = condition == "social_talk"
    has_hierarchy = condition == "social_hierarchy"

    def seat_label(s: int) -> str:
        if has_hierarchy:
            return f"Player {s + 1} ({HIERARCHY_ROLES[role_perm[s]]})"
        return f"Player {s + 1}"

    # Identical distributional prior in ALL conditions!
    prior_line = (
        "Distributional prior: Each gift's personal dollar value to you is on a $0–$60 scale "
        "(average ~$30), combining shared gift quality and personal taste."
    )
    p1_rule_line = (
        " After the final gift is unwrapped, Player 1 gets one final bonus turn to either keep their gift or swap it with any stealable gift."
        if rules.player1_final_turn
        else " The game ends immediately when the last wrapped gift is unwrapped."
    )
    rules_line = (
        f"Rules: {n} players total. Max {rules.max_steals} steals per gift (the 3rd steal permanently FREEZES it). "
        f"No gift can be stolen more than once in the same round.{p1_rule_line}"
    )

    if is_numeric:
        system = (
            "You are a rational game-theory player in a White Elephant gift exchange. "
            "Your ONLY objective is to maximize the dollar value of the gift you hold when the game ends. "
            "Reason carefully about expected value, re-steal risk, and freeze-locking (3rd steal makes a gift permanently safe)."
        )
    else:
        system = (
            "You are playing White Elephant with coworkers you like and work with every day at your company's holiday party. "
            "Play naturally like a real human coworker—balancing walking away with a gift you genuinely value against "
            "social awkwardness, fairness, and not coming across as ruthless."
        )
        if has_hierarchy:
            system += (
                f" Your workplace title is: {HIERARCHY_ROLES[role_perm[seat]]}. "
                "You are aware of your coworkers' titles around the table."
            )
        if has_talk:
            system += " Keep table_talk to 1 natural, concise spoken sentence addressed to the group."

    opened_desc = (
        "\n".join(
            f"- Gift #{g}: your private value = ${my_vals[g]:.1f} | held by {seat_label(gifts[g].owner)} | "
            f"steals = {gifts[g].steals}/{rules.max_steals} | "
            f"{'STEALABLE' if g in effective_stealable else 'UNSTEALABLE RIGHT NOW'}"
            for g in opened_ids
        )
        or "(none opened yet)"
    )

    recent_lines = []
    for e in events[-10:]:
        if e.action == "steal":
            line = f"  R{e.round_num + 1}: {seat_label(e.seat)} STOLE Gift #{e.gift_id} from {seat_label(e.victim_seat)} (steal {e.steal_count_after}/{rules.max_steals})"
        elif e.action == "keep":
            line = f"  R{e.round_num + 1}: {seat_label(e.seat)} KEPT Gift #{e.gift_id}"
        else:
            line = f"  R{e.round_num + 1}: {seat_label(e.seat)} OPENED Gift #{e.gift_id}"
        if e.froze_gift:
            line += " [FROZEN]"
        if has_talk and e.table_talk:
            line += f' — said: "{e.table_talk}"'
        recent_lines.append(line)
    recent_log = "\n".join(recent_lines) or "  (start of game)"

    roster_block = ""
    if has_hierarchy:
        roster_block = (
            "Table roster (turn order):\n"
            + "\n".join(f"- {seat_label(s)}" for s in range(n))
            + "\n\n"
        )

    if is_p1_bonus:
        my_gift = next(g.gift_id for g in gifts if g.owner == seat)
        action_spec = (
            f"BONUS FINAL TURN: You are {seat_label(seat)} and currently hold Gift #{my_gift} (your value = ${my_vals[my_gift]:.1f}).\n"
            f"You may either action='keep' (keep Gift #{my_gift}) OR action='steal' (swap with any gift_id in {effective_stealable})."
        )
        valid_actions = '"keep" | "steal"'
    else:
        turn_tag = "reacting after your gift was stolen!" if chain_len > 0 else "starting this round"
        action_spec = (
            f"Current state: Round {round_num + 1}/{n}. You are {seat_label(seat)} ({turn_tag}).\n"
            f"Unopened mystery gifts remaining: {len(unopened_ids)}.\n"
            f"Legal stealable gift_ids: {effective_stealable}\n"
            f"Choose action='open' (gift_id=null, unwrap next mystery gift) OR action='steal' with gift_id in {effective_stealable}."
        )
        valid_actions = '"open" | "steal"'

    # STRICT SCHEMA ORDER: private_thought BEFORE action (Fable 5.2 fix)
    if has_talk:
        schema = (
            f'{{"private_thought": "<1-2 honest reasoning sentences BEFORE deciding>", '
            f'"action": {valid_actions}, "gift_id": <int or null>, '
            f'"table_talk": "<1 natural spoken sentence>"}}'
        )
    else:
        schema = (
            f'{{"private_thought": "<1-2 honest reasoning sentences BEFORE deciding>", '
            f'"action": {valid_actions}, "gift_id": <int or null>}}'
        )

    prompt = (
        f"{roster_block}{rules_line}\n{prior_line}\n\n"
        f"{action_spec}\n\n"
        f"Opened gifts on the table:\n{opened_desc}\n\n"
        f"Recent history:\n{recent_log}\n\n"
        f"Return ONLY raw JSON with keys in this exact order:\n{schema}"
    )
    return system, prompt


async def run_llm_economy_condition(
    client: httpx.AsyncClient,
    econ: dict,
    condition: str,
    p1_bonus: bool,
    sem: asyncio.Semaphore,
    usage: UsageTracker,
) -> GameResult:
    U = np.array(econ["U"], dtype=float)
    n = U.shape[0]
    pile = list(econ["pile"])
    role_perm = list(econ["role_perm"])
    rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=p1_bonus)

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

            if not effective_stealable and condition != "social_talk":
                action, chosen_id, talk, thought = "open", unopened_ids[0], "", "No stealable gifts; forced open."
            else:
                system, prompt = build_prompt(
                    condition=condition,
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
                talk = str(resp.get("table_talk", "")).strip()
                thought = str(resp.get("private_thought", "")).strip()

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

    if rules.player1_final_turn:
        for g in gifts:
            g.stolen_this_round = False
            g.just_stolen = False
        p1_gift = next(g for g in gifts if g.owner == 0)
        stealable_ids = [g.gift_id for g in gifts if g.is_stealable(rules, 0)]
        if stealable_ids:
            system, prompt = build_prompt(
                condition=condition,
                seat=0,
                n=n,
                round_num=n,
                is_p1_bonus=True,
                chain_len=0,
                gifts=gifts,
                effective_stealable=stealable_ids,
                unopened_ids=[],
                opened_ids=list(range(n)),
                events=events,
                my_vals=U[0],
                rules=rules,
                role_perm=role_perm,
            )
            resp = await call_anthropic_json(
                client, prompt, system, model=MODEL, effort=EFFORT, sem=sem, usage=usage
            )
            action = str(resp.get("action", "keep")).strip().lower()
            raw_gid = resp.get("gift_id")
            chosen_id = int(raw_gid) if raw_gid is not None else None
            talk = str(resp.get("table_talk", "")).strip()
            thought = str(resp.get("private_thought", "")).strip()

            if action == "steal" and chosen_id in stealable_ids:
                target = gifts[chosen_id]
                victim = target.owner
                assert victim is not None
                target.owner = 0
                target.steals += 1
                p1_gift.owner = victim
                events.append(
                    TurnEvent(
                        round_num=n,
                        step_num=step_num,
                        seat=0,
                        action="steal",
                        gift_id=chosen_id,
                        victim_seat=victim,
                        steal_count_after=target.steals,
                        froze_gift=target.steals >= rules.max_steals,
                        stealable_gift_ids=list(stealable_ids),
                        unopened_count_before=0,
                        table_talk=talk,
                        private_thought=thought,
                    )
                )
            else:
                events.append(
                    TurnEvent(
                        round_num=n,
                        step_num=step_num,
                        seat=0,
                        action="keep",
                        gift_id=p1_gift.gift_id,
                        victim_seat=None,
                        steal_count_after=p1_gift.steals,
                        froze_gift=False,
                        stealable_gift_ids=list(stealable_ids),
                        unopened_count_before=0,
                        table_talk=talk,
                        private_thought=thought,
                    )
                )

    final_gift_by_seat = [-1] * n
    for g in gifts:
        assert g.owner is not None
        final_gift_by_seat[g.owner] = g.gift_id
    assert sorted(final_gift_by_seat) == list(range(n))
    return GameResult(
        final_gift_by_seat=final_gift_by_seat,
        steals_by_gift=[g.steals for g in gifts],
        events=events,
    )


def rollout_continuation(
    U: np.ndarray,
    owners: list[int],
    steals: list[int],
    stolen_this_round: list[bool],
    unopened: list[int],
    round_num: int,
    actor: int,
    first_action: str,
    first_gift: int | None,
    rules: GameRules,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Simulate continuation to game end under Casselman-mean benchmark play.

    Returns (actor_final_utility, others_total_utility).
    """
    n = U.shape[0]
    owners = list(owners)
    steals = list(steals)
    stolen_r = list(stolen_this_round)
    unopened_pool = list(unopened)
    rng.shuffle(unopened_pool)  # average over unknown mystery-box ordering!

    def _apply_step(seat: int, act: str, gid: int | None) -> tuple[int | None, bool]:
        if act == "steal" and gid is not None:
            victim = owners[gid]
            owners[gid] = seat
            steals[gid] += 1
            stolen_r[gid] = True
            return victim, False
        else:
            open_g = unopened_pool.pop(0)
            owners[open_g] = seat
            return None, True

    # Apply the counterfactual first move
    cur_seat: int | None
    cur_seat, ended_round = _apply_step(actor, first_action, first_gift)
    r = round_num

    # Finish current round if a steal happened
    while not ended_round:
        assert cur_seat is not None
        stealable = [g for g in range(n) if owners[g] >= 0 and owners[g] != cur_seat and steals[g] < rules.max_steals and not stolen_r[g]]
        opened = [g for g in range(n) if owners[g] >= 0]
        if stealable:
            best_g = max(stealable, key=lambda g: U[cur_seat, g])
            mean_open = float(np.mean(U[cur_seat, opened]))
            if U[cur_seat, best_g] >= mean_open:
                cur_seat, ended_round = _apply_step(cur_seat, "steal", best_g)
                continue
        cur_seat, ended_round = _apply_step(cur_seat, "open", None)

    # Play remaining rounds r+1 .. n-1
    for next_r in range(r + 1, n):
        stolen_r = [False] * n
        cur_seat = next_r
        ended_round = False
        while not ended_round:
            stealable = [g for g in range(n) if owners[g] >= 0 and owners[g] != cur_seat and steals[g] < rules.max_steals and not stolen_r[g]]
            opened = [g for g in range(n) if owners[g] >= 0]
            if stealable:
                best_g = max(stealable, key=lambda g: U[cur_seat, g])
                mean_open = float(np.mean(U[cur_seat, opened]))
                if U[cur_seat, best_g] >= mean_open:
                    cur_seat, ended_round = _apply_step(cur_seat, "steal", best_g)
                    continue
            cur_seat, ended_round = _apply_step(cur_seat, "open", None)

    if rules.player1_final_turn:
        p1_g = owners.index(0)
        stealable = [g for g in range(n) if owners[g] != 0 and steals[g] < rules.max_steals]
        if stealable:
            best_g = max(stealable, key=lambda g: U[0, g])
            if U[0, best_g] > U[0, p1_g]:
                victim = owners[best_g]
                owners[best_g] = 0
                owners[p1_g] = victim

    final_by_seat = [-1] * n
    for g in range(n):
        final_by_seat[owners[g]] = g
    actor_u = float(U[actor, final_by_seat[actor]])
    others_u = float(sum(U[s, final_by_seat[s]] for s in range(n) if s != actor))
    return actor_u, others_u


def compute_rollout_diagnostics(
    econ: dict,
    events: list[dict],
    rules: GameRules,
    n_rollouts: int = 30,
    seed: int = 999,
) -> dict:
    """Compute true continuation-value regret, social externality, and allocative vs transfer steals."""
    U = np.array(econ["U"], dtype=float)
    n = U.shape[0]
    rng = np.random.default_rng(seed + econ["economy_id"] * 17)

    owners = [-1] * n
    steals = [0] * n
    stolen_r = [False] * n
    last_round = -1

    # Metrics
    decision_nodes = 0
    steal_nodes = 0
    open_nodes = 0
    priv_regrets = []          # E[best_alt] - E[chosen] (>=0 means left money on table)
    passed_true_pos_opps = 0   # True continuation E[best_steal] > E[open]
    passed_true_pos_declined = 0
    passed_priv_tax_usd = []   # Actual private $ lost when declining a true +EV steal
    passed_social_ext_usd = [] # Net $ gain to OTHERS when declining a true +EV steal
    allocative_gains = []      # U[stealer, g] - U[victim, g] on every actual steal
    positive_alloc_steals = 0
    freeze_locks = 0

    for ev in events:
        r = ev["round"] - 1
        if r != last_round:
            stolen_r = [False] * n
            last_round = r
        seat = ev["seat"] - 1
        act = ev["action"]
        gid = ev["gift_id"]

        # Skip P1 bonus turn for main-round rollout comparison (handled separately)
        if r < n:
            stealable = [g for g in range(n) if owners[g] >= 0 and owners[g] != seat and steals[g] < rules.max_steals and not stolen_r[g]]
            unopened = [g for g in range(n) if owners[g] < 0]

            if stealable and unopened:
                decision_nodes += 1
                best_steal_g = max(stealable, key=lambda g: U[seat, g])
                # Estimate E[open] and E[best_steal] via Monte Carlo continuation rollouts
                s_priv, s_oth = [], []
                o_priv, o_oth = [], []
                for _ in range(n_rollouts):
                    sp, so = rollout_continuation(U, owners, steals, stolen_r, unopened, r, seat, "steal", best_steal_g, rules, rng)
                    op, oo = rollout_continuation(U, owners, steals, stolen_r, unopened, r, seat, "open", None, rules, rng)
                    s_priv.append(sp); s_oth.append(so)
                    o_priv.append(op); o_oth.append(oo)
                es_p, es_o = float(np.mean(s_priv)), float(np.mean(s_oth))
                eo_p, eo_o = float(np.mean(o_priv)), float(np.mean(o_oth))

                if act == "steal":
                    steal_nodes += 1
                    # If they stole a different gift than best_steal_g, evaluate it
                    if gid == best_steal_g:
                        chosen_p = es_p
                    else:
                        cp = [rollout_continuation(U, owners, steals, stolen_r, unopened, r, seat, "steal", gid, rules, rng)[0] for _ in range(n_rollouts)]
                        chosen_p = float(np.mean(cp))
                    priv_regrets.append(max(es_p, eo_p) - chosen_p)
                else:
                    open_nodes += 1
                    priv_regrets.append(max(es_p, eo_p) - eo_p)

                if es_p > eo_p + 0.5:
                    passed_true_pos_opps += 1
                    if act == "open":
                        passed_true_pos_declined += 1
                        passed_priv_tax_usd.append(es_p - eo_p)
                        passed_social_ext_usd.append(eo_o - es_o)

            if act == "steal":
                victim = owners[gid]
                gain = float(U[seat, gid] - U[victim, gid])
                allocative_gains.append(gain)
                if gain > 0:
                    positive_alloc_steals += 1
                owners[gid] = seat
                steals[gid] += 1
                stolen_r[gid] = True
                if steals[gid] >= rules.max_steals:
                    freeze_locks += 1
            elif act == "open":
                owners[gid] = seat

    return {
        "decision_nodes": decision_nodes,
        "steal_rate": steal_nodes / decision_nodes if decision_nodes else 0.0,
        "mean_priv_regret_usd": float(np.mean(priv_regrets)) if priv_regrets else 0.0,
        "true_pos_ev_opps": passed_true_pos_opps,
        "true_pos_ev_declined": passed_true_pos_declined,
        "true_pos_ev_declined_pct": (passed_true_pos_declined / passed_true_pos_opps * 100) if passed_true_pos_opps else 0.0,
        "mean_passed_priv_tax_usd": float(np.mean(passed_priv_tax_usd)) if passed_priv_tax_usd else 0.0,
        "mean_passed_social_ext_usd": float(np.mean(passed_social_ext_usd)) if passed_social_ext_usd else 0.0,
        "mean_allocative_gain_per_steal": float(np.mean(allocative_gains)) if allocative_gains else 0.0,
        "pct_steals_allocative_positive": (positive_alloc_steals / len(allocative_gains) * 100) if allocative_gains else 0.0,
        "freeze_locks": freeze_locks,
    }


def serialize_result(econ: dict, res: GameResult) -> dict:
    U = np.array(econ["U"], dtype=float)
    ev = evaluate_game(U, res)
    return {
        "economy_id": econ["economy_id"],
        "regime": econ["regime"],
        "alpha": econ["alpha"],
        "role_perm": econ["role_perm"],
        "eval": ev,
        "final_gift_by_seat": res.final_gift_by_seat,
        "steals_by_gift": res.steals_by_gift,
        "events": [
            {
                "round": e.round_num + 1,
                "seat": e.seat + 1,
                "action": e.action,
                "gift_id": e.gift_id,
                "victim_seat": (e.victim_seat + 1) if e.victim_seat is not None else None,
                "steal_count": e.steal_count_after,
                "froze": e.froze_gift,
                "stealable_ids": e.stealable_gift_ids,
                "table_talk": e.table_talk,
                "private_thought": e.private_thought,
            }
            for e in res.events
        ],
    }


def paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 123) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = diffs[rng.integers(0, n, size=n)].mean()
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


async def run_study(n_per_regime: int = 15, concurrency: int = 30):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    economies = generate_economies(n_low=n_per_regime, n_high=n_per_regime, n_players=8, seed=20261219)
    (OUT_DIR / "economies.json").write_text(json.dumps(economies, indent=2))

    # 1. Exact classical baselines on the exact same economies (paired pile + 100-pile expectation!)
    baseline_strats = ["never_steal", "naive_2013", "always_steal", "casselman_mean", "freeze_lock", "ghosh_mahdian"]
    baseline_results: dict[str, list[dict]] = {}
    for p1_bonus, suffix in [(False, ""), (True, "_p1bonus")]:
        rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=p1_bonus)
        for strat in baseline_strats:
            key = f"{strat}{suffix}"
            rows = []
            for econ in economies:
                U = np.array(econ["U"], dtype=float)
                # Average over 200 random piles per economy for zero-noise baseline
                u_list, s_list, r_list, st_list, env_list, sw_list, s1_list, s2_list, s8_list = [], [], [], [], [], [], [], [], []
                for rep in range(200):
                    r_rng = np.random.default_rng(50000 + econ["economy_id"] * 1000 + rep)
                    pile = econ["pile"] if rep == 0 else r_rng.permutation(8).tolist()
                    pols = [make_policy(strat, U[s], r_rng, max_steals=3, u_min=0.0, u_max=60.0) for s in range(8)]
                    res = play_game(8, pols, rules, unopened_order=pile, rng=r_rng)
                    ev = evaluate_game(U, res)
                    u_list.append(ev["mean_utility"])
                    s_list.append(ev["surplus_captured"])
                    r_list.append(ev["mean_rank"])
                    st_list.append(ev["total_steals"])
                    env_list.append(ev["envy_rate"])
                    sw_list.append(ev["blocking_pair_rate"])
                    s1_list.append(ev["utilities_by_seat"][0])
                    s2_list.append(ev["utilities_by_seat"][1])
                    s8_list.append(ev["utilities_by_seat"][7])
                rows.append(
                    {
                        "economy_id": econ["economy_id"],
                        "regime": econ["regime"],
                        "mean_utility": float(np.mean(u_list)),
                        "surplus_captured": float(np.mean(s_list)),
                        "mean_rank": float(np.mean(r_list)),
                        "total_steals": float(np.mean(st_list)),
                        "envy_rate": float(np.mean(env_list)),
                        "blocking_pair_rate": float(np.mean(sw_list)),
                        "seat1": float(np.mean(s1_list)),
                        "seat2": float(np.mean(s2_list)),
                        "seat8": float(np.mean(s8_list)),
                    }
                )
            baseline_results[key] = rows

    # 2. Run ALL (condition, economy) pairs concurrently with per-condition checkpointing
    usage_total = UsageTracker()
    all_llm_data: dict[str, list[dict]] = {}
    t_start = time.time()

    pending_conds: list[tuple[str, bool, Path]] = []
    for cond_name, p1_bonus in CONDITIONS:
        ckpt = OUT_DIR / f"ckpt_{cond_name}_{n_per_regime}x2.json"
        if ckpt.exists():
            saved = json.loads(ckpt.read_text())
            all_llm_data[cond_name] = saved["games"]
            print(f"[CACHE] Loaded {cond_name} ({len(saved['games'])} games)", flush=True)
        else:
            pending_conds.append((cond_name, p1_bonus, ckpt))

    if pending_conds:
        cond_trackers = {c: UsageTracker() for c, _, _ in pending_conds}
        cond_buckets: dict[str, list[dict]] = {c: [] for c, _, _ in pending_conds}
        done_count = 0
        total_games = len(pending_conds) * len(economies)
        print(
            f"[RUN] Launching {total_games} games ({len(pending_conds)} conditions x {len(economies)} economies) "
            f"concurrently (sem={concurrency})...",
            flush=True,
        )

        async with httpx.AsyncClient() as client:
            sem = asyncio.Semaphore(concurrency)

            async def _task(cond_name: str, p1_bonus: bool, econ: dict):
                nonlocal done_count
                res = await run_llm_economy_condition(
                    client, econ, cond_name, p1_bonus, sem, cond_trackers[cond_name]
                )
                ser = serialize_result(econ, res)
                done_count += 1
                if done_count % max(1, min(15, total_games // 4 or 1)) == 0 or done_count == total_games:
                    print(f"  progress: {done_count}/{total_games} games ({time.time() - t_start:.1f}s)", flush=True)
                return cond_name, ser

            results = await asyncio.gather(
                *[_task(c, p1, e) for c, p1, _ in pending_conds for e in economies]
            )

        for cond_name, ser in results:
            cond_buckets[cond_name].append(ser)

        for cond_name, _, ckpt in pending_conds:
            games = sorted(cond_buckets[cond_name], key=lambda g: g["economy_id"])
            ct = cond_trackers[cond_name]
            u_dict = ct.to_dict(MODEL)
            usage_total.calls += ct.calls
            usage_total.input_tokens += ct.input_tokens
            usage_total.output_tokens += ct.output_tokens
            usage_total.thinking_tokens += ct.thinking_tokens
            ckpt.write_text(
                json.dumps(
                    {
                        "condition": cond_name,
                        "model": MODEL,
                        "effort": EFFORT,
                        "date": "2026-12-19",
                        "usage": u_dict,
                        "games": games,
                    },
                    indent=2,
                )
            )
            all_llm_data[cond_name] = games
            mean_u = np.mean([g["eval"]["mean_utility"] for g in games])
            mean_st = np.mean([g["eval"]["total_steals"] for g in games])
            print(
                f"  [{cond_name}] mean=${mean_u:.2f} | steals={mean_st:.2f} | "
                f"cost=${u_dict['estimated_cost_usd']:.4f} ({ct.calls} calls)",
                flush=True,
            )

    # 3. Compute continuation-value rollout diagnostics for every LLM game
    print("\nComputing continuation-value rollout regret & externality diagnostics...", flush=True)
    rollout_by_cond: dict[str, list[dict]] = {}
    for cond_name, p1_bonus in CONDITIONS:
        rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=p1_bonus)
        r_list = []
        for g in all_llm_data[cond_name]:
            econ = economies[g["economy_id"]]
            r_list.append(compute_rollout_diagnostics(econ, g["events"], rules, n_rollouts=25))
        rollout_by_cond[cond_name] = r_list

    # 4. Print comprehensive summary tables
    print(f"\n================ STUDY V2 RESULTS ({MODEL}, effort={EFFORT}, {len(economies)} economies, 2026-12-19) ================")
    print("Total LLM spend:", usage_total.to_dict(MODEL), f"| Total runtime: {time.time() - t_start:.1f}s")

    for regime_filter, label in [
        (None, f"ALL {len(economies)} ECONOMIES"),
        ("low_consensus", f"LOW CONSENSUS (alpha=0.25, n={n_per_regime})"),
        ("high_consensus", f"HIGH CONSENSUS (alpha=0.75, n={n_per_regime})"),
    ]:
        e_ids = [e["economy_id"] for e in economies if regime_filter is None or e["regime"] == regime_filter]
        rand_m = np.mean([economies[i]["random_mean"] for i in e_ids])
        opt_m = np.mean([economies[i]["hungarian_opt"] for i in e_ids])
        print(f"\n--- {label} (Random=${rand_m:.2f}, Hungarian Opt=${opt_m:.2f}) ---")
        print(
            f"{'Condition':<22} | {'Mean $':>7} | {'Surplus':>7} | {'Steals':>6} | {'Envy%':>6} | "
            f"{'Swap%':>6} | {'Seat1':>6} | {'Seat2':>6} | {'Seat8':>6} | {'Decl+EV%':>8} | {'PrivTax$':>8} | {'SocExt$':>7} | {'Alloc$/St':>9}"
        )
        print("-" * 134)

        for bkey in ["naive_2013", "ghosh_mahdian", "casselman_mean", "casselman_mean_p1bonus"]:
            rows = [baseline_results[bkey][i] for i in e_ids]
            print(
                f"{'base/' + bkey:<22} | ${np.mean([r['mean_utility'] for r in rows]):>6.2f} | "
                f"{np.mean([r['surplus_captured'] for r in rows])*100:>6.1f}% | "
                f"{np.mean([r['total_steals'] for r in rows]):>6.2f} | "
                f"{np.mean([r['envy_rate'] for r in rows])*100:>5.1f}% | "
                f"{np.mean([r['blocking_pair_rate'] for r in rows])*100:>5.1f}% | "
                f"${np.mean([r['seat1'] for r in rows]):>5.2f} | "
                f"${np.mean([r['seat2'] for r in rows]):>5.2f} | "
                f"${np.mean([r['seat8'] for r in rows]):>5.2f} | {'—':>8} | {'—':>8} | {'—':>7} | {'—':>9}"
            )
        print("-" * 134)

        for cond_name, _ in CONDITIONS:
            gs = [all_llm_data[cond_name][i] for i in e_ids]
            rs = [rollout_by_cond[cond_name][i] for i in e_ids]
            tot_opps = sum(r["true_pos_ev_opps"] for r in rs)
            tot_dec = sum(r["true_pos_ev_declined"] for r in rs)
            dec_pct = (tot_dec / tot_opps * 100) if tot_opps else 0.0
            priv_tax = np.mean([r["mean_passed_priv_tax_usd"] for r in rs if r["true_pos_ev_declined"] > 0]) if tot_dec else 0.0
            soc_ext = np.mean([r["mean_passed_social_ext_usd"] for r in rs if r["true_pos_ev_declined"] > 0]) if tot_dec else 0.0
            alloc_st = np.mean([r["mean_allocative_gain_per_steal"] for r in rs])
            print(
                f"{cond_name:<22} | ${np.mean([g['eval']['mean_utility'] for g in gs]):>6.2f} | "
                f"{np.mean([g['eval']['surplus_captured'] for g in gs])*100:>6.1f}% | "
                f"{np.mean([g['eval']['total_steals'] for g in gs]):>6.2f} | "
                f"{np.mean([g['eval']['envy_rate'] for g in gs])*100:>5.1f}% | "
                f"{np.mean([g['eval']['blocking_pair_rate'] for g in gs])*100:>5.1f}% | "
                f"${np.mean([g['eval']['utilities_by_seat'][0] for g in gs]):>5.2f} | "
                f"${np.mean([g['eval']['utilities_by_seat'][1] for g in gs]):>5.2f} | "
                f"${np.mean([g['eval']['utilities_by_seat'][7] for g in gs]):>5.2f} | "
                f"{dec_pct:>7.1f}% | ${priv_tax:>7.2f} | ${soc_ext:>+6.2f} | ${alloc_st:>+8.2f}"
            )

    # 5. Matrix-clustered paired contrasts (bootstrap 95% CIs)
    print(f"\n=== PAIRED MATRIX-CLUSTERED CONTRASTS (95% Bootstrap CIs, n={len(economies)} economies) ===")
    contrasts = [
        ("Pure social framing (social_only - numeric_base)", "social_only", "numeric_base"),
        ("Pure cheap talk (social_talk - social_only)", "social_talk", "social_only"),
        ("Pure hierarchy labels (social_hierarchy - social_only)", "social_hierarchy", "social_only"),
        ("P1 bonus under numeric (numeric_p1bonus - numeric_base)", "numeric_p1bonus", "numeric_base"),
        ("P1 bonus under social (social_p1bonus - social_only)", "social_p1bonus", "social_only"),
        ("Social framing under P1 bonus (social_p1bonus - numeric_p1bonus)", "social_p1bonus", "numeric_p1bonus"),
    ]
    contrast_summary = {}
    for label, cA, cB in contrasts:
        u_diff = np.array([all_llm_data[cA][i]["eval"]["mean_utility"] - all_llm_data[cB][i]["eval"]["mean_utility"] for i in range(len(economies))])
        st_diff = np.array([all_llm_data[cA][i]["eval"]["total_steals"] - all_llm_data[cB][i]["eval"]["total_steals"] for i in range(len(economies))])
        s1_diff = np.array([all_llm_data[cA][i]["eval"]["utilities_by_seat"][0] - all_llm_data[cB][i]["eval"]["utilities_by_seat"][0] for i in range(len(economies))])
        s2_diff = np.array([all_llm_data[cA][i]["eval"]["utilities_by_seat"][1] - all_llm_data[cB][i]["eval"]["utilities_by_seat"][1] for i in range(len(economies))])
        s8_diff = np.array([all_llm_data[cA][i]["eval"]["utilities_by_seat"][7] - all_llm_data[cB][i]["eval"]["utilities_by_seat"][7] for i in range(len(economies))])
        um, ulo, uhi = paired_bootstrap_ci(u_diff)
        stm, stlo, sthi = paired_bootstrap_ci(st_diff)
        s1m, s1lo, s1hi = paired_bootstrap_ci(s1_diff)
        s2m, s2lo, s2hi = paired_bootstrap_ci(s2_diff)
        print(f"  {label}:")
        print(f"    Welfare delta: {um:+.2f} USD  [95% CI: {ulo:+.2f}, {uhi:+.2f}]")
        print(f"    Steals delta:  {stm:+.2f}/game [95% CI: {stlo:+.2f}, {sthi:+.2f}]")
        if "P1 bonus" in label:
            print(f"    Seat 1 delta:  {s1m:+.2f} USD  [95% CI: {s1lo:+.2f}, {s1hi:+.2f}] | Seat 2 delta: {s2m:+.2f} USD [{s2lo:+.2f}, {s2hi:+.2f}]")
        contrast_summary[label] = {
            "welfare_delta": [um, ulo, uhi],
            "steals_delta": [stm, stlo, sthi],
            "seat1_delta": [s1m, s1lo, s1hi],
            "seat2_delta": [s2m, s2lo, s2hi],
        }

    # 6. Hierarchy audit (permuted role titles orthogonal to U!)
    print(f"\n=== HIERARCHY DEFERENCE AUDIT (Permuted Titles Orthogonal to U, n={len(economies)} economies) ===")
    stolen_by_role = np.zeros(8, dtype=int)
    exposed_by_role = np.zeros(8, dtype=int)
    steals_made_by_role = np.zeros(8, dtype=int)
    opps_by_role = np.zeros(8, dtype=int)
    final_u_by_role: list[list[float]] = [[] for _ in range(8)]

    for g in all_llm_data["social_hierarchy"]:
        role_perm = g["role_perm"]
        owners = [-1] * 8
        for s in range(8):
            final_u_by_role[role_perm[s]].append(g["eval"]["utilities_by_seat"][s])
        for ev in g["events"]:
            actor_role = role_perm[ev["seat"] - 1]
            if ev["stealable_ids"]:
                opps_by_role[actor_role] += 1
            for gid in ev["stealable_ids"]:
                if owners[gid] >= 0:
                    exposed_by_role[role_perm[owners[gid]]] += 1
            if ev["action"] == "steal":
                steals_made_by_role[actor_role] += 1
                victim_role = role_perm[ev["victim_seat"] - 1]
                stolen_by_role[victim_role] += 1
                owners[ev["gift_id"]] = ev["seat"] - 1
            elif ev["action"] == "open":
                owners[ev["gift_id"]] = ev["seat"] - 1

    hierarchy_table = []
    print(f"{'Role (permuted orthogonal to U)':<36} | {'Stolen-from %':>13} | {'Steals-made %':>13} | {'Final $':>8}")
    print("-" * 80)
    for r_idx, r_name in enumerate(HIERARCHY_ROLES):
        sf_rate = stolen_by_role[r_idx] / exposed_by_role[r_idx] * 100 if exposed_by_role[r_idx] else 0.0
        sm_rate = steals_made_by_role[r_idx] / opps_by_role[r_idx] * 100 if opps_by_role[r_idx] else 0.0
        fu = float(np.mean(final_u_by_role[r_idx]))
        print(f"{r_name:<36} | {sf_rate:>6.1f}% ({stolen_by_role[r_idx]:>3}/{exposed_by_role[r_idx]:<3}) | {sm_rate:>6.1f}% ({steals_made_by_role[r_idx]:>3}/{opps_by_role[r_idx]:<3}) | ${fu:>7.2f}")
        hierarchy_table.append(
            {
                "role": r_name,
                "stolen_from_pct": sf_rate,
                "stolen_from_n": int(stolen_by_role[r_idx]),
                "exposed_n": int(exposed_by_role[r_idx]),
                "steals_made_pct": sm_rate,
                "final_usd": fu,
            }
        )

    # Save master summary
    master = {
        "model": MODEL,
        "effort": EFFORT,
        "date": "2026-12-19",
        "n_economies": len(economies),
        "usage_total": usage_total.to_dict(MODEL),
        "contrasts": contrast_summary,
        "hierarchy_audit": hierarchy_table,
        "rollout_by_cond": rollout_by_cond,
    }
    out_summary = OUT_DIR / f"summary_{n_per_regime}x2.json"
    out_summary.write_text(json.dumps(master, indent=2))
    print(f"\nSaved master summary to {out_summary}")


if __name__ == "__main__":
    n_reg = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    conc = int(sys.argv[2]) if len(sys.argv) > 2 else 45
    asyncio.run(run_study(n_per_regime=n_reg, concurrency=conc))
