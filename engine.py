"""Core White Elephant / Yankee Swap simulation engine and welfare metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class GameRules:
    max_steals: int = 3
    steal_restriction: str = "once_per_round"  # "once_per_round" | "no_immediate_steal_back"
    player1_final_turn: bool = False
    max_chain_len: int = 50  # safety guard for no_immediate_steal_back loops


@dataclass
class GiftState:
    gift_id: int
    owner: int | None = None
    steals: int = 0
    stolen_this_round: bool = False
    just_stolen: bool = False

    def is_opened(self) -> bool:
        return self.owner is not None

    def is_stealable(self, rules: GameRules, current_seat: int) -> bool:
        if self.owner is None or self.owner == current_seat:
            return False
        if self.steals >= rules.max_steals:
            return False
        if rules.steal_restriction == "once_per_round" and self.stolen_this_round:
            return False
        if rules.steal_restriction == "no_immediate_steal_back" and self.just_stolen:
            return False
        return True


@dataclass
class TurnEvent:
    round_num: int
    step_num: int
    seat: int
    action: str  # "open" | "steal" | "keep"
    gift_id: int
    victim_seat: int | None
    steal_count_after: int
    froze_gift: bool
    stealable_gift_ids: list[int]
    unopened_count_before: int
    table_talk: str = ""
    private_thought: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class GameResult:
    final_gift_by_seat: list[int]
    steals_by_gift: list[int]
    events: list[TurnEvent]


@dataclass
class GameStateView:
    """Read-only snapshot passed to a policy/agent on its turn."""

    seat: int
    n_players: int
    round_num: int
    is_player1_bonus_turn: bool
    gifts: list[GiftState]
    stealable_ids: list[int]
    unopened_ids: list[int]
    opened_ids: list[int]
    events: list[TurnEvent]


# Policy returns (action, gift_id_or_None, table_talk, private_thought)
# action in {"open", "steal", "keep"}
# For "open", gift_id may be None (pick next wrapped gift from predetermined pile) or a specific unopened gift_id.
PolicyFn = Callable[[GameStateView], tuple[str, int | None, str, str]]


def play_game(
    n_players: int,
    policies: Sequence[PolicyFn],
    rules: GameRules = GameRules(),
    unopened_order: Sequence[int] | None = None,
    rng: np.random.Generator | None = None,
) -> GameResult:
    """Run a single White Elephant game to completion with strict rule enforcement."""
    if len(policies) != n_players:
        raise ValueError(f"Expected {n_players} policies, got {len(policies)}")

    if rng is None:
        rng = np.random.default_rng()

    if unopened_order is None:
        pile = list(rng.permutation(n_players))
    else:
        pile = list(unopened_order)
        if sorted(pile) != list(range(n_players)):
            raise ValueError("unopened_order must be a permutation of 0..n_players-1")

    gifts = [GiftState(gift_id=g) for g in range(n_players)]
    events: list[TurnEvent] = []
    step_num = 0

    for round_num in range(n_players):
        # Reset per-round flags at the start of every new round (fixing 2013 bug!)
        for g in gifts:
            g.stolen_this_round = False
            g.just_stolen = False

        current_seat = round_num
        chain_len = 0

        while True:
            stealable_ids = [
                g.gift_id for g in gifts if g.is_stealable(rules, current_seat)
            ]
            unopened_ids = [g_id for g_id in pile if gifts[g_id].owner is None]
            opened_ids = [g.gift_id for g in gifts if g.owner is not None]

            if not unopened_ids:
                raise RuntimeError("No unopened gifts left inside main rounds")

            # Enforce chain cap
            effective_stealable = [] if chain_len >= rules.max_chain_len else stealable_ids

            view = GameStateView(
                seat=current_seat,
                n_players=n_players,
                round_num=round_num,
                is_player1_bonus_turn=False,
                gifts=[GiftState(**g.__dict__) for g in gifts],
                stealable_ids=effective_stealable,
                unopened_ids=unopened_ids,
                opened_ids=opened_ids,
                events=list(events),
            )

            action, chosen_id, talk, thought = policies[current_seat](view)

            # Strict rule enforcement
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
                # Open a wrapped gift
                if chosen_id is not None and chosen_id in unopened_ids:
                    open_id = chosen_id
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

    # Optional house rule: Player 1 (seat 0) gets a final swap turn at the end
    if rules.player1_final_turn:
        for g in gifts:
            g.stolen_this_round = False
            g.just_stolen = False
        p1_gift = next(g for g in gifts if g.owner == 0)
        stealable_ids = [g.gift_id for g in gifts if g.is_stealable(rules, 0)]
        if stealable_ids:
            view = GameStateView(
                seat=0,
                n_players=n_players,
                round_num=n_players,
                is_player1_bonus_turn=True,
                gifts=[GiftState(**g.__dict__) for g in gifts],
                stealable_ids=stealable_ids,
                unopened_ids=[],
                opened_ids=list(range(n_players)),
                events=list(events),
            )
            action, chosen_id, talk, thought = policies[0](view)
            if action == "steal" and chosen_id in stealable_ids:
                target = gifts[chosen_id]
                victim = target.owner
                assert victim is not None
                # Standard final-turn swap: Player 1 swaps with target's owner
                target.owner = 0
                target.steals += 1
                p1_gift.owner = victim
                events.append(
                    TurnEvent(
                        round_num=n_players,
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
                        round_num=n_players,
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

    final_gift_by_seat = [-1] * n_players
    for g in gifts:
        assert g.owner is not None
        assert final_gift_by_seat[g.owner] == -1, "Duplicate owner invariant violated!"
        final_gift_by_seat[g.owner] = g.gift_id
    assert sorted(final_gift_by_seat) == list(range(n_players)), "Not a valid permutation!"

    steals_by_gift = [g.steals for g in gifts]
    return GameResult(
        final_gift_by_seat=final_gift_by_seat,
        steals_by_gift=steals_by_gift,
        events=events,
    )


def gini_coefficient(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    if x.size == 0 or np.allclose(x, 0):
        return 0.0
    if np.any(x < 0):
        x = x - x.min()
    x_sorted = np.sort(x)
    n = x_sorted.size
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x_sorted)) / (n * np.sum(x_sorted)) - (n + 1) / n)


def hungarian_optimal_mean(U: np.ndarray) -> float:
    row_ind, col_ind = linear_sum_assignment(-U)
    return float(U[row_ind, col_ind].mean())


def compute_ranks(U: np.ndarray) -> np.ndarray:
    """Exact 1-indexed rank within each player's row (1 = favorite, N = least favorite)."""
    n = U.shape[0]
    ranks = np.empty_like(U, dtype=float)
    for i in range(n):
        # Handle ties cleanly via average rank (matches R's rank(-x))
        order = np.argsort(-U[i])
        vals = U[i, order]
        r = np.empty(n, dtype=float)
        k = 0
        while k < n:
            j = k
            while j + 1 < n and vals[j + 1] == vals[k]:
                j += 1
            avg_rank = 0.5 * (k + j) + 1.0
            r[order[k : j + 1]] = avg_rank
            k = j + 1
        ranks[i] = r
    return ranks


def evaluate_game(U: np.ndarray, res: GameResult) -> dict:
    """Evaluate welfare, fairness, envy, and stability of a completed game."""
    n = U.shape[0]
    final_gifts = res.final_gift_by_seat
    utilities = np.array([U[s, final_gifts[s]] for s in range(n)], dtype=float)
    rank_mat = compute_ranks(U)
    ranks = np.array([rank_mat[s, final_gifts[s]] for s in range(n)], dtype=float)

    rand_mean = float(U.mean())
    opt_mean = hungarian_optimal_mean(U)
    mean_u = float(utilities.mean())
    surplus = (mean_u - rand_mean) / (opt_mean - rand_mean) if opt_mean > rand_mean + 1e-12 else float("nan")

    # Envy: seat s envies some other seat s' if U[s, gift(s')] > U[s, gift(s)]
    envy_count = 0
    for s in range(n):
        if np.max(U[s, :]) > utilities[s] + 1e-9:
            envy_count += 1

    # Blocking pairs (pairwise swap instability)
    blocking = 0
    total_pairs = n * (n - 1) // 2
    for i in range(n):
        for j in range(i + 1, n):
            if U[i, final_gifts[j]] > utilities[i] + 1e-9 and U[j, final_gifts[i]] > utilities[j] + 1e-9:
                blocking += 1

    return {
        "mean_utility": mean_u,
        "random_mean": rand_mean,
        "hungarian_opt": opt_mean,
        "surplus_captured": surplus,
        "mean_rank": float(ranks.mean()),
        "pct_top_choice": float(np.mean(ranks == 1.0)),
        "pct_bottom_choice": float(np.mean(ranks == float(n))),
        "envy_rate": envy_count / n,
        "blocking_pair_rate": blocking / total_pairs if total_pairs > 0 else 0.0,
        "total_steals": int(sum(res.steals_by_gift)),
        "ex_post_gini": gini_coefficient(utilities),
        "utilities_by_seat": utilities.tolist(),
        "ranks_by_seat": ranks.tolist(),
    }
