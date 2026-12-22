"""Classical White Elephant strategies (2013 Max Ghenis, Casselman/538, Ghosh-Mahdian, social cost)."""

from __future__ import annotations

import numpy as np
from engine import GameStateView, PolicyFn


def ghosh_mahdian_thresholds(n_players: int) -> np.ndarray:
    """Backward-induction steal thresholds for U(0,1) from Ghosh & Mahdian (2008/2010).

    theta[k] is threshold when k unopened gifts remain after the current decision
    (so for seat index 0..N-1 in Casselman's formulation, index N-1 has theta=0.5,
    earlier players have strictly lower thresholds because stealing risks getting stolen from).
    """
    theta = np.zeros(n_players, dtype=float)
    theta[0] = 0.5
    for k in range(1, n_players):
        theta[k] = theta[k - 1] - (theta[k - 1] ** 2) / 2.0
    # theta[0] corresponds to last player (1 unopened gift left); reverse so index = seat
    return theta[::-1]


def make_policy(
    strategy: str,
    U_row: np.ndarray,
    rng: np.random.Generator,
    social_cost: float = 0.0,
    max_steals: int = 3,
    u_min: float | None = None,
    u_max: float | None = None,
) -> PolicyFn:
    """Create a classical policy function for one seat given its private utility row U_row."""
    n = len(U_row)
    gm_thetas = ghosh_mahdian_thresholds(n)
    lo = float(U_row.min()) if u_min is None else u_min
    hi = float(U_row.max()) if u_max is None else u_max

    def _best_stealable(stealable_ids: list[int]) -> tuple[int, float]:
        best_g = max(stealable_ids, key=lambda g: U_row[g])
        return best_g, float(U_row[best_g])

    def _mean_opened(opened_ids: list[int]) -> float:
        return float(np.mean([U_row[g] for g in opened_ids]))

    def policy(view: GameStateView) -> tuple[str, int | None, str, str]:
        if view.is_player1_bonus_turn:
            # Player 1 final swap: steal best available if strictly better than current gift (minus social_cost)
            my_gift = next(g.gift_id for g in view.gifts if g.owner == view.seat)
            my_val = float(U_row[my_gift])
            if not view.stealable_ids:
                return ("keep", my_gift, "", "")
            best_g, best_v = _best_stealable(view.stealable_ids)
            if best_v > my_val + social_cost:
                return ("steal", best_g, "", "")
            return ("keep", my_gift, "", "")

        if not view.stealable_ids:
            return ("open", None, "", "")

        best_g, best_v = _best_stealable(view.stealable_ids)

        if strategy == "never_steal":
            return ("open", None, "", "")

        if strategy == "always_steal":
            return ("steal", best_g, "", "")

        if strategy == "naive_2013":
            # Max Ghenis (2013) & Casselman Strategy #1:
            # p = (# stealable) / (# stealable + # unopened)
            prob = len(view.stealable_ids) / (len(view.stealable_ids) + len(view.unopened_ids))
            if rng.random() < prob:
                return ("steal", best_g, "", "")
            return ("open", None, "", "")

        if strategy == "casselman_mean":
            # Casselman Strategy #5 (yankee_swap.R:54): steal iff value > mean of all opened gifts (strict >)
            expected = _mean_opened(view.opened_ids)
            if best_v > expected + social_cost:
                return ("steal", best_g, "", "")
            return ("open", None, "", "")

        if strategy == "casselman_mean_ge":
            # Variant with >= (matches the 60 historical mixed-arena games)
            expected = _mean_opened(view.opened_ids)
            if best_v >= expected + social_cost:
                return ("steal", best_g, "", "")
            return ("open", None, "", "")

        if strategy == "fixed_mean":
            # Fixed population-mean threshold (steal iff value > midpoint of [lo, hi])
            mid = 0.5 * (lo + hi)
            if best_v > mid + social_cost:
                return ("steal", best_g, "", "")
            return ("open", None, "", "")

        if strategy == "freeze_lock":
            # Prefer locking an about-to-freeze gift (steals == max_steals - 1) if strictly above mean;
            # else fall back to Casselman strict mean threshold
            expected = _mean_opened(view.opened_ids)
            locks = [
                g_id
                for g_id in view.stealable_ids
                if view.gifts[g_id].steals == max_steals - 1
            ]
            if locks:
                lock_g, lock_v = _best_stealable(locks)
                if lock_v > expected + social_cost:
                    return ("steal", lock_g, "", "")
            if best_v > expected + social_cost:
                return ("steal", best_g, "", "")
            return ("open", None, "", "")

        if strategy == "ghosh_mahdian":
            # Scale Ghosh-Mahdian U(0,1) threshold to [lo, hi]
            rem_idx = max(0, min(n - 1, n - len(view.unopened_ids)))
            thresh_01 = gm_thetas[rem_idx]
            thresh = lo + thresh_01 * (hi - lo)
            if best_v > thresh + social_cost:
                return ("steal", best_g, "", "")
            return ("open", None, "", "")

        if strategy == "social_cost_bot":
            # Quigley-style behavioral threshold with social cost
            expected = _mean_opened(view.opened_ids)
            if best_v > expected + social_cost:
                return ("steal", best_g, "", "")
            return ("open", None, "", "")

        raise ValueError(f"Unknown strategy: {strategy}")

    return policy
