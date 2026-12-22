"""Audit the 2013 white_elephant.R bugs vs fixed 2013 vs modern strategies (N=6, 10k runs)."""

from __future__ import annotations

import numpy as np
from engine import GameRules, compute_ranks, evaluate_game, play_game
from baselines import make_policy


def generate_2013_utility_matrix(n: int, alpha: float, rng: np.random.Generator) -> np.ndarray:
    gift_u = rng.random(n)
    return alpha * gift_u[None, :] + (1.0 - alpha) * rng.random((n, n))


def play_2013_buggy(
    U: np.ndarray,
    rng: np.random.Generator,
    max_steals: int = 3,
    transpose_ranks: bool = True,
) -> tuple[list[int], list[float], list[float]]:
    """Exact port of 2013 white_elephant.R including:
    1) Stale is.stealable/is.choosable at the start of every new round
    2) Optionally transposed RankMap (rank[gift, player] instead of rank[player, gift])
       Set transpose_ranks=False to isolate the stale-flag gameplay bug alone.
    """
    n = U.shape[0]
    steals = np.zeros(n, dtype=int)
    stolen_this_round = np.zeros(n, dtype=bool)
    owner = np.full(n, -1, dtype=int)

    is_choosable = (steals < max_steals) & (~stolen_this_round)
    is_stealable = is_choosable & (owner >= 0)
    stealee = -1
    unopened = n

    while unopened > 0:
        if unopened == n:
            current_player = 0
        elif stealee == -1:
            current_player = int(owner[owner >= 0].max()) + 1
            # 2013 BUG: resets stolen_this_round WITHOUT updating is_choosable / is_stealable!
            stolen_this_round[:] = False
        else:
            current_player = stealee

        prob_steal = is_stealable.sum() / is_choosable.sum()
        if rng.random() < prob_steal:
            stealable_gifts = np.where(is_stealable)[0]
            chosen = int(stealable_gifts[np.argmax(U[current_player, stealable_gifts])])
            stealee = int(owner[chosen])
            stolen_this_round[chosen] = True
            steals[chosen] += 1
        else:
            unopened_gifts = np.where(owner < 0)[0]
            chosen = int(rng.choice(unopened_gifts))
            stealee = -1

        owner[chosen] = current_player
        is_choosable = (steals < max_steals) & (~stolen_this_round)
        is_stealable = is_choosable & (owner >= 0)
        unopened = int((owner < 0).sum())

    # 2013 BUG: RankMap applied rank(-x) across rows -> transposed matrix, then cbind without t()
    true_ranks = compute_ranks(U)
    used_ranks = true_ranks.T if transpose_ranks else true_ranks

    final_gifts = [-1] * n
    for g in range(n):
        final_gifts[owner[g]] = g
    utils = [float(U[p, final_gifts[p]]) for p in range(n)]
    ranks = [float(used_ranks[p, final_gifts[p]]) for p in range(n)]
    return final_gifts, utils, ranks


def run_audit(n: int = 6, n_runs: int = 10000, alpha: float = 0.5, seed: int = 2013):
    rng = np.random.default_rng(seed)

    # 1. Exact 2013 buggy (both bugs) + 1b. Rank fixed, stale flags kept
    buggy_u = np.zeros((n_runs, n))
    buggy_r = np.zeros((n_runs, n))
    rank_fixed_r = np.zeros((n_runs, n))
    # 2. Fixed 2013 naive
    fixed_u = np.zeros((n_runs, n))
    fixed_r = np.zeros((n_runs, n))
    fixed_surplus = []
    # 3. Casselman mean (standard)
    cass_u = np.zeros((n_runs, n))
    cass_r = np.zeros((n_runs, n))
    cass_surplus = []
    # 4. Casselman mean + Player 1 final turn
    p1_u = np.zeros((n_runs, n))
    p1_r = np.zeros((n_runs, n))
    p1_surplus = []

    rules_std = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
    rules_p1 = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=True)

    for i in range(n_runs):
        U = generate_2013_utility_matrix(n, alpha, rng)
        pile = rng.permutation(n)

        bfg, bu, br = play_2013_buggy(U, rng, transpose_ranks=True)
        buggy_u[i] = bu
        buggy_r[i] = br
        tr_mat = compute_ranks(U)
        rank_fixed_r[i] = [float(tr_mat[p, bfg[p]]) for p in range(n)]

        res_f = play_game(n, [make_policy("naive_2013", U[s], rng) for s in range(n)], rules_std, pile, rng)
        ev_f = evaluate_game(U, res_f)
        fixed_u[i] = ev_f["utilities_by_seat"]
        fixed_r[i] = ev_f["ranks_by_seat"]
        fixed_surplus.append(ev_f["surplus_captured"])

        res_c = play_game(n, [make_policy("casselman_mean", U[s], rng) for s in range(n)], rules_std, pile, rng)
        ev_c = evaluate_game(U, res_c)
        cass_u[i] = ev_c["utilities_by_seat"]
        cass_r[i] = ev_c["ranks_by_seat"]
        cass_surplus.append(ev_c["surplus_captured"])

        res_p1 = play_game(n, [make_policy("casselman_mean", U[s], rng) for s in range(n)], rules_p1, pile, rng)
        ev_p1 = evaluate_game(U, res_p1)
        p1_u[i] = ev_p1["utilities_by_seat"]
        p1_r[i] = ev_p1["ranks_by_seat"]
        p1_surplus.append(ev_p1["surplus_captured"])

    def summarize(label: str, u_mat: np.ndarray, r_mat: np.ndarray, surplus: list[float] | None = None):
        print(f"\n=== {label} (N={n}, {n_runs} runs) ===")
        if surplus is not None:
            print(f"Overall mean utility: {u_mat.mean():.4f} | Surplus captured vs Hungarian: {np.mean(surplus)*100:.1f}%")
        else:
            print(f"Overall mean utility: {u_mat.mean():.4f}")
        print(f"{'Seat':>4} | {'Mean U':>7} | {'Mean Rank':>9} | {'% #1 Fav':>8} | {'% #6 Worst':>10}")
        for s in range(n):
            print(
                f"{s+1:>4} | {u_mat[:, s].mean():>7.4f} | {r_mat[:, s].mean():>9.3f} | "
                f"{(r_mat[:, s] == 1).mean()*100:>7.2f}% | {(r_mat[:, s] == n).mean()*100:>9.2f}%"
            )
        p6_fav_diff = ((r_mat[:, -1] == 1).mean() - (r_mat[:, :-1] == 1).mean()) * 100
        p6_worst_diff = ((r_mat[:, -1] == n).mean() - (r_mat[:, :-1] == n).mean()) * 100
        print(f"Seat {n} vs Seats 1-{n-1}: {p6_fav_diff:+.2f} pp favorite | {p6_worst_diff:+.2f} pp least favorite")

    summarize("2013 EXACT BUGGY R CODE (both bugs)", buggy_u, buggy_r)
    summarize("2013 RANK FIXED, STALE FLAGS KEPT", buggy_u, rank_fixed_r)
    summarize("2013 FIXED (same naive steal rule)", fixed_u, fixed_r, fixed_surplus)
    summarize("CASSELMAN MEAN THRESHOLD (no P1 bonus)", cass_u, cass_r, cass_surplus)
    summarize("CASSELMAN MEAN THRESHOLD + P1 FINAL TURN", p1_u, p1_r, p1_surplus)


if __name__ == "__main__":
    run_audit()
