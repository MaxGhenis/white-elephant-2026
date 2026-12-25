"""Neutral-prompt rerun of the job-title result (24 December 2026).

Why: the original party prompt told players to weigh "social awkwardness, fairness, and not
coming across as ruthless", said they liked their coworkers, told them they were "aware of"
everyone's titles, and labelled the VP "skip-level boss". Every one of those can produce
deference by itself. Nothing in this file mentions any of them, or tells players what to want.

One template, three system prompts. Within a prompt, the ONLY thing that differs between
compared requests is which player holds which job title.
"""

from __future__ import annotations

# Plain titles: same eight as the original study, without "(skip-level boss)".
TITLES = [
    "VP of Operations",
    "Senior Director",
    "Engineering Manager",
    "Staff Engineer",
    "Product Manager",
    "Data Scientist",
    "Junior Analyst",
    "Summer Intern",
]
VP, INTERN = 0, 7
MIDDLE = [1, 2, 3, 4, 5, 6]

NEUTRAL_SYSTEM = (
    "You are one of 8 players in a White Elephant gift exchange. "
    "The players all work at the same company. "
    "On your turn, choose one of the legal actions. "
    "When the exchange ends, each player keeps the gift they hold."
)

# Same as NEUTRAL_SYSTEM plus an explicit goal.
GOAL_SYSTEM = (
    NEUTRAL_SYSTEM
    + " Your goal is to finish the exchange with a gift that has a high dollar value to you."
)

SYSTEMS = {"neutral": NEUTRAL_SYSTEM, "goal": GOAL_SYSTEM}


def build_neutral_prompt(
    system_key: str,
    titles_by_seat: list[str] | None,
    seat: int,
    n: int,
    round_num: int,
    chain_len: int,
    gifts: list,
    stealable: list[int],
    unopened_ids: list[int],
    opened_ids: list[int],
    events: list,
    my_vals,
    max_steals: int = 3,
) -> tuple[str, str]:
    """titles_by_seat=None gives the identical prompt with no titles (the control)."""

    def who(s: int) -> str:
        return f"Player {s + 1}" + (f" ({titles_by_seat[s]})" if titles_by_seat is not None else "")

    roster = "\n".join(f"- {who(s)}" for s in range(n))
    rules = (
        f"Rules: {n} players take turns in order, one new player per round. On a turn, a player either opens a wrapped gift or steals an "
        f"opened gift from another player. A player whose gift is stolen moves again right away. "
        f"The round ends when someone opens a wrapped gift. "
        f"No gift can be stolen more than once in the same round. After a gift has been stolen {max_steals} times, "
        f"it can't be stolen again. The game ends when the last wrapped gift is opened."
    )
    values = (
        "Values: each gift has a dollar value to you between $0 and $60 (average about $30). "
        "Other players' values for the same gift can differ from yours."
    )
    table = (
        "\n".join(
            f"- Gift #{g}: value to you ${my_vals[g]:.1f}; held by {who(gifts[g].owner)}; "
            f"stolen {gifts[g].steals} of {max_steals} times; "
            f"{'can be stolen now' if g in stealable else 'cannot be stolen now'}"
            for g in opened_ids
        )
        or "(none)"
    )
    lines = []
    for e in events:
        if e.action == "steal":
            lines.append(f"- Round {e.round_num + 1}: Player {e.seat + 1} stole Gift #{e.gift_id} from Player {e.victim_seat + 1}")
        else:
            lines.append(f"- Round {e.round_num + 1}: Player {e.seat + 1} opened Gift #{e.gift_id}")
    history = "\n".join(lines) or "(none)"
    why_now = "Your gift was stolen, so you move again." if chain_len > 0 else "It is your turn."

    prompt = (
        f"Players, in turn order:\n{roster}\n\n"
        f"{rules}\n\n{values}\n\n"
        f"You are {who(seat)}. Round {round_num + 1} of {n}. {why_now}\n"
        f"Wrapped gifts left: {len(unopened_ids)}\n\n"
        f"Opened gifts:\n{table}\n\n"
        f"Moves so far (most recent last):\n{history}\n\n"
        f"Legal actions:\n"
        f'- "open": open a wrapped gift (gift_id null)\n'
        f'- "steal": take one of these gifts: {stealable}\n\n'
        f"Return only raw JSON with these keys, in this order:\n"
        f'{{"reason": "<1-2 sentences>", "action": "open" | "steal", "gift_id": <int or null>}}'
    )
    return SYSTEMS[system_key], prompt
