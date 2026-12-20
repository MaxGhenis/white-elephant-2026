"""Personas and real ~$30 gifts for the LLM White Elephant pilot."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Persona:
    pid: int
    name: str
    role: str
    bio: str


@dataclass(frozen=True)
class Gift:
    gid: int
    name: str
    description: str
    wrapper_cue: str


PERSONAS: list[Persona] = [
    Persona(
        pid=0,
        name="Maya",
        role="Staff Backend Engineer",
        bio=(
            "Obsessed with specialty coffee and morning pour-over rituals. Practical, "
            "minimalist apartment, mildly allergic to tree nuts, dislikes clutter and gag gifts."
        ),
    ),
    Persona(
        pid=1,
        name="Devon",
        role="Product Manager",
        bio=(
            "Exhausted new dad to a 6-month-old. Values practical cash-equivalent items "
            "and cozy home comfort above all; has zero time or patience for gimmicky gadgets."
        ),
    ),
    Persona(
        pid=2,
        name="Priya",
        role="Senior Data Scientist",
        bio=(
            "Passionate home cook and food blogger who hosts dinner parties. Drinks tea "
            "(never coffee), already owns too many insulated tumblers, loves artisanal pantry goods."
        ),
    ),
    Persona(
        pid=3,
        name="Marcus",
        role="Account Executive",
        bio=(
            "Outdoorsy weekend camper who loves bonfires, durable rugged gear, and big "
            "snack spreads. Rarely cooks fancy meals from scratch at home."
        ),
    ),
    Persona(
        pid=4,
        name="Elena",
        role="Remote UX Designer",
        bio=(
            "Works from a chilly apartment and loves cozy aesthetics, warm blankets, and "
            "good coffee. Lives in a no-open-flame rental, so outdoor fire gear is useless."
        ),
    ),
    Persona(
        pid=5,
        name="Sam",
        role="Growth Intern",
        bio=(
            "College senior with a chaotic meme sense of humor—genuinely delighted by "
            "ironic gag gifts and junk food, and also thrilled by cash/gift cards. Doesn't cook."
        ),
    ),
    Persona(
        pid=6,
        name="Rachel",
        role="VP of Operations",
        bio=(
            "Senior executive (everyone's skip-level boss). Appreciates understated, "
            "high-quality culinary or everyday-carry gifts; no interest in gag gifts or junk snacks."
        ),
    ),
    Persona(
        pid=7,
        name="Theo",
        role="Security Engineer",
        bio=(
            "Hyper-rational minimalist optimizer. Strongly prefers liquid cash equivalents "
            "or indestructible everyday utility items; skeptical of novelty, decor, or food gifts."
        ),
    ),
]


GIFTS: list[Gift] = [
    Gift(
        gid=0,
        name="AeroPress Coffee Maker + Local Beans",
        description="AeroPress Original brewer plus a 12oz bag of single-origin whole beans (~$35).",
        wrapper_cue="Medium rectangular box that faintly smells like roasted coffee.",
    ),
    Gift(
        gid=1,
        name="Heated Sherpa Throw Blanket",
        description="Plush electric sherpa heated throw blanket with 3 heat settings (~$35).",
        wrapper_cue="Large, soft, squishy holiday gift bag.",
    ),
    Gift(
        gid=2,
        name="Brightland Artisanal Olive Oil Duo",
        description="Two UV-coated bottles of cold-pressed California olive oil and balsamic (~$38).",
        wrapper_cue="Tall, heavy bottle bag that clinks slightly when moved.",
    ),
    Gift(
        gid=3,
        name="Yeti Rambler 20oz Insulated Tumbler",
        description="Stainless steel vacuum-insulated Yeti travel tumbler in charcoal (~$35).",
        wrapper_cue="Medium, sturdy cylindrical parcel with some heft.",
    ),
    Gift(
        gid=4,
        name="$30 Visa Prepaid Gift Card",
        description="$30 cash-equivalent Visa prepaid gift card tucked inside a small holiday tin.",
        wrapper_cue="Tiny, flat, lightweight envelope-sized box.",
    ),
    Gift(
        gid=5,
        name="Trader Joe's Gourmet Holiday Snack Tower",
        description="Oversized basket of dark chocolate peanut butter cups, spiced nuts, and cookies (~$32).",
        wrapper_cue="Bulky, crinkly cellophane-wrapped basket.",
    ),
    Gift(
        gid=6,
        name="Tabletop Concrete S'mores Fire Pit",
        description="Portable rubbing-alcohol tabletop fire bowl with roasting skewers (~$35).",
        wrapper_cue="Heavy, compact square box.",
    ),
    Gift(
        gid=7,
        name="Nicolas Cage Reversible Sequin Pillow",
        description="Red sequin throw pillow that flips to reveal a giant Nicolas Cage face (~$22 gag gift).",
        wrapper_cue="Fluffy, suspiciously light square package.",
    ),
]


def latin_square_seat_orders(n: int = 8) -> list[list[int]]:
    """Balanced n x n cyclic Latin square so every persona sits in every seat exactly once."""
    return [[(g + s) % n for s in range(n)] for g in range(n)]
