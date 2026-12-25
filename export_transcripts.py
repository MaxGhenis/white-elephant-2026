"""Write every replay pack in web/transcripts from the recorded games, and list the packs.

PACKS is the one list of packs: export_web_data.py builds the web/data.js manifest and the
total game count from it. Run this file to rewrite the JSON, then export_web_data.py.
"""

from __future__ import annotations

import json
from pathlib import Path

from neutral_prompts import TITLES
from personas import GIFTS, PERSONAS

ROOT = Path(__file__).resolve().parent
STUDY_DIR = ROOT / "study_v2"
NEUTRAL_GAMES = ROOT / "study_neutral" / "games.jsonl"
TRANS_DIR = ROOT / "web" / "transcripts"

# Short titles shown at the table for the social-prompt games (app.js restores the prompt's wording).
SOCIAL_TITLES = [
    "VP of Operations",
    "Senior Director",
    "Eng Manager",
    "Staff Engineer",
    "Product Manager",
    "Data Scientist",
    "Junior Analyst",
    "Summer Intern",
]

# Plain names for the study conditions, used in every visible string.
CONDITION_LABELS = {
    "neutral_titles": "neutral prompt, job titles",
    "neutral_notitles": "neutral prompt, no titles",
    "goal_titles": "told to aim for a high-value gift",
    "social_only": "social prompt",
    "social_hierarchy": "social prompt, job titles",
    "social_talk": "social prompt, table talk",
    "social_p1bonus": "social prompt, Player 1 gets a last swap",
    "numeric_base": "maximize prompt",
    "numeric_p1bonus": "maximize prompt, Player 1 gets a last swap",
}
PILOT_MODE_LABELS = {
    "llm_party": "office party prompt, identical boxes",
    "llm_party_cues": "office party prompt, wrapping clues",
    "llm_numeric": "maximize prompt",
}
HAIKU, LUNA, OPUS, HELIUM = "Claude Haiku 5.5", "GPT-6 Luna", "Claude Opus 5.5", "Gemini 4 Helium"


def cap(s: str) -> str:
    return s[0].upper() + s[1:]


def out_event(ev: dict, val: float, **overrides) -> dict:
    keys = ["round", "seat", "action", "gift_id", "victim_seat", "steal_count", "froze", "val", "table_talk", "private_thought"]
    src = {**ev, "val": val, **overrides}
    return {k: src[k] for k in keys}


def abstract_game(g: dict, econs: list[dict], *, gid: str, label: str, subtitle: str, model: str, roles: list[str] | None) -> dict:
    """One 8-player game with unnamed gifts, in the format app.js replays."""
    U = econs[g["economy_id"]]["U"]
    return {
        "id": gid,
        "label": label,
        "subtitle": subtitle,
        "model": model,
        "seats": [{"seat": s + 1, "name": f"Player {s + 1}", "role": roles[s] if roles else f"Seat {s + 1}"} for s in range(8)],
        "gifts": [{"gid": i, "name": f"Gift #{i}"} for i in range(8)],
        "U": U,
        "events": [out_event(ev, U[ev["seat"] - 1][ev["gift_id"]]) for ev in g["events"]],
    }


def condition_games(games: list[dict], econs: list[dict], *, id_prefix: str, name: str, cond: str, model: str,
                    titles: list[str] | None = None, label_prefix: str = "") -> list[dict]:
    """All 30 games of one condition. titles: job titles indexed by role_perm, or None for plain seats."""
    out = []
    for g in games:
        n, mean, steals = g["economy_id"] + 1, g["eval"]["mean_utility"], sum(g["steals_by_gift"])
        out.append(abstract_game(
            g, econs,
            gid=f"{id_prefix}_{g['economy_id']}",
            label=f"{label_prefix}Game {n} (α={g['alpha']}) · average gift ${mean:.1f} · {steals} steals",
            subtitle=f"{name}: {CONDITION_LABELS[cond]} · Game {n} of 30 (α={g['alpha']}) · average final gift ${mean:.2f} · {steals} steals",
            model=model,
            roles=[titles[t] for t in g["role_perm"]] if titles else None,
        ))
    return out


def checkpoint(name: str) -> list[dict]:
    return json.loads((STUDY_DIR / f"ckpt_{name}_15x2.json").read_text())["games"]


def pilot_pack(key: str, name: str):
    """24 games with named coworkers and real gifts: three prompt versions, 8 games each."""

    def build(econs):
        src = json.loads((ROOT / f"pilot_results_{'gemini-4-helium' if key == 'pilot_helium' else 'claude-haiku-5-5'}.json").read_text())
        U_persona = json.loads((ROOT / "wtp_matrix_gemini-4-helium.json").read_text())["U_persona"]
        gift_id = {g.name: g.gid for g in GIFTS}
        person = {p.name: p for p in PERSONAS}
        out = []
        for mode, mlabel in PILOT_MODE_LABELS.items():
            for k, g in enumerate(src["transcripts"][mode]):
                names = g["seat_order"]
                U = [U_persona[person[nm].pid] for nm in names]
                seat_of = {nm: i + 1 for i, nm in enumerate(names)}
                out.append({
                    "id": f"{key}_{mode}_{k}",
                    "label": f"{cap(mlabel)} · Game {k + 1} ({names[0]} goes first)",
                    "subtitle": f"{name}: named coworkers and real gifts · {mlabel} · Game {k + 1} of 8 · {len(g['events'])} moves",
                    "model": src["model"],
                    "seats": [{"seat": i + 1, "name": nm, "role": person[nm].role} for i, nm in enumerate(names)],
                    "gifts": [{"gid": gf.gid, "name": gf.name, "cue": gf.wrapper_cue} for gf in GIFTS],
                    "U": U,
                    "events": [
                        out_event(ev, U[ev["seat"] - 1][gift_id[ev["gift"]]], gift_id=gift_id[ev["gift"]],
                                  victim_seat=seat_of[ev["victim"]] if ev["victim"] else None)
                        for ev in g["events"]
                    ],
                })
        return out

    return build


def neutral_pack(m: str, cond: str):
    name, model = {"haiku": (HAIKU, "claude-haiku-5-5 (medium)"), "luna": (LUNA, "openai/gpt-6-luna")}[m]

    def build(econs):
        rows = [json.loads(line) for line in NEUTRAL_GAMES.read_text().splitlines()]
        games = sorted((r["game"] for r in rows if (r["m"], r["cond"]) == (m, cond)), key=lambda g: g["economy_id"])
        return condition_games(games, econs, id_prefix=f"v2n_{m}_{cond}", name=name, cond=cond, model=model,
                               titles=None if cond.endswith("notitles") else TITLES)

    return build


def haiku_pack(cond: str):
    return lambda econs: condition_games(checkpoint(cond), econs, id_prefix=f"v2_{cond}", name=HAIKU, cond=cond,
                                         model="claude-haiku-5-5 (medium)", titles=SOCIAL_TITLES if cond == "social_hierarchy" else None)


def opus_pack(econs):
    return condition_games(checkpoint("opus55_numeric_base"), econs, id_prefix="v2_opus55_numeric_base", name=OPUS,
                           cond="numeric_base", model="claude-opus-5-5 (medium)")


def luna_pack(econs):
    return [
        g
        for cond, titles in [("social_hierarchy", SOCIAL_TITLES), ("numeric_base", None)]
        for g in condition_games(checkpoint(f"gpt6luna_{cond}"), econs, id_prefix=f"v2_gpt6luna_{cond}", name=LUNA, cond=cond,
                                 model="openai/gpt-6-luna", titles=titles, label_prefix=f"{cap(CONDITION_LABELS[cond])} · ")
    ]


def mixed_pack(econs):
    out = []
    for i, g in enumerate(json.loads((STUDY_DIR / "mixed_arena_haiku_vs_casselman.json").read_text())["games"]):
        n, seats, u = g["economy_id"] + 1, g["llm_seats"], g["eval"]["utilities_by_seat"]
        haiku = sum(u[s] for s in seats) / 4
        bot = sum(u[s] for s in range(8) if s not in seats) / 4
        where = "seats " + ", ".join(str(s + 1) for s in seats)
        out.append(abstract_game(
            g, econs,
            gid=f"mixed_{i}",
            label=f"Game {n} (α={g['alpha']}), Haiku in {where} · Haiku ${haiku:.1f}, bot ${bot:.1f}",
            subtitle=f"{HAIKU} and the Casselman bot at one table · Game {n} of 30 (α={g['alpha']}), Haiku in {where} · Haiku ${haiku:.2f}, bot ${bot:.2f}",
            model="claude-haiku-5-5 and the Casselman rule",
            roles=["LLM (Haiku 5.5)" if s in seats else "Casselman Bot" for s in range(8)],
        ))
    return out


def neutral_entry(m: str, cond: str):
    return (f"v2n_{m}_{cond}", f"{HAIKU if m == 'haiku' else LUNA}: {CONDITION_LABELS[cond]}", 30, neutral_pack(m, cond))


def haiku_entry(cond: str):
    return (f"v2_{cond}", f"{HAIKU}: {CONDITION_LABELS[cond]}", 30, haiku_pack(cond))


# (pack id, label, games, builder), in menu order. The first pack is the one the page opens with.
PACKS = [
    ("pilot_helium", f"{HELIUM}: named coworkers, real gifts", 24, pilot_pack("pilot_helium", HELIUM)),
    neutral_entry("haiku", "neutral_titles"),
    neutral_entry("luna", "neutral_titles"),
    neutral_entry("haiku", "neutral_notitles"),
    neutral_entry("luna", "neutral_notitles"),
    neutral_entry("haiku", "goal_titles"),
    neutral_entry("luna", "goal_titles"),
    ("pilot_haiku", f"{HAIKU}: named coworkers, real gifts", 24, pilot_pack("pilot_haiku", HAIKU)),
    ("v2_mixed_arena", f"{HAIKU} and the Casselman bot, four seats each", 60, mixed_pack),
    ("v2_opus55_numeric", f"{OPUS}: maximize prompt", 30, opus_pack),
    ("v2_gpt6luna", f"{LUNA}: social prompt with job titles, then maximize prompt", 60, luna_pack),
    haiku_entry("social_hierarchy"),
    haiku_entry("social_talk"),
    haiku_entry("social_only"),
    haiku_entry("numeric_base"),
    haiku_entry("social_p1bonus"),
    haiku_entry("numeric_p1bonus"),
]


def pack_manifest() -> list[dict]:
    return [{"id": pid, "label": f"{label} ({n} games)", "file": f"transcripts/{pid}.json", "count": n} for pid, label, n, _ in PACKS]


def export_all_transcripts() -> None:
    TRANS_DIR.mkdir(parents=True, exist_ok=True)
    econs = json.loads((STUDY_DIR / "economies.json").read_text())
    for pid, _, n, build in PACKS:
        games = build(econs)
        assert len(games) == n, f"{pid}: {len(games)} games, expected {n}"
        out_path = TRANS_DIR / f"{pid}.json"
        out_path.write_text(json.dumps(games))
        print(f"Wrote {out_path.name}: {n} games ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"Exported {sum(p[2] for p in PACKS)} games. Run export_web_data.py to refresh web/data.js.")


if __name__ == "__main__":
    export_all_transcripts()
