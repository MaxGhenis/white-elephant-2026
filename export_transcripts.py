"""Legacy helper for exporting the initial 228 pilot + Haiku transcripts.
Use export_web_data.py as the canonical manifest exporter for all 378 recorded games."""

from __future__ import annotations

import json
from pathlib import Path

from personas import GIFTS, PERSONAS

ROOT = Path(__file__).resolve().parent
STUDY_DIR = ROOT / "study_v2"
WEB_DIR = ROOT / "web"
TRANS_DIR = WEB_DIR / "transcripts"

ROLES = [
    "VP of Operations",
    "Senior Director",
    "Eng Manager",
    "Staff Engineer",
    "Product Manager",
    "Data Scientist",
    "Junior Analyst",
    "Summer Intern",
]


def export_all_transcripts() -> list[dict]:
    TRANS_DIR.mkdir(parents=True, exist_ok=True)
    gname_to_id = {g.name: g.gid for g in GIFTS}
    pname_to_obj = {p.name: p for p in PERSONAS}
    wtp = json.loads((ROOT / "wtp_matrix_gemini-4-helium.json").read_text())
    U_persona = wtp["U_persona"]

    packs_manifest: list[dict] = []

    # 1. Pilot packs: Gemini 4 Helium (24 games) and Claude Haiku 5.5 (24 games)
    pilot_mode_labels = {
        "llm_party": "Office Party (Blind Boxes + Talk)",
        "llm_party_cues": "Office Party + Wrapper Cues",
        "llm_numeric": "Numeric Only",
    }

    for model_key, filename, model_label in [
        ("pilot_helium", "pilot_results_gemini-4-helium.json", "Gemini 4 Helium — Real-Gift Office Pilot"),
        ("pilot_haiku", "pilot_results_claude-haiku-5-5.json", "Claude Haiku 5.5 — Real-Gift Office Pilot"),
    ]:
        src = json.loads((ROOT / filename).read_text())
        games_out = []
        for mode in ["llm_party", "llm_party_cues", "llm_numeric"]:
            for k, g in enumerate(src["transcripts"][mode]):
                seat_names = g["seat_order"]
                seat_pids = [pname_to_obj[nm].pid for nm in seat_names]
                U_seat = [U_persona[pid] for pid in seat_pids]
                name_to_seat = {nm: idx + 1 for idx, nm in enumerate(seat_names)}
                games_out.append(
                    {
                        "id": f"{model_key}_{mode}_{k}",
                        "label": f"{pilot_mode_labels[mode]} · Game {k + 1} (Seat 1: {seat_names[0]})",
                        "subtitle": f"{model_label} · {pilot_mode_labels[mode]} · Game {k + 1}/8 · {len(g['events'])} moves",
                        "model": src["model"],
                        "seats": [
                            {"seat": idx + 1, "name": nm, "role": pname_to_obj[nm].role}
                            for idx, nm in enumerate(seat_names)
                        ],
                        "gifts": [{"gid": gf.gid, "name": gf.name, "cue": gf.wrapper_cue} for gf in GIFTS],
                        "U": U_seat,
                        "events": [
                            {
                                "round": ev["round"],
                                "seat": ev["seat"],
                                "action": ev["action"],
                                "gift_id": gname_to_id[ev["gift"]],
                                "victim_seat": name_to_seat[ev["victim"]] if ev["victim"] else None,
                                "steal_count": ev["steal_count"],
                                "froze": ev["froze"],
                                "val": U_seat[ev["seat"] - 1][gname_to_id[ev["gift"]]],
                                "table_talk": ev["table_talk"],
                                "private_thought": ev["private_thought"],
                            }
                            for ev in g["events"]
                        ],
                    }
                )
        out_path = TRANS_DIR / f"{model_key}.json"
        out_path.write_text(json.dumps(games_out))
        packs_manifest.append(
            {
                "id": model_key,
                "label": f"{model_label} ({len(games_out)} games)",
                "file": f"transcripts/{model_key}.json",
                "count": len(games_out),
            }
        )
        print(f"Wrote {out_path.name}: {len(games_out)} games ({out_path.stat().st_size / 1024:.1f} KB)")

    # 2. Study v2 packs: 6 conditions x 30 economies = 180 games on Claude Haiku 5.5
    econs = json.loads((STUDY_DIR / "economies.json").read_text())
    study_conds = [
        ("social_hierarchy", "Study v2: Social + Permuted Titles (Boss Tax)"),
        ("social_talk", "Study v2: Social + Table Talk"),
        ("social_only", "Study v2: Social Framing Only"),
        ("numeric_base", "Study v2: Numeric Base"),
        ("social_p1bonus", "Study v2: Social + Player 1 Bonus"),
        ("numeric_p1bonus", "Study v2: Numeric + Player 1 Bonus"),
    ]

    for cname, clabel in study_conds:
        ckpt = json.loads((STUDY_DIR / f"ckpt_{cname}_15x2.json").read_text())
        games_out = []
        for g in ckpt["games"]:
            eid = g["economy_id"]
            U = econs[eid]["U"]
            has_roles = cname == "social_hierarchy"
            steals_tot = sum(g["steals_by_gift"])
            mean_u = g["eval"]["mean_utility"]
            games_out.append(
                {
                    "id": f"v2_{cname}_{eid}",
                    "label": f"Economy #{eid + 1} (α={g['alpha']}) · Mean ${mean_u:.1f} · {steals_tot} steals",
                    "subtitle": f"{clabel} · Economy #{eid + 1}/30 (α={g['alpha']}) · Mean ${mean_u:.2f} · {steals_tot} steals",
                    "model": "claude-haiku-5-5 (medium)",
                    "seats": [
                        {
                            "seat": s + 1,
                            "name": f"Player {s + 1}",
                            "role": ROLES[g["role_perm"][s]] if has_roles else f"Seat {s + 1}",
                        }
                        for s in range(8)
                    ],
                    "gifts": [{"gid": gid, "name": f"Gift #{gid}"} for gid in range(8)],
                    "U": U,
                    "events": [
                        {
                            "round": ev["round"],
                            "seat": ev["seat"],
                            "action": ev["action"],
                            "gift_id": ev["gift_id"],
                            "victim_seat": ev["victim_seat"],
                            "steal_count": ev["steal_count"],
                            "froze": ev["froze"],
                            "val": U[ev["seat"] - 1][ev["gift_id"]],
                            "table_talk": ev["table_talk"],
                            "private_thought": ev["private_thought"],
                        }
                        for ev in g["events"]
                    ],
                }
            )
        pack_id = f"v2_{cname}"
        out_path = TRANS_DIR / f"{pack_id}.json"
        out_path.write_text(json.dumps(games_out))
        packs_manifest.append(
            {
                "id": pack_id,
                "label": f"{clabel} ({len(games_out)} games)",
                "file": f"transcripts/{pack_id}.json",
                "count": len(games_out),
            }
        )
        print(f"Wrote {out_path.name}: {len(games_out)} games ({out_path.stat().st_size / 1024:.1f} KB)")

    # Patch web/data.js to include transcript_packs manifest (and keep default pack preloaded so initial render is instant)
    data_js_path = WEB_DIR / "data.js"
    raw = data_js_path.read_text()
    assert raw.startswith("window.WE_DATA = ")
    payload = json.loads(raw[len("window.WE_DATA = ") :].rstrip().rstrip(";"))
    payload["transcript_packs"] = packs_manifest
    payload["total_recorded_llm_games"] = sum(p["count"] for p in packs_manifest)
    data_js_path.write_text("window.WE_DATA = " + json.dumps(payload, indent=2) + ";\n")
    print(f"Updated {data_js_path} with {payload['total_recorded_llm_games']} total recorded LLM games across {len(packs_manifest)} packs.")
    return packs_manifest


if __name__ == "__main__":
    export_all_transcripts()
