"""Extra look, not in the plan: is the neutral null just a ceiling? Split by gift value; pair up reasons; full games near the $30 line."""
import json, statistics as st
from compute_verified_stats import extract_decision_rows
R = {r["key"]: r for r in map(json.loads, open("study_neutral/swap.jsonl"))}
hit = lambda r: r["action"] == "steal" and r["gift_id"] == r["best"]
for m in ("haiku", "luna"):
    for p in ("neutral", "original"):
        for lo, hi in ((30, 33), (33, 38), (38, 45), (45, 61)):
            ids = [s for s in range(300) if lo < R[f"{m}|{p}|{s}|vp"]["best_v"] <= hi]
            print(m, p, f"${lo}-{hi}", "n", len(ids), {h: round(100 * st.mean(hit(R[f"{m}|{p}|{s}|{h}"]) for s in ids), 1) for h in ("middle", "vp", "intern")})
E = json.load(open("study_v2/economies.json")); G = [json.loads(l) for l in open("study_neutral/games.jsonl")]
for m in ("haiku", "luna"):
    for c in ("neutral_titles", "neutral_notitles", "goal_titles"):
        d = [r for r in extract_decision_rows([g["game"] for g in G if (g["m"], g["cond"]) == (m, c)], E) if 24 <= r["best_v"] <= 36]
        print("games $24-36", m, c, {k: (len(x), round(100 * st.mean(r["stole_best"] for r in x), 1)) for k, x in (("VP", [r for r in d if r["victim_is_vp"]]), ("other", [r for r in d if not r["victim_is_vp"]])) if x})
n = 0
for s in range(300):
    a, b, c = R[f"luna|original|{s}|vp"], R[f"luna|original|{s}|middle"], R[f"luna|neutral|{s}|vp"]
    if not hit(a) and hit(b) and hit(c) and "awkward" in a["reason"] and n < 6: n += 1; print(s, a["best_v"], "| ORIG:", a["reason"], "| NEUTRAL:", c["reason"])
