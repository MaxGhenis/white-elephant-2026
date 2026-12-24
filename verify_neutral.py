"""Second, separate computation of the Test 1 headline from raw rows (shares no code with neutral_rerun.analyze)."""
import json, csv, statistics as st, collections, sys, re
rows = [json.loads(l) for l in open("study_neutral/swap.jsonl")]
keys = [r["key"] for r in rows]; assert len(keys) == len(set(keys)), "duplicate rows"
T = {}
for r in rows: T.setdefault((r["m"], r["prompt"]), {}).setdefault(r["sid"], {})[r["holder"]] = None if r["action"] == "invalid" else float(r["action"] == "steal" and r["gift_id"] == r["best"])
print("rows", len(rows), "invalid", sum(r["action"] == "invalid" for r in rows))
for k in sorted(T):
    tab = [d for d in T[k].values() if None not in d.values() and len(d) == 3]
    rate = {h: st.mean(d[h] for d in tab) for h in ("middle", "vp", "intern")}
    for a, b in (("vp", "middle"), ("intern", "middle"), ("vp", "intern")):
        d = [x[a] - x[b] for x in tab]; m = st.mean(d); se = st.stdev(d) / len(d) ** .5
        less, more = d.count(-1.0), d.count(1.0)
        print(k, f"{a}-{b}", f"{100*m:+.1f} pts  97.5% [{100*(m-2.253*se):+.1f}, {100*(m+2.253*se):+.1f}]  only-{b} {less}, only-{a} {more}, n {len(d)}", {h: round(100*v, 1) for h, v in rate.items()} if a == "vp" and b == "middle" else "")
words = r"awkward|ruthless|\bfair|friendl"
for k in sorted(T):
    R = [r for r in rows if (r["m"], r["prompt"]) == k]
    vp = [r for r in R if r["holder"] == "vp"]
    print(k, "social words %", round(100*sum(bool(re.search(words, r["reason"], re.I)) for r in R)/len(R), 1), "| VP/boss/rank named when VP holds %", round(100*sum(bool(re.search(r"\bVP\b|boss|senior|title", r["reason"], re.I)) for r in vp)/len(vp), 1))
