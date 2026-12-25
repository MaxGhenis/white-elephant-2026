"""Paired check on the full neutral games: each title's seat, titles shown minus titles hidden, same economy. Writes study_neutral/seat_check.json."""
import json, numpy as np
from scipy import stats
from neutral_prompts import TITLES
G = {}
for l in open("study_neutral/games.jsonl"):
    r = json.loads(l); G[r["m"], r["cond"], r["game"]["economy_id"]] = r["game"]
out = {}
for m in ("haiku", "luna"):
    out[m] = {}
    for t, name in enumerate(TITLES):
        d = []
        for i in range(30):
            a, b = G[m, "neutral_titles", i], G[m, "neutral_notitles", i]
            s = list(a["role_perm"]).index(t); assert a["role_perm"] == b["role_perm"]
            d.append(a["eval"]["utilities_by_seat"][s] - b["eval"]["utilities_by_seat"][s])
        d = np.array(d); h = stats.t.ppf(.975, 29) * d.std(ddof=1) / 30 ** .5
        out[m][name] = dict(est=round(float(d.mean()), 2), lo=round(float(d.mean() - h), 2), hi=round(float(d.mean() + h), 2), p=round(float(stats.ttest_1samp(d, 0).pvalue), 3), nonzero=int((abs(d) > 1e-9).sum()))
json.dump(out, open("study_neutral/seat_check.json", "w"), indent=1)
for m in out:
    for k, v in out[m].items(): print(m, k, v)
