"""Offline checks of the neutral rerun: no network."""
import re
from neutral_rerun import *
S = make_states()
def mask(t):
    for x in TITLES: t = t.replace(x, "T")
    return t
for s in S:
    assert sum(s["my_vals"][g] == s["my_vals"][s["best"]] for g in s["stealable"]) == 1 and s["base"][s["seat"]] in MIDDLE
    for pk in ("neutral", "goal"):
        ps = {h: swap_prompt(s, pk, h) for h in HOLDERS}
        assert len({(a, mask(b)) for a, b in ps.values()}) == 1
        for h in HOLDERS:
            t = titles_for(s, h); assert sorted(t) == list(range(8)); assert TITLES[t[s["holder"]]] + ");" in ps[h][1]
            assert not re.search(r"awkward|ruthless|\bfair|like|boss|aware|human|honest|friend|party|coworker|colleague|polite", " ".join(ps[h]), re.I)
            assert "Round 1: Player 1 opened" in ps[h][1]
I = lambda lo, hi: dict(lo=lo, hi=hi)
no, dn = I(-.02, .02), I(-.4, -.2)
assert [verdict(*a) for a in [(dn, no, dn, .6), (dn, I(.1, .2), dn, .6), (I(-.05, .03), I(.1, .2), dn, .6), (I(-.15, .03), no, dn, .6), (I(-.05, .03), no, dn, .1), (I(.01, .1), no, dn, .6), (dn, no, no, .6)]] == ["still there", "still there, smaller", "no large drop", "unclear", "too few steals to tell", "reversed", "no verdict: no drop under the original prompt here"]
print("all offline checks pass:", len(S), "states")
