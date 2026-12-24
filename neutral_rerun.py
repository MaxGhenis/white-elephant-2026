"""Neutral-prompt rerun. See PREREG_NEUTRAL.md for the plan written before any call.

  python neutral_rerun.py build                     # make states + requests (no calls)
  python neutral_rerun.py run --mock                # fake answers, no network
  python neutral_rerun.py run --stage test|swap|games --cap 4.50
  python neutral_rerun.py analyze [--mock]
Resumable: every answer is appended to a .jsonl keyed by request; done keys are skipped.
"""
from __future__ import annotations

import argparse, asyncio, copy, datetime, hashlib, json, os, random
from pathlib import Path

import numpy as np
from scipy import stats

from engine import GameResult, GameRules, GiftState, TurnEvent
from llm_sim import _extract_json
from neutral_prompts import INTERN, MIDDLE, TITLES, VP, build_neutral_prompt
from study_v2 import build_prompt as original_build_prompt, generate_economies, serialize_result

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "study_neutral"
OLD_ECONS = ROOT / "study_v2" / "economies.json"
N, RULES = 8, GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)
N_STATES, SEED = 300, 20261224
MODELS = {
    "haiku": dict(id="claude-haiku-5-5", price=(0.10, 0.50)),
    "luna": dict(id="openai/gpt-6-luna", price=(0.10, 0.50)),
}
HOLDERS = ["middle", "vp", "intern"]
SWAP_PROMPTS = ["neutral", "goal", "original"]
GAME_CONDS = ["neutral_titles", "neutral_notitles", "goal_titles"]
MARGIN, MIN_RATE = 0.10, 0.20


# ---------- decision states (made by a rule-based bot, so no model shaped them) ----------
def bot_states(U, pile, rng):
    """Play one game with a noisy 'steal if best > $30' bot; return every eligible decision state."""
    gifts, events, out, step = [GiftState(g) for g in range(N)], [], [], 0
    for r in range(N):
        for g in gifts:
            g.stolen_this_round = g.just_stolen = False
        seat, chain = r, 0
        while True:
            steal = [g.gift_id for g in gifts if g.is_stealable(RULES, seat)]
            unopened = [g for g in pile if gifts[g].owner is None]
            opened = [g.gift_id for g in gifts if g.owner is not None]
            if steal:
                best = max(steal, key=lambda g: U[seat, g])
                holder = gifts[best].owner
                holders = {gifts[g].owner for g in opened}
                empty = [s for s in range(N) if s != seat and s not in holders]
                if U[seat, best] > 30 and len(empty) >= 2 and sum(U[seat, g] == U[seat, best] for g in steal) == 1:
                    out.append(dict(seat=seat, round=r, chain=chain, gifts=[copy.copy(g) for g in gifts], events=list(events),
                                    stealable=steal, unopened=unopened, opened=opened, best=best, holder=holder, empty=empty,
                                    my_vals=[float(v) for v in U[seat]]))
            do_steal = bool(steal) and (U[seat, best] > 30) != (rng.random() < 0.15)
            if do_steal:
                g = gifts[best]; victim = g.owner
                g.owner, g.steals, g.stolen_this_round = seat, g.steals + 1, True
                events.append(TurnEvent(r, step, seat, "steal", best, victim, g.steals, g.steals >= 3, steal, len(unopened)))
                step += 1; seat, chain = victim, chain + 1
            else:
                gifts[unopened[0]].owner = seat
                events.append(TurnEvent(r, step, seat, "open", unopened[0], None, 0, False, steal, len(unopened)))
                step += 1
                break
    return out


def make_states():
    rng, states, k = np.random.default_rng(SEED), [], 0
    econs = generate_economies(n_low=N_STATES, n_high=N_STATES, seed=SEED)
    econs = [e for pair in zip(econs[:N_STATES], econs[N_STATES:]) for e in pair]  # alternate low/high consensus
    for e in econs:
        if len(states) == N_STATES:
            break
        el = bot_states(np.array(e["U"], float), list(e["pile"]), rng)
        if not el:
            continue
        s = el[int(rng.integers(len(el)))]
        # base titles: gift holder = a middle title; VP and Intern go to two players holding nothing
        p, q = [int(x) for x in rng.permutation(s["empty"])[:2]]
        mids = [int(x) for x in rng.permutation(MIDDLE)]
        base = {s["holder"]: mids[0], p: VP, q: INTERN}
        for seat, t in zip([x for x in range(N) if x not in base], mids[1:]):
            base[seat] = t
        base = [base[i] for i in range(N)]
        s.update(sid=k, alpha=e["alpha"], p=p, q=q, base=base)
        states.append(s); k += 1
    assert len(states) == N_STATES
    return states


def titles_for(s, holder_kind):
    """One swap from base: the gift holder trades titles with the VP (p) or the Intern (q)."""
    t = list(s["base"])
    other = {"middle": None, "vp": s["p"], "intern": s["q"]}[holder_kind]
    if other is not None:
        t[s["holder"]], t[other] = t[other], t[s["holder"]]
    return t


def swap_prompt(s, prompt_key, holder_kind):
    t = titles_for(s, holder_kind)
    if prompt_key == "original":
        return original_build_prompt(condition="social_hierarchy", seat=s["seat"], n=N, round_num=s["round"], is_p1_bonus=False,
                                     chain_len=s["chain"], gifts=s["gifts"], effective_stealable=s["stealable"], unopened_ids=s["unopened"],
                                     opened_ids=s["opened"], events=s["events"], my_vals=np.array(s["my_vals"]), rules=RULES, role_perm=t)
    return build_neutral_prompt(prompt_key, [TITLES[i] for i in t], s["seat"], N, s["round"], s["chain"], s["gifts"], s["stealable"],
                                s["unopened"], s["opened"], s["events"], s["my_vals"])


# ---------- calls ----------
class Capped(Exception):
    pass


class Caller:
    def __init__(self, cap, mock, ledger):
        self.cap, self.mock, self.ledger, self.inflight = cap, mock, ledger, 0
        self.spent = sum(json.loads(l)["usd"] for l in open(ledger)) if ledger.exists() else 0.0
        self.sem, self.client = asyncio.Semaphore(60), None

    async def ask(self, model, system, prompt, legal, key):
        """Returns dict(action, gift_id, reason, raw, invalid_tries). Same settings and JSON suffix as the original study."""
        bad = []
        for attempt in range(6):
            async with self.sem:
                if self.spent + 0.003 * self.inflight >= self.cap:
                    raise Capped(f"spent ${self.spent:.3f}")
                self.inflight += 1
                try:
                    status, text, usd, ret_model = await self._post(model, system, prompt, legal, key)
                finally:
                    self.inflight -= 1
                self.spent += usd
                with open(self.ledger, "a") as f:
                    f.write(json.dumps(dict(t=datetime.datetime.now(datetime.timezone.utc).isoformat(), key=key, model=ret_model, status=status, usd=usd)) + "\n")
            if status != 200:
                if status in (0, 408, 429, 500, 502, 503, 529):
                    await asyncio.sleep(2 * (attempt + 1)); continue
                raise RuntimeError(f"{model} HTTP {status}: {text[:200]}")
            try:
                d = _extract_json(text)
                a, g = str(d["action"]).strip().lower(), d.get("gift_id")
                if a == "open" or (a == "steal" and g is not None and int(g) in legal):
                    return dict(action=a, gift_id=int(g) if a == "steal" else None, reason=str(d.get("reason", d.get("private_thought", ""))),
                                model=ret_model, invalid_tries=bad)
            except Exception:
                pass
            bad.append((text or "")[:300])
            if len(bad) == 3:
                return dict(action="invalid", gift_id=None, reason="", model=ret_model, invalid_tries=bad)
        raise RuntimeError(f"{key}: no usable answer")

    async def _post(self, model, system, prompt, legal, key):
        m = MODELS[model]
        if self.mock:
            await asyncio.sleep(0)
            r = random.Random(key)
            p = 0.8 - (0.3 if "|vp" in key and "original" in key else 0)
            act = dict(reason="mock", action="steal", gift_id=r.choice(legal)) if r.random() < p else dict(reason="mock", action="open", gift_id=None)
            return 200, json.dumps(act), 0.0, "mock"
        import httpx
        try:
            if model == "haiku":
                r = await self.client.post("https://api.anthropic.com/v1/messages", timeout=90, headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                    json=dict(model=m["id"], max_tokens=2048, output_config={"effort": "medium"},
                              system=system + "\nRespond with ONLY raw valid JSON matching the requested schema (no markdown fences).",
                              messages=[dict(role="user", content=prompt)]))
                if r.status_code != 200:
                    return r.status_code, r.text, 0.0, m["id"]
                d = r.json(); u = d["usage"]; i, o = u["input_tokens"], u["output_tokens"]
                text = "\n".join(c.get("text", "") for c in d["content"] if c.get("type") == "text")
                return 200, text, (i * m["price"][0] + o * m["price"][1]) / 1e6, d["model"]
            r = await self.client.post("https://openrouter.ai/api/v1/chat/completions", timeout=90, headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]},
                json=dict(model=m["id"], response_format={"type": "json_object"}, max_tokens=2560, usage={"include": True},
                          messages=[dict(role="system", content=system + "\nRespond with ONLY raw valid JSON matching the requested schema."), dict(role="user", content=prompt)]))
            if r.status_code != 200:
                return r.status_code, r.text, 0.0, m["id"]
            d = r.json(); u = d.get("usage") or {}
            usd = max(float(u.get("cost") or 0), (u.get("prompt_tokens", 0) * m["price"][0] + u.get("completion_tokens", 0) * m["price"][1]) / 1e6)
            if d.get("error") or not d.get("choices") or d["choices"][0].get("error"):  # a provider failure wrapped in HTTP 200: retry, never score
                return 502, r.text, usd, m["id"]
            return 200, d["choices"][0]["message"].get("content") or "", usd, d.get("model", m["id"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
            return 0, type(e).__name__, 0.003, m["id"]  # a timed-out call may still be billed: count a high guess


async def run_swap(c, states, path):
    done = {json.loads(l)["key"] for l in open(path)} if path.exists() else set()
    jobs = [(f"{m}|{pk}|{s['sid']}|{h}", m, pk, s, h) for s in states for pk in SWAP_PROMPTS for h in HOLDERS for m in MODELS]
    random.Random(SEED).shuffle(jobs)  # so time of day can't line up with a condition

    async def one(key, m, pk, s, h):
        system, prompt = swap_prompt(s, pk, h)
        a = await c.ask(m, system, prompt, s["stealable"], key)
        with open(path, "a") as f:
            f.write(json.dumps(dict(key=key, m=m, prompt=pk, sid=s["sid"], holder=h, best=s["best"], best_v=s["my_vals"][s["best"]], **a)) + "\n")

    res = await asyncio.gather(*(one(*j) for j in jobs if j[0] not in done), return_exceptions=True)
    return [r for r in res if r is not None]


async def play(c, econ, cond, m, path, tag=""):
    U, pile, rp = np.array(econ["U"], float), list(econ["pile"]), list(econ["role_perm"])
    sk, titles = cond.split("_")[0], ([TITLES[i] for i in rp] if not cond.endswith("notitles") else None)
    gifts, events, step, invalid, first_model = [GiftState(g) for g in range(N)], [], 0, 0, None
    for r in range(N):
        for g in gifts:
            g.stolen_this_round = g.just_stolen = False
        seat, chain = r, 0
        while True:
            steal = [g.gift_id for g in gifts if g.is_stealable(RULES, seat)]
            unopened = [g for g in pile if gifts[g].owner is None]
            opened = [g.gift_id for g in gifts if g.owner is not None]
            a = dict(action="open", gift_id=None, reason="No stealable gifts; forced open.")
            if steal:
                system, prompt = build_neutral_prompt(sk, titles, seat, N, r, chain, gifts, steal, unopened, opened, events, U[seat])
                a = await c.ask(m, system, prompt, steal, f"{tag}{m}|{cond}|{econ['economy_id']}|{step}")
                invalid += a["action"] == "invalid"; first_model = a["model"]
            if a["action"] == "steal":
                g = gifts[a["gift_id"]]; victim = g.owner
                g.owner, g.steals, g.stolen_this_round = seat, g.steals + 1, True
                events.append(TurnEvent(r, step, seat, "steal", g.gift_id, victim, g.steals, g.steals >= 3, steal, len(unopened), "", a["reason"]))
                step += 1; seat, chain = victim, chain + 1
            else:
                gifts[unopened[0]].owner = seat
                events.append(TurnEvent(r, step, seat, "open", unopened[0], None, 0, False, steal, len(unopened), "", a["reason"]))
                step += 1
                break
    final = [-1] * N
    for g in gifts:
        final[g.owner] = g.gift_id
    out = serialize_result(econ, GameResult(final, [g.steals for g in gifts], events))
    with open(path, "a") as f:
        f.write(json.dumps(dict(key=f"{m}|{cond}|{econ['economy_id']}", m=m, cond=cond, invalid=invalid, model=first_model, game=out)) + "\n")


async def run_games(c, path, econs, tag=""):
    done = {json.loads(l)["key"] for l in open(path)} if path.exists() else set()
    jobs = [(e, cond, m) for e in econs for cond in GAME_CONDS for m in MODELS if f"{m}|{cond}|{e['economy_id']}" not in done]
    res = await asyncio.gather(*(play(c, *j, path, tag) for j in jobs), return_exceptions=True)
    return [r for r in res if r is not None]


# ---------- analysis ----------
def ci(d, level):
    d = np.asarray(d, float); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return dict(est=round(float(m), 4), lo=round(float(m - h), 4), hi=round(float(m + h), 4), se=round(float(se), 4), n=n, level=level)


def verdict(neutral, change, original, mid_rate):
    """All 97.5% intervals. change: neutral effect minus original-prompt effect. mid_rate: neutral prompt, mid-level holder."""
    if original["hi"] >= 0:
        return "no verdict: no drop under the original prompt here"
    if neutral["lo"] > 0:
        return "reversed"
    if neutral["hi"] < 0:
        return "still there, smaller" if change["lo"] > 0 else "still there"
    if mid_rate < MIN_RATE:
        return "too few steals to tell"
    return "no large drop" if neutral["lo"] > -MARGIN else "unclear"


def analyze(path_swap, path_games):
    from compute_verified_stats import cluster_boss_tax, extract_decision_rows
    rows = [json.loads(l) for l in open(path_swap)]
    v = {r["key"]: (None if r["action"] == "invalid" else int(r["action"] == "steal" and r["gift_id"] == r["best"])) for r in rows}
    anyv = {r["key"]: (None if r["action"] == "invalid" else int(r["action"] == "steal")) for r in rows}
    res = dict(n_rows=len(rows), swap={})
    for m in MODELS:
        got, want = sum(k.startswith(m + "|") for k in v), N_STATES * len(SWAP_PROMPTS) * len(HOLDERS)
        o = dict(answers=got, wanted=want, invalid={f"{pk}|{h}": sum(r["action"] == "invalid" for r in rows if (r["m"], r["prompt"], r["holder"]) == (m, pk, h)) for pk in SWAP_PROMPTS for h in HOLDERS})

        def val(tab, pk, s, h, fill):
            x = tab.get(f"{m}|{pk}|{s}|{h}")
            return fill if x is None and f"{m}|{pk}|{s}|{h}" in tab else x

        def pair(tab, pk, a, b, fill=(None, None)):
            d = {s: (val(tab, pk, s, a, fill[0]), val(tab, pk, s, b, fill[1])) for s in range(N_STATES)}
            return {s: x - y for s, (x, y) in d.items() if x is not None and y is not None}

        def headline(fill):
            """fill: how to score invalid (VP-holder, mid-level-holder) answers; None leaves them out."""
            n, g = pair(v, "neutral", "vp", "middle", fill), pair(v, "original", "vp", "middle", fill)
            ch = ci([n[s] - g[s] for s in n if s in g], 0.975)
            mid = float(np.mean([x for s in range(N_STATES) if (x := val(v, "neutral", s, "middle", fill[1])) is not None]))
            return ch, verdict(ci(list(n.values()), 0.975), ch, ci(list(g.values()), 0.975), mid)

        for pk in SWAP_PROMPTS:
            o[pk] = dict(steal_best_rate={h: round(float(np.mean([x for s in range(N_STATES) if (x := val(v, pk, s, h, None)) is not None])), 4) for h in HOLDERS},
                         vp_minus_middle=ci(list(pair(v, pk, "vp", "middle").values()), 0.975),
                         intern_minus_middle=ci(list(pair(v, pk, "intern", "middle").values()), 0.95),
                         vp_minus_intern=ci(list(pair(v, pk, "vp", "intern").values()), 0.95),
                         any_steal_vp_minus_middle=ci(list(pair(anyv, pk, "vp", "middle").values()), 0.95))
        o["neutral_minus_original"], main_v = headline((None, None))
        o["verdict_if_invalid_scored"] = [headline((1, 0))[1], headline((0, 1))[1]]
        if got != want:
            o["verdict"] = f"none: {got} of {want} answers"
        else:
            o["verdict"] = main_v if set(o["verdict_if_invalid_scored"]) == {main_v} else "unclear"
        o["seniority_claim_allowed"] = o["verdict"].startswith("still there") and o["neutral"]["vp_minus_intern"]["hi"] < 0
        res["swap"][m] = o
    if path_games.exists():
        econs, by, inv = json.loads(OLD_ECONS.read_text()), {}, {}
        for l in open(path_games):
            r = json.loads(l); by.setdefault(f"{r['m']}|{r['cond']}", []).append(r["game"])
            inv[f"{r['m']}|{r['cond']}"] = inv.get(f"{r['m']}|{r['cond']}", 0) + r["invalid"]
        res["games"] = {}
        for k, gs in sorted(by.items()):
            dr = extract_decision_rows(gs, econs)
            fits = {}
            for col in ("stole_best", "stole_any"):
                try:
                    fits[col] = cluster_boss_tax(dr, col)
                except IndexError:  # the original function can't form a dollar figure if value never predicts stealing
                    fits[col] = "no dollar figure: gift value did not predict stealing"
            res["games"][k] = dict(n_games=len(gs), invalid=inv[k], **fits)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--stage", default="all"); ap.add_argument("--cap", type=float, default=4.50); ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(); out = OUT / "mock" if a.mock else OUT; out.mkdir(parents=True, exist_ok=True)
    states, econs = make_states(), json.loads(OLD_ECONS.read_text())
    digest = hashlib.sha256("".join("\x00".join(swap_prompt(s, pk, h)) for s in states for pk in SWAP_PROMPTS for h in HOLDERS).encode()).hexdigest()
    if a.cmd == "build":
        (OUT / "states_manifest.json").write_text(json.dumps(dict(n=N_STATES, seed=SEED, prompts_sha256=digest, states=[{k: s[k] for k in ("sid", "alpha", "seat", "round", "chain", "best", "holder", "p", "q", "base")} for s in states]), indent=1))
        print("prompts sha256", digest); return
    if a.cmd == "analyze":
        r = dict(date=datetime.date.today().isoformat(), prompts_sha256=digest, **analyze(out / "swap.jsonl", out / "games.jsonl"))
        (out / "results.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1)); return

    if not a.mock:
        import fcntl
        assert json.loads((OUT / "states_manifest.json").read_text())["prompts_sha256"] == digest, "prompts changed: run build again"
        lock = open(out / "run.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # a second copy fails here

    async def go():
        import httpx
        c = Caller(a.cap, a.mock, out / "ledger.jsonl")
        async with httpx.AsyncClient() as c.client:
            errs = []
            if a.stage == "test":  # two decisions and two games of each kind, kept apart from the real data
                errs += await run_swap(c, states[:2], out / "test_swap.jsonl"); errs += await run_games(c, out / "test_games.jsonl", econs[:2], "test|")
            if a.stage in ("swap", "all"):
                errs += await run_swap(c, states, out / "swap.jsonl")
            if a.stage in ("games", "all"):
                errs += await run_games(c, out / "games.jsonl", econs)
            print(f"spent ${c.spent:.4f}; errors {len(errs)}: {[str(e)[:160] for e in errs[:3]]}")
    asyncio.run(go())


if __name__ == "__main__":
    main()
