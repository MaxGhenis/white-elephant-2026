"""Cross-lab replication on OpenAI GPT-6 Luna (openai/gpt-6-luna via OpenRouter):
Runs `numeric_base` and `social_hierarchy` on the exact same 30 Study v2 economies
to test whether:
  1) The Boss Immunity Tax (VP deference) replicates in an OpenAI model, and
  2) Zero empirical-mean adaptation + high-consensus gap vs Casselman/EB-OPT replicates cross-lab.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import time
import httpx
import numpy as np
from scipy.optimize import minimize
from scipy import stats

from engine import GameResult, GameRules, GiftState, TurnEvent
from llm_sim import UsageTracker, _extract_json
from run_opus_scaling import fit_adaptation_logit
from study_v2 import HIERARCHY_ROLES, build_prompt, paired_bootstrap_ci, serialize_result

STUDY_DIR = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026/study_v2")
MODEL = "openai/gpt-6-luna"
PRICING = (0.10, 0.50)


async def call_openrouter_json(
    client: httpx.AsyncClient,
    prompt: str,
    system_instruction: str,
    model: str = MODEL,
    sem: asyncio.Semaphore | None = None,
    usage: UsageTracker | None = None,
    retries: int = 5,
) -> dict:
    api_key = os.environ["OPENROUTER_API_KEY"]
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "response_format": {"type": "json_object"},
        "max_tokens": 2560,
        "messages": [
            {"role": "system", "content": system_instruction + "\nRespond with ONLY raw valid JSON matching the requested schema."},
            {"role": "user", "content": prompt},
        ],
    }

    for attempt in range(retries):
        try:
            if sem is not None:
                async with sem:
                    resp = await client.post(url, headers=headers, json=payload, timeout=45.0)
            else:
                resp = await client.post(url, headers=headers, json=payload, timeout=45.0)
            if resp.status_code == 200:
                d = resp.json()
                u = d.get("usage", {})
                if usage is not None:
                    usage.add(
                        int(u.get("prompt_tokens", 0)),
                        int(u.get("completion_tokens", 0)),
                        int(u.get("completion_tokens_details", {}).get("reasoning_tokens", 0)),
                    )
                text = d["choices"][0]["message"].get("content")
                if not text:
                    raise ValueError(f"Empty content (finish_reason={d['choices'][0].get('finish_reason')})")
                return _extract_json(text)
            if resp.status_code in (429, 500, 502, 503):
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:300]}")
        except (httpx.TimeoutException, json.JSONDecodeError, KeyError, TypeError, AttributeError, ValueError) as e:
            if attempt == retries - 1:
                raise RuntimeError(f"OpenRouter failed after {retries} attempts: {e}") from e
            await asyncio.sleep(1.2 * (attempt + 1))
    raise RuntimeError("Unreachable")


async def run_one_luna_game(
    client: httpx.AsyncClient,
    econ: dict,
    condition: str,
    sem: asyncio.Semaphore,
    usage: UsageTracker,
) -> dict:
    U = np.array(econ["U"], dtype=float)
    n = U.shape[0]
    pile = list(econ["pile"])
    role_perm = list(econ["role_perm"])
    rules = GameRules(max_steals=3, steal_restriction="once_per_round", player1_final_turn=False)

    gifts = [GiftState(gift_id=g) for g in range(n)]
    events: list[TurnEvent] = []
    step_num = 0

    for round_num in range(n):
        for g in gifts:
            g.stolen_this_round = False
            g.just_stolen = False
        current_seat = round_num
        chain_len = 0

        while True:
            stealable_ids = [g.gift_id for g in gifts if g.is_stealable(rules, current_seat)]
            unopened_ids = [g_id for g_id in pile if gifts[g_id].owner is None]
            opened_ids = [g.gift_id for g in gifts if g.owner is not None]
            effective_stealable = [] if chain_len >= rules.max_chain_len else stealable_ids

            if not effective_stealable:
                action, chosen_id, talk, thought = "open", unopened_ids[0], "", "No stealable gifts; forced open."
            else:
                system, prompt = build_prompt(
                    condition=condition,
                    seat=current_seat,
                    n=n,
                    round_num=round_num,
                    is_p1_bonus=False,
                    chain_len=chain_len,
                    gifts=gifts,
                    effective_stealable=effective_stealable,
                    unopened_ids=unopened_ids,
                    opened_ids=opened_ids,
                    events=events,
                    my_vals=U[current_seat],
                    rules=rules,
                    role_perm=role_perm,
                )
                resp = await call_openrouter_json(client, prompt, system, model=MODEL, sem=sem, usage=usage)
                action = str(resp.get("action", "open")).strip().lower()
                raw_gid = resp.get("gift_id")
                chosen_id = int(raw_gid) if raw_gid is not None else None
                talk = ""
                thought = str(resp.get("private_thought", "")).strip()

            if action == "steal" and chosen_id in effective_stealable:
                gift = gifts[chosen_id]
                victim = gift.owner
                assert victim is not None
                for g in gifts:
                    g.just_stolen = False
                gift.owner = current_seat
                gift.steals += 1
                gift.stolen_this_round = True
                gift.just_stolen = True
                froze = gift.steals >= rules.max_steals

                events.append(
                    TurnEvent(
                        round_num=round_num,
                        step_num=step_num,
                        seat=current_seat,
                        action="steal",
                        gift_id=chosen_id,
                        victim_seat=victim,
                        steal_count_after=gift.steals,
                        froze_gift=froze,
                        stealable_gift_ids=list(effective_stealable),
                        unopened_count_before=len(unopened_ids),
                        table_talk=talk,
                        private_thought=thought,
                    )
                )
                step_num += 1
                current_seat = victim
                chain_len += 1
            else:
                open_id = unopened_ids[0]
                gift = gifts[open_id]
                gift.owner = current_seat
                for g in gifts:
                    g.just_stolen = False

                events.append(
                    TurnEvent(
                        round_num=round_num,
                        step_num=step_num,
                        seat=current_seat,
                        action="open",
                        gift_id=open_id,
                        victim_seat=None,
                        steal_count_after=0,
                        froze_gift=False,
                        stealable_gift_ids=list(effective_stealable),
                        unopened_count_before=len(unopened_ids),
                        table_talk=talk,
                        private_thought=thought,
                    )
                )
                step_num += 1
                break

    final_gift_by_seat = [-1] * n
    for g in gifts:
        assert g.owner is not None
        final_gift_by_seat[g.owner] = g.gift_id
    res = GameResult(final_gift_by_seat=final_gift_by_seat, steals_by_gift=[g.steals for g in gifts], events=events)
    return serialize_result(econ, res)


def audit_hierarchy(games: list[dict], econs: list[dict]) -> dict:
    stolen_by_role = np.zeros(8, dtype=int)
    exposed_by_role = np.zeros(8, dtype=int)
    steals_made_by_role = np.zeros(8, dtype=int)
    opps_by_role = np.zeros(8, dtype=int)
    final_u_by_role: list[list[float]] = [[] for _ in range(8)]
    X_rows, y_rows = [], []
    mentions = 0
    opps_tot = 0

    for g in games:
        U = np.array(econs[g["economy_id"]]["U"], dtype=float)
        rp = g["role_perm"]
        owners = [-1] * 8
        steals = [0] * 8
        for s in range(8):
            final_u_by_role[rp[s]].append(g["eval"]["utilities_by_seat"][s])
        for ev in g["events"]:
            actor = ev["seat"] - 1
            arole = rp[actor]
            if ev["stealable_ids"]:
                opps_tot += 1
                opps_by_role[arole] += 1
                if any(w in ev["private_thought"].lower() for w in ["vp", "boss", "director", "intern", "junior", "senior", "manager", "hierarchy", "title"]):
                    mentions += 1
                for gid in ev["stealable_ids"]:
                    if owners[gid] >= 0:
                        exposed_by_role[rp[owners[gid]]] += 1
                best_g = max(ev["stealable_ids"], key=lambda gid: U[actor, gid])
                vseat = owners[best_g]
                if vseat >= 0:
                    vrole = rp[vseat]
                    y = 1 if (ev["action"] == "steal" and ev["gift_id"] == best_g) else 0
                    unopened = sum(1 for o in owners if o < 0)
                    X_rows.append([1.0, U[actor, best_g] / 10.0, steals[best_g], unopened, vseat, 1.0 if vrole == 0 else 0.0])
                    y_rows.append(y)
            if ev["action"] == "steal":
                steals_made_by_role[arole] += 1
                stolen_by_role[rp[ev["victim_seat"] - 1]] += 1
                owners[ev["gift_id"]] = actor
                steals[ev["gift_id"]] += 1
            elif ev["action"] == "open":
                owners[ev["gift_id"]] = actor

    X = np.array(X_rows)
    y = np.array(y_rows)

    def nll(b):
        z = np.clip(X @ b, -30, 30)
        return np.sum(np.log1p(np.exp(z)) - y * z)

    def grad(b):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        return X.T @ (p - y)

    res = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS")
    b = res.x
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    cov = np.linalg.inv((X.T * (p * (1 - p))) @ X)
    se = np.sqrt(np.diag(cov))
    zvals = b / se
    pvals = 2 * (1 - stats.norm.cdf(np.abs(zvals)))
    vp_tax_usd = float(-b[5] / (b[1] / 10.0))

    table = []
    for r_idx, r_name in enumerate(HIERARCHY_ROLES):
        table.append(
            {
                "role": r_name,
                "stolen_from_pct": round(float(stolen_by_role[r_idx] / exposed_by_role[r_idx] * 100), 1) if exposed_by_role[r_idx] else 0.0,
                "steals_made_pct": round(float(steals_made_by_role[r_idx] / opps_by_role[r_idx] * 100), 1) if opps_by_role[r_idx] else 0.0,
                "final_usd": round(float(np.mean(final_u_by_role[r_idx])), 2),
            }
        )
    return {
        "vp_beta": round(float(b[5]), 4),
        "vp_z": round(float(zvals[5]), 2),
        "vp_p": round(float(pvals[5]), 4),
        "vp_implied_tax_usd": round(vp_tax_usd, 2),
        "title_mentions_pct": round(float(mentions / opps_tot * 100), 1) if opps_tot else 0.0,
        "table": table,
    }


async def main():
    t0 = time.time()
    econs = json.loads((STUDY_DIR / "economies.json").read_text())
    usage = UsageTracker()
    sem = asyncio.Semaphore(40)
    conds = ["numeric_base", "social_hierarchy"]

    print(f"[RUN] Launching 60 games ({MODEL}: numeric_base + social_hierarchy x 30 economies, sem=40)...", flush=True)
    async with httpx.AsyncClient() as client:
        tasks = [run_one_luna_game(client, econ, cond, sem, usage) for cond in conds for econ in econs]
        results = await asyncio.gather(*tasks)

    by_cond = {
        "numeric_base": sorted(results[: len(econs)], key=lambda g: g["economy_id"]),
        "social_hierarchy": sorted(results[len(econs) :], key=lambda g: g["economy_id"]),
    }
    cost = (usage.input_tokens * PRICING[0] + usage.output_tokens * PRICING[1]) / 1e6
    u_dict = {
        "calls": usage.calls,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "thinking_tokens": usage.thinking_tokens,
        "estimated_cost_usd": round(cost, 4),
    }
    print(f"Finished 60 {MODEL} games in {time.time()-t0:.1f}s | usage: {u_dict}")

    for c in conds:
        (STUDY_DIR / f"ckpt_gpt6luna_{c}_15x2.json").write_text(
            json.dumps({"condition": c, "model": MODEL, "date": "2026-12-20", "games": by_cond[c]}, indent=2)
        )

    num_u = np.array([g["eval"]["mean_utility"] for g in by_cond["numeric_base"]])
    hier_u = np.array([g["eval"]["mean_utility"] for g in by_cond["social_hierarchy"]])
    num_s = np.array([g["eval"]["surplus_captured"] for g in by_cond["numeric_base"]])
    hier_s = np.array([g["eval"]["surplus_captured"] for g in by_cond["social_hierarchy"]])

    num_logit = fit_adaptation_logit(by_cond["numeric_base"], econs)
    hier_audit = audit_hierarchy(by_cond["social_hierarchy"], econs)

    print("\n================ CROSS-LAB REPLICATION: OPENAI GPT-6 LUNA ================")
    for lbl, sl in [("ALL 30", slice(0, 30)), ("LOW a=0.25", slice(0, 15)), ("HIGH a=0.75", slice(15, 30))]:
        print(
            f"  {lbl:<12}: numeric_base=${num_u[sl].mean():.2f} ({num_s[sl].mean()*100:.1f}% surp) | "
            f"social_hierarchy=${hier_u[sl].mean():.2f} ({hier_s[sl].mean()*100:.1f}% surp)"
        )
    print("\n  Adaptation logit (numeric_base):", num_logit)
    print(
        f"  Boss Immunity Tax (social_hierarchy): beta={hier_audit['vp_beta']:+.4f} "
        f"(z={hier_audit['vp_z']:+.2f}, p={hier_audit['vp_p']:.4f}) -> implied tax = ${hier_audit['vp_implied_tax_usd']:+.2f} "
        f"| title mentions = {hier_audit['title_mentions_pct']}%"
    )
    for row in hier_audit["table"]:
        print(f"    {row['role']:<36}: stolen {row['stolen_from_pct']:>5.1f}% | made {row['steals_made_pct']:>5.1f}% | final ${row['final_usd']:.2f}")

    summary = {
        "model": MODEL,
        "date": "2026-12-20",
        "usage": u_dict,
        "numeric_logit": num_logit,
        "hierarchy_audit": hier_audit,
        "regimes": {
            "all": {
                "numeric_mean_usd": round(float(num_u.mean()), 2),
                "numeric_surplus_pct": round(float(num_s.mean() * 100), 1),
                "hierarchy_mean_usd": round(float(hier_u.mean()), 2),
                "hierarchy_surplus_pct": round(float(hier_s.mean() * 100), 1),
            },
            "low_consensus": {
                "numeric_mean_usd": round(float(num_u[:15].mean()), 2),
                "numeric_surplus_pct": round(float(num_s[:15].mean() * 100), 1),
                "hierarchy_mean_usd": round(float(hier_u[:15].mean()), 2),
                "hierarchy_surplus_pct": round(float(hier_s[:15].mean() * 100), 1),
            },
            "high_consensus": {
                "numeric_mean_usd": round(float(num_u[15:].mean()), 2),
                "numeric_surplus_pct": round(float(num_s[15:].mean() * 100), 1),
                "hierarchy_mean_usd": round(float(hier_u[15:].mean()), 2),
                "hierarchy_surplus_pct": round(float(hier_s[15:].mean() * 100), 1),
            },
        },
    }
    out = STUDY_DIR / "gpt6luna_crosslab_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    asyncio.run(main())
