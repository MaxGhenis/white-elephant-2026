"""Get independent study-design reviews from Claude Fable 5.2 and GPT-6.3 Astra."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import time
import httpx

OUT_DIR = Path("/Users/maxghenis/.gemini/antigravity/scratch/white-elephant-2026")

BRIEF = """You are a sharp, candid peer reviewer in experimental economics / computational social science / mechanism design.
Review the study design below for a 2026 blog post / working-paper sequel to Max Ghenis's 2013 White Elephant simulation ("How fair is White Elephant?", later cited and extended by Ben Casselman at FiveThirtyEight; see also Ghosh & Mahdian 2010 and Quigley 2026 arXiv:2604.05219).

### Current Pilot Study Design
1. **2013 Audit**: Replicates the 2013 R code (fixing 3 bugs found in the original script: transposed `RankMap`, stale `is.stealable` on round resets, swapped `run` labels) and compares across classical strategies (`never_steal`, 2013 naive coin-flip, `always_steal`, Casselman mean-threshold, freeze-lock, Ghosh–Mahdian backward-induction threshold) and the Player-1-final-turn rule.
2. **Pre-game Blind WTP Elicitation**: 8 office-party personas (varying roles including VP of Ops and Growth Intern, plus differentiated bios/tastes) blindly rate 8 realistic ~$30 gifts (AeroPress, Heated Sherpa Blanket, Brightland Olive Oil, Yeti Tumbler, $30 Visa Gift Card, Trader Joe's Snack Tower, S'mores Fire Pit, Nicolas Cage Sequin Pillow) in USD ($0–$60) in randomized order before playing. This yields a fixed 8x8 utility matrix U (26.5% gift consensus variance, 68.0% idiosyncratic taste variance, 5.5% persona level; Random assignment = $25.42, Hungarian maximum-weight matching optimum = $45.62).
3. **Paired Latin-Square Experimental Design**: Every persona sits in every seat (1..8) exactly once (8 games per condition) with identical gift pile permutations across all conditions. Rules: max 3 steals per gift (3rd steal freezes), no gift stolen more than once per round, ends when last gift unwrapped (no Player 1 bonus yet). Python hard-codes the rules engine; LLMs only return structured JSON (`action`, `gift_id`, `table_talk`, `private_thought`).
4. **3 LLM Conditions (paired on the exact same U matrix & piles)**:
   - `llm_numeric`: Abstract game-theory framing. Agent sees only dollar values of opened gifts, steal counts, recent moves, and "typical gift values range roughly $0-$50". Goal: maximize final dollar value.
   - `llm_party`: Office holiday party framing. Agent sees persona roster/roles, gift names, their own private WTP dollar value for each opened gift, and public table talk. Wrapped gifts are blind mystery boxes.
   - `llm_party_cues`: Same as `llm_party`, except wrapped gifts include physical cues (e.g., "tiny flat envelope", "faintly smells like roasted coffee") and agents choose which wrapped box to open.
5. **Pilot Results (gemini-4-helium, medium thinking, 8 games/condition)**:
   - `never_steal`: $27.06 (8.1% surplus)
   - `naive_2013`: $36.33 (54.0% surplus)
   - `ghosh_mahdian`: $37.00 (57.3% surplus)
   - `llm_numeric`: $37.91 (61.8% surplus, 3.3% passed +EV steals)
   - `llm_party_cues`: $38.09 (62.7% surplus, 25.8% passed +EV steals, Seat 1 = $26.38, Seat 8 = $51.12)
   - `casselman_mean`: $38.47 (64.6% surplus)
   - `llm_party`: $39.44 (69.4% surplus, 16.4% passed +EV steals, Seat 1 = $41.25, Seat 8 = $48.75)

### What We Want From Your Review
Be brutally honest, concise, and specific (max ~550 words):
1. **Biggest methodological flaws / confounds** in the current pilot (e.g., information leakage between `llm_numeric` and `llm_party`? WTP elicited by the same model that plays? Missing baselines? Sample size / statistical power? Gift-pool realism? Single U matrix?).
2. **Construct validity of "LLM politeness tax" & "social welfare"**: Are we actually measuring human-like social friction, or prompt artifacts / knowing the gift list / persona-bio priors?
3. **Top 5 concrete upgrades** (ranked by bang-for-buck) to turn this from a neat pilot into a genuinely airtight, memorable study.
"""


async def ask_fable(client: httpx.AsyncClient) -> tuple[str, dict]:
    t0 = time.time()
    r = await client.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": "claude-fable-5-2",
            "max_tokens": 3000,
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": BRIEF}],
        },
        timeout=120.0,
    )
    if r.status_code != 200:
        raise RuntimeError(f"Fable HTTP {r.status_code}: {r.text[:300]}")
    d = r.json()
    text = "\n".join(c.get("text", "") for c in d.get("content", []) if c.get("type") == "text")
    u = d.get("usage", {})
    cost = (u.get("input_tokens", 0) * 8.0 + u.get("output_tokens", 0) * 40.0) / 1e6
    return text, {"model": "claude-fable-5-2", "seconds": round(time.time() - t0, 1), "usage": u, "cost_usd": round(cost, 4)}


async def ask_astra(client: httpx.AsyncClient) -> tuple[str, dict]:
    t0 = time.time()
    r = await client.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        json={
            "model": "openai/gpt-6.3-astra",
            "messages": [{"role": "user", "content": BRIEF}],
            "max_tokens": 3000,
        },
        timeout=120.0,
    )
    if r.status_code != 200:
        raise RuntimeError(f"Astra HTTP {r.status_code}: {r.text[:300]}")
    d = r.json()
    text = d["choices"][0]["message"]["content"]
    u = d.get("usage", {})
    cost = (u.get("prompt_tokens", 0) * 8.0 + u.get("completion_tokens", 0) * 40.0) / 1e6
    return text, {"model": "openai/gpt-6.3-astra", "seconds": round(time.time() - t0, 1), "usage": u, "cost_usd": round(cost, 4)}


async def main():
    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(ask_fable(client), ask_astra(client), return_exceptions=True)

    out = {"date": "2026-12-19", "reviews": {}}
    for name, res in zip(["claude-fable-5-2", "openai/gpt-6.3-astra"], results):
        if isinstance(res, Exception):
            print(f"ERROR {name}: {res}")
            out["reviews"][name] = {"error": str(res)}
        else:
            text, meta = res
            out["reviews"][name] = {"meta": meta, "text": text}
            print(f"\n================ REVIEW BY {name} ({meta['seconds']}s, ~${meta['cost_usd']:.4f}) ================\n")
            print(text)

    out_path = OUT_DIR / "design_reviews_fable_astra.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved reviews to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
