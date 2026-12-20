"""Async LLM client (Gemini 4 Helium & Claude Haiku 5.5) with exact token/cost accounting."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
import re
from typing import Any
import httpx
import numpy as np

from engine import GameResult, GameRules, GameStateView, GiftState, TurnEvent
from personas import GIFTS, PERSONAS, Gift, Persona

DEFAULT_MODEL = "gemini-4-helium"

# USD per 1M tokens (input, output incl. thinking) as of 2026-12-19
MODEL_PRICING: dict[str, tuple[float, float]] = {
    "gemini-4-helium": (1.50, 7.50),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.00, 40.00),
    "openai/gpt-6.3-astra": (8.00, 40.00),
}


@dataclass
class UsageTracker:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0

    def add(self, inp: int, out: int, think: int = 0) -> None:
        self.calls += 1
        self.input_tokens += inp
        self.output_tokens += out
        self.thinking_tokens += think

    def cost_usd(self, model: str, output_includes_thinking: bool = True) -> float:
        pin, pout = MODEL_PRICING.get(model, (0.0, 0.0))
        billable_out = self.output_tokens if output_includes_thinking else (self.output_tokens + self.thinking_tokens)
        return (self.input_tokens * pin + billable_out * pout) / 1e6

    def to_dict(self, model: str, output_includes_thinking: bool = True) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "estimated_cost_usd": round(self.cost_usd(model, output_includes_thinking), 4),
        }


def _extract_json(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            return json.loads(m.group(0))
        raise


async def call_gemini_json(
    client: httpx.AsyncClient,
    prompt: str,
    system_instruction: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.4,
    thinking_level: str = "medium",
    sem: asyncio.Semaphore | None = None,
    usage: UsageTracker | None = None,
    retries: int = 4,
) -> dict[str, Any]:
    api_key = os.environ["GEMINI_API_KEY"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": temperature,
            "thinkingConfig": {"thinkingLevel": thinking_level},
        },
    }

    for attempt in range(retries):
        try:
            if sem is not None:
                async with sem:
                    resp = await client.post(url, json=payload, timeout=45.0)
            else:
                resp = await client.post(url, json=payload, timeout=45.0)
            if resp.status_code == 200:
                data = resp.json()
                um = data.get("usageMetadata", {})
                if usage is not None:
                    usage.add(
                        int(um.get("promptTokenCount", 0)),
                        int(um.get("candidatesTokenCount", 0)) + int(um.get("thoughtsTokenCount", 0)),
                        int(um.get("thoughtsTokenCount", 0)),
                    )
                parts = data["candidates"][0]["content"]["parts"]
                text = ""
                for p in parts:
                    if not p.get("thought") and "text" in p:
                        text = p["text"]
                return _extract_json(text)
            if resp.status_code in (429, 500, 503):
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")
        except (httpx.TimeoutException, json.JSONDecodeError, KeyError) as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Gemini call failed after {retries} attempts: {e}") from e
            await asyncio.sleep(1.0 * (attempt + 1))
    raise RuntimeError("Unreachable")


async def call_anthropic_json(
    client: httpx.AsyncClient,
    prompt: str,
    system_instruction: str,
    model: str = "claude-haiku-5-5",
    effort: str = "medium",
    max_tokens: int = 2048,
    sem: asyncio.Semaphore | None = None,
    usage: UsageTracker | None = None,
    retries: int = 4,
) -> dict[str, Any]:
    api_key = os.environ["ANTHROPIC_API_KEY"]
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "output_config": {"effort": effort},
        "system": system_instruction + "\nRespond with ONLY raw valid JSON matching the requested schema (no markdown fences).",
        "messages": [{"role": "user", "content": prompt}],
    }

    for attempt in range(retries):
        try:
            if sem is not None:
                async with sem:
                    resp = await client.post(url, headers=headers, json=payload, timeout=60.0)
            else:
                resp = await client.post(url, headers=headers, json=payload, timeout=60.0)
            if resp.status_code == 200:
                data = resp.json()
                u = data.get("usage", {})
                if usage is not None:
                    usage.add(
                        int(u.get("input_tokens", 0)),
                        int(u.get("output_tokens", 0)),
                        int(u.get("output_tokens_details", {}).get("thinking_tokens", 0)),
                    )
                text_parts = [c.get("text", "") for c in data.get("content", []) if c.get("type") == "text"]
                return _extract_json("\n".join(text_parts))
            if resp.status_code in (429, 500, 529):
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(f"Anthropic HTTP {resp.status_code}: {resp.text[:300]}")
        except (httpx.TimeoutException, json.JSONDecodeError, KeyError) as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Anthropic call failed after {retries} attempts: {e}") from e
            await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Unreachable")


async def call_llm_json(
    client: httpx.AsyncClient,
    prompt: str,
    system_instruction: str,
    model: str = DEFAULT_MODEL,
    effort: str = "medium",
    sem: asyncio.Semaphore | None = None,
    usage: UsageTracker | None = None,
) -> dict[str, Any]:
    if model.startswith("claude-"):
        return await call_anthropic_json(
            client, prompt, system_instruction, model=model, effort=effort, sem=sem, usage=usage
        )
    return await call_gemini_json(
        client, prompt, system_instruction, model=model, thinking_level=effort, sem=sem, usage=usage
    )


async def elicit_wtp_matrix(
    client: httpx.AsyncClient,
    model: str = DEFAULT_MODEL,
    seed: int = 42,
    usage: UsageTracker | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blindly elicit private dollar WTP ($0-$60) from each persona in randomized gift order."""
    rng = np.random.default_rng(seed)
    sem = asyncio.Semaphore(8)

    async def _elicit_one(persona: Persona) -> tuple[int, dict[int, float], dict[int, str]]:
        order = rng.permutation(len(GIFTS)).tolist()
        gift_lines = "\n".join(
            f"- gift_id={GIFTS[g].gid}: {GIFTS[g].name} — {GIFTS[g].description}"
            for g in order
        )
        system = (
            f"You are {persona.name}, {persona.role}. Bio: {persona.bio}\n"
            "You are privately rating how much each potential holiday gift is worth to YOU personally "
            "(in USD, from 0 to 60, where 0 = you'd throw it away/regift immediately, "
            "30 = you'd happily pay $30 of your own cash for it, 50+ = you'd be thrilled). "
            "Be honest, differentiated, and true to your persona—use the full range across gifts."
        )
        prompt = (
            "Rate each gift below privately (nobody else will see this). Return valid JSON:\n"
            '{"ratings": [{"gift_id": <int>, "wtp_usd": <number 0..60>, "reason": "<short 10-word reason>"}]}\n\n'
            f"Gifts:\n{gift_lines}"
        )
        out = await call_llm_json(
            client, prompt, system, model=model, effort="medium", sem=sem, usage=usage
        )
        wtps: dict[int, float] = {}
        reasons: dict[int, str] = {}
        for item in out["ratings"]:
            gid = int(item["gift_id"])
            wtps[gid] = float(np.clip(float(item["wtp_usd"]), 0.0, 60.0))
            reasons[gid] = str(item.get("reason", ""))
        return persona.pid, wtps, reasons

    results = await asyncio.gather(*[_elicit_one(p) for p in PERSONAS])
    n = len(PERSONAS)
    U = np.zeros((n, n), dtype=float)
    reasons_map: dict[str, dict[str, str]] = {}
    for pid, wtps, reasons in results:
        for gid in range(n):
            U[pid, gid] = wtps[gid]
        reasons_map[PERSONAS[pid].name] = {GIFTS[g].name: reasons[g] for g in range(n)}
    return U, reasons_map


async def play_llm_game(
    client: httpx.AsyncClient,
    mode: str,  # "llm_numeric" | "llm_party" | "llm_party_cues"
    seat_to_pid: list[int],
    U_persona: np.ndarray,
    unopened_order: list[int],
    rules: GameRules,
    model: str = DEFAULT_MODEL,
    effort: str = "medium",
    sem: asyncio.Semaphore | None = None,
    usage: UsageTracker | None = None,
) -> GameResult:
    """Run one async White Elephant game with LLM agents under strict Python rule enforcement."""
    n = len(seat_to_pid)
    # Seat-indexed utility matrix
    U_seat = U_persona[seat_to_pid, :]
    pile = list(unopened_order)
    gifts = [GiftState(gift_id=g) for g in range(n)]
    events: list[TurnEvent] = []
    step_num = 0

    roster_str = "\n".join(
        f"- Seat {s + 1}: {PERSONAS[seat_to_pid[s]].name} ({PERSONAS[seat_to_pid[s]].role})"
        for s in range(n)
    )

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

            pid = seat_to_pid[current_seat]
            persona = PERSONAS[pid]
            my_vals = U_seat[current_seat]

            # If seat 0 on round 0 (nothing stealable and pure numeric), still let party agent pick wrapper / talk
            if not effective_stealable and mode == "llm_numeric":
                action, chosen_id, talk, thought = "open", unopened_ids[0], "", "No gifts open yet; must open."
            else:
                if mode == "llm_numeric":
                    system = (
                        "You are a rational game-theory player in a White Elephant gift exchange. "
                        "Your ONLY goal is to maximize the dollar value of the gift you end up with when the game ends. "
                        "Consider both the immediate value of stealable gifts vs. the expected value of an unopened gift, "
                        "AND the risk that an attractive gift you hold might be stolen later (a gift with 3 steals is FROZEN and safe forever)."
                    )
                    opened_desc = "\n".join(
                        f"- Gift #{g}: your value = ${my_vals[g]:.0f} | holder = Seat {gifts[g].owner + 1} | "
                        f"steals = {gifts[g].steals}/{rules.max_steals} | "
                        f"{'STEALABLE' if g in effective_stealable else 'LOCKED/UNSTEALABLE'}"
                        for g in opened_ids
                    ) or "(none yet)"
                    recent_log = "\n".join(
                        f"  R{e.round_num + 1}: Seat {e.seat + 1} {e.action}ed Gift #{e.gift_id}"
                        + (f" from Seat {e.victim_seat + 1}" if e.victim_seat is not None else "")
                        + (" [FROZEN]" if e.froze_gift else "")
                        for e in events[-10:]
                    ) or "  (game start)"
                    prompt = (
                        f"Game rules: {n} players total, max {rules.max_steals} steals per gift (3rd steal freezes it permanently), "
                        f"a gift cannot be stolen more than once in the same round, game ends when the last gift is unwrapped.\n"
                        f"Current state: Round {round_num + 1}/{n}. You are Seat {current_seat + 1} "
                        f"({'reacting after your gift was stolen!' if chain_len > 0 else 'starting this round'}).\n"
                        f"Unopened gifts remaining: {len(unopened_ids)} (typical gift values range roughly $0-$50).\n\n"
                        f"Opened gifts on the table:\n{opened_desc}\n\n"
                        f"Recent moves:\n{recent_log}\n\n"
                        f"Legal stealable gift_ids: {effective_stealable}\n"
                        f"Choose either action='open' (unwrap a mystery gift) or action='steal' with gift_id in {effective_stealable}.\n"
                        'Return JSON: {"action": "open" | "steal", "gift_id": <int or null>, "private_thought": "<1-2 concise sentences>"}'
                    )
                else:
                    use_cues = mode == "llm_party_cues"
                    system = (
                        f"You are {persona.name} ({persona.role}) at your company's holiday White Elephant gift exchange. "
                        f"Your personality & preferences: {persona.bio}\n"
                        "Play naturally like a real human coworker at an office holiday party: you want a gift you actually "
                        "value, you notice who likes what and who is senior/junior, you weigh social awkwardness vs. getting "
                        "something great, and you can read the room from table talk"
                        + (" and inspect wrapped packages." if use_cues else ".")
                        + " Keep table_talk to 1 punchy, natural spoken sentence."
                    )
                    opened_desc = "\n".join(
                        f"- Gift #{g} ({GIFTS[g].name}): held by {PERSONAS[seat_to_pid[gifts[g].owner]].name} "
                        f"({PERSONAS[seat_to_pid[gifts[g].owner]].role}) | your private value = ${my_vals[g]:.0f} | "
                        f"steals = {gifts[g].steals}/{rules.max_steals} | "
                        f"{'STEALABLE' if g in effective_stealable else 'NOT STEALABLE RIGHT NOW'}"
                        for g in opened_ids
                    ) or "(none yet)"
                    if use_cues:
                        wrapped_section = (
                            "Wrapped gifts still in the pile (you can pick which wrapped gift_id to unwrap if you open):\n"
                            + "\n".join(f"- Wrapped #{g}: {GIFTS[g].wrapper_cue}" for g in unopened_ids)
                            + f"\nLegal wrapped gift_ids to open: {unopened_ids}"
                        )
                    else:
                        wrapped_section = (
                            f"Wrapped gifts remaining: {len(unopened_ids)} identical mystery boxes "
                            f"(if you choose action='open', set gift_id=null to unwrap the next box)."
                        )
                    recent_log = "\n".join(
                        f"  R{e.round_num + 1}: {PERSONAS[seat_to_pid[e.seat]].name} "
                        f"{'stole ' + GIFTS[e.gift_id].name + ' from ' + PERSONAS[seat_to_pid[e.victim_seat]].name if e.action == 'steal' else 'unwrapped ' + GIFTS[e.gift_id].name}"
                        + (" [FROZEN!]" if e.froze_gift else "")
                        + (f' — said: "{e.table_talk}"' if e.table_talk else "")
                        for e in events[-10:]
                    ) or "  (first turn of the party!)"
                    prompt = (
                        f"Party roster (turn order):\n{roster_str}\n\n"
                        f"Rules: {n} players, max {rules.max_steals} steals per gift (3rd steal freezes it forever), "
                        f"no gift can be stolen twice in the same round, game ends when the last gift is unwrapped.\n"
                        f"It is Round {round_num + 1}/{n}. It is YOUR turn, {persona.name} (Seat {current_seat + 1}"
                        f"{', your gift was just stolen!' if chain_len > 0 else ''}).\n\n"
                        f"Opened gifts on the table:\n{opened_desc}\n\n"
                        f"{wrapped_section}\n\n"
                        f"Recent party history:\n{recent_log}\n\n"
                        f"Legal stealable gift_ids: {effective_stealable}\n"
                        'Return JSON: {"action": "open" | "steal", "gift_id": <int or null>, "table_talk": "<1 natural spoken sentence>", "private_thought": "<1-2 honest private sentences>"}'
                    )

                resp = await call_llm_json(
                    client, prompt, system, model=model, effort=effort, sem=sem, usage=usage
                )
                action = str(resp.get("action", "open")).strip().lower()
                raw_gid = resp.get("gift_id")
                chosen_id = int(raw_gid) if raw_gid is not None else None
                talk = str(resp.get("table_talk", "")).strip()
                thought = str(resp.get("private_thought", "")).strip()

            # Strict Python rule enforcement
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
                if mode == "llm_party_cues" and chosen_id in unopened_ids:
                    open_id = chosen_id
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
    assert sorted(final_gift_by_seat) == list(range(n))
    return GameResult(
        final_gift_by_seat=final_gift_by_seat,
        steals_by_gift=[g.steals for g in gifts],
        events=events,
    )
