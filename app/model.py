"""One small client for a chat model behind an OpenAI-compatible API.

Where the key and address come from (first match wins):
1. the Sim Hours sandbox: SIMHOURS_MODEL_OPENAI_BASE_URL + SIMHOURS_MODEL_API_KEY;
2. a Gemini key in .env (GEMINI_KEY / gemini_key), through Google's OpenAI-compatible endpoint;
3. OPENAI_API_KEY (+ optional OPENAI_BASE_URL).
The model name is HARNESS_MODEL (default depends on the provider).

The key is never logged or printed. Each call returns the parsed JSON and its token usage,
and adds the cost to a running total so ledger/RESULTS figures have a source.
Temperature is 0 so the same request gets the same decision (the consistency axis).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time

import httpx2 as httpx

log = logging.getLogger(__name__)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"

# USD per million tokens (input, output). Rough list prices; unknown models count as 0
# and are reported as "price unknown" rather than invented.
PRICES = {"openai/gpt-4o-mini": (0.15, 0.60), "openai/gpt-4.1-nano": (0.10, 0.40),
          "google/gemini-2.5-flash-lite": (0.10, 0.40), "gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60), "gpt-4.1-nano": (0.10, 0.40),
          "gemini-2.5-flash": (0.30, 2.50), "gemini-2.5-flash-lite": (0.10, 0.40),
          "gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60)}

TOTALS = {"calls": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}


class ModelError(RuntimeError):
    pass


_GATEWAY: dict | None = None


def use_gateway(gw) -> bool:
    """Sim Hours may send a model_gateway with the order (an OpenAI-compatible address + key,
    metered by Sim Hours so the cost axis can be reported). When it does, it wins over .env.
    The shape is read tolerantly; the key is never logged."""
    global _GATEWAY
    if not isinstance(gw, dict):
        return False
    base = gw.get("openai_base_url") or gw.get("base_url") or gw.get("url") or gw.get("endpoint")
    key = gw.get("api_key") or gw.get("key") or gw.get("token")
    if not (base and key):
        return False
    models = gw.get("models") or ([gw["model"]] if gw.get("model") else [])
    _GATEWAY = {"base": str(base), "key": str(key), "provider": "simhours-gateway",
                "model": os.environ.get("HARNESS_GATEWAY_MODEL") or (models[0] if models else "gpt-4o-mini"),
                "fallbacks": [m for m in models[1:3]]}
    log.info("model gateway from the order: %s, model %s", _GATEWAY["base"], _GATEWAY["model"])
    return True


def settings() -> dict | None:
    """(base_url, key, model, provider) or None when no model is configured."""
    if _GATEWAY and TOTALS.get("gateway_cost_usd", 0.0) < float(os.environ.get("HARNESS_GATEWAY_BUDGET_USD", "2.50")):
        return dict(_GATEWAY)      # past the budget (the free credit is ~$3): fall back to .env's model
    env = os.environ
    if env.get("SIMHOURS_MODEL_OPENAI_BASE_URL") and env.get("SIMHOURS_MODEL_API_KEY"):
        return {"base": env["SIMHOURS_MODEL_OPENAI_BASE_URL"], "key": env["SIMHOURS_MODEL_API_KEY"],
                "model": env.get("HARNESS_MODEL", "gpt-4o-mini"), "provider": "simhours"}
    paid_ok = TOTALS.get("gateway_cost_usd", 0.0) < float(env.get("HARNESS_GATEWAY_BUDGET_USD", "2.50"))
    if env.get("OPENROUTER_API_KEY") and paid_ok:          # the key the programme handed out for the Friday run
        return {"base": env.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1/"),
                "key": env["OPENROUTER_API_KEY"], "provider": "openrouter",
                "model": env.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")}
    if env.get("OPENAI_API_KEY") and paid_ok and env.get("HARNESS_PREFER_OPENAI", "1") == "1":
        return {"base": env.get("OPENAI_BASE_URL", "https://api.openai.com/v1/"), "key": env["OPENAI_API_KEY"],
                "model": env.get("OPENAI_MODEL", "gpt-4o-mini"), "provider": "openai"}
    gem = env.get("GEMINI_KEY") or env.get("gemini_key") or env.get("GEMINI_API_KEY")
    if gem:
        return {"base": GEMINI_BASE, "key": gem, "model": env.get("HARNESS_MODEL", "gemini-3.5-flash-lite"),
                "provider": "gemini"}
    if env.get("OPENAI_API_KEY"):
        return {"base": env.get("OPENAI_BASE_URL", "https://api.openai.com/v1/"), "key": env["OPENAI_API_KEY"],
                "model": env.get("HARNESS_MODEL", "gpt-4o-mini"), "provider": "openai"}
    return None


def available() -> bool:
    return settings() is not None


def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    m = re.search(r"\{.*\}", text, re.S)          # tolerate ```json fences or chatter
    if not m:
        raise ModelError("model answer had no JSON object")
    return json.loads(m.group(0))


def _chain(s: dict) -> list[str]:
    """The configured model first, then HARNESS_MODEL_FALLBACKS (comma list) for busy/failed calls."""
    if s.get("provider") == "openrouter" and os.environ.get("HARNESS_MODEL_FALLBACKS") is None:
        return [s["model"]] + [m for m in ("openai/gpt-4.1-nano", "google/gemini-2.5-flash-lite") if m != s["model"]]
    if s.get("provider") == "simhours-gateway":
        return [s["model"]] + [m for m in s.get("fallbacks", []) if m != s["model"]]
    extra = os.environ.get("HARNESS_MODEL_FALLBACKS")
    if extra is None and s["provider"] == "gemini":
        extra = "gemini-flash-lite-latest,gemini-3.1-flash-lite"
    return [s["model"]] + [m.strip() for m in (extra or "").split(",") if m.strip() and m.strip() != s["model"]]


async def _ask_chain(system: str, user: str, max_tokens: int = 1200, timeout_s: float = 12.0, start: int = 0) -> tuple[dict, dict]:
    """Send one chat turn, get back (parsed JSON object, usage dict).
    Busy (429/5xx), timeouts and unreadable answers: retry with backoff (1, 2 s), then the next
    model in the fallback chain. Only when every model fails does it raise ModelError."""
    s = settings()
    if s is None:
        raise ModelError("no model configured")
    url = s["base"].rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {s['key']}", "Content-Type": "application/json"}
    last = None
    for name in _chain(s)[start:] + _chain(s)[:start]:
        body = {"model": name, "temperature": 0, "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        for attempt, wait in enumerate((1, 2, None)):
            t0 = time.monotonic()
            try:
                async with httpx.AsyncClient(timeout=timeout_s) as client:
                    r = await client.post(url, headers=headers, json=body)
                if r.status_code >= 400:
                    last = f"{name}: HTTP {r.status_code}"
                    if r.status_code in (429, 500, 502, 503, 504) and wait:
                        await _sleep(wait)
                        continue
                    break                                   # 4xx other than 429: try the next model
                data = r.json()
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                u = {"model": name, "provider": s["provider"],
                     "input_tokens": int(usage.get("prompt_tokens") or 0),
                     "output_tokens": int(usage.get("completion_tokens") or 0),
                     "seconds": round(time.monotonic() - t0, 3), "fallback": name != s["model"]}
                price = PRICES.get(name) or PRICES.get(name.split("/")[-1])
                u["cost_usd"] = round((u["input_tokens"] * price[0] + u["output_tokens"] * price[1]) / 1e6, 6) \
                    if price else 0.0
                u["price_known"] = price is not None
                parsed = _parse_json(content)
                TOTALS["calls"] += 1
                TOTALS["input_tokens"] += u["input_tokens"]
                TOTALS["output_tokens"] += u["output_tokens"]
                TOTALS["cost_usd"] += u["cost_usd"]
                if s["provider"] in ("simhours-gateway", "openrouter", "openai"):
                    TOTALS["gateway_cost_usd"] = TOTALS.get("gateway_cost_usd", 0.0) + u["cost_usd"]
                if u["fallback"]:
                    TOTALS["fallbacks"] = TOTALS.get("fallbacks", 0) + 1
                    log.info("model fallback used: %s (%s)", name, last)
                return parsed, u
            except (httpx.HTTPError, KeyError, ValueError, ModelError) as exc:
                last = f"{name}: {type(exc).__name__}"
                if wait:
                    await _sleep(wait)
                    continue
    TOTALS["calls"] += 1
    TOTALS["failed"] += 1
    raise ModelError(f"model call failed ({last})")


HEDGE_AFTER_S = float(os.environ.get("HARNESS_MODEL_HEDGE_S", "4"))


async def ask_json(system: str, user: str, max_tokens: int = 1200, timeout_s: float = 12.0) -> tuple[dict, dict]:
    """Hedged call: ask the first model; if it has not answered within HEDGE_AFTER_S, ask the
    next model in the chain too, and take whichever answers first (the other is cancelled).
    Cuts the slow tail that made deliveries miss their deadline."""
    import asyncio
    s = settings()
    if s is None:
        raise ModelError("no model configured")
    first = asyncio.create_task(_ask_chain(system, user, max_tokens, timeout_s, 0))
    if len(_chain(s)) < 2:
        return await first
    done, _ = await asyncio.wait({first}, timeout=HEDGE_AFTER_S)
    if done and not first.exception():
        return first.result()
    second = asyncio.create_task(_ask_chain(system, user, max_tokens, timeout_s, 1))
    pending = {t for t in (first, second) if not t.done()} or {second}
    last_exc = None
    while pending:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            if not t.exception():
                for p in pending:
                    p.cancel()
                TOTALS["hedged"] = TOTALS.get("hedged", 0) + 1
                return t.result()
            last_exc = t.exception()
    raise last_exc or ModelError("model call failed")


async def _sleep(s: float) -> None:
    import asyncio
    await asyncio.sleep(s)
