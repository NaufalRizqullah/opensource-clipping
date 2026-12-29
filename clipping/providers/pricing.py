"""Whitelisted usage metadata and USD estimates. No prompts or network lookups."""

from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import re
import sys


MILLION = Decimal(1_000_000)
# Gemini API Standard, text only. https://aistudio.google.com/docs/pricing#gemini-3-flash-preview
_GEMINI = {"gemini-3-flash-preview": ("0.50", "3.00", "0.05")}


def field(obj, *keys):
    for key in keys:
        value = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
        if value is not None:
            return value
    return None


def identifier(value):
    """Model/provider labels only. Reject URLs, query strings and credential-like IDs."""
    if (isinstance(value, str) and re.fullmatch(r"[\w./:@+-]{1,256}", value)
            and not re.search(r"//|(?:^|/)(?:sk-|AIza|Bearer|ghp_)", value, re.I)):
        return value
    return None


def number(value):
    try:
        n = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if n.is_finite() and 0 <= n <= 10**15 and n.as_tuple().exponent >= -30:
        return n
    return None


def usd(value):
    if value is None:
        return None
    return format(value, "f") if value else "0"


def load_pricing():
    path = os.getenv("OSC_LLM_PRICING")
    if not path:
        return {}
    try:
        rates = json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_float=Decimal)
        if not isinstance(rates, dict):
            raise ValueError
        for key, row in rates.items():
            if not isinstance(row, dict) or ":" not in key:
                raise ValueError
            for name in ("input_per_million", "output_per_million", "cached_per_million"):
                if name == "cached_per_million" and name not in row:
                    continue
                if number(row.get(name)) is None:
                    raise ValueError
        return rates
    except (OSError, ValueError, RecursionError):
        print("[Usage] OSC_LLM_PRICING tidak valid. Tarif khusus dilewati.", file=sys.stderr)
        return {}


def _count(value):
    if type(value) is int and 0 <= value <= 10**15:
        return value
    return None


def _tokens(usage):
    inputs = _count(field(usage, "prompt_tokens", "input_tokens", "prompt_token_count"))
    outputs = _count(field(usage, "completion_tokens", "output_tokens", "candidates_token_count"))
    reported = _count(field(usage, "total_tokens", "total_token_count"))
    cached = _count(field(usage, "cached_tokens", "cached_content_token_count", "cache_read_input_tokens"))
    if cached is None:
        cached = _count(field(field(usage, "prompt_tokens_details", "input_tokens_details"), "cached_tokens"))
    thoughts = _count(field(usage, "thoughts_token_count"))
    reasoning = _count(field(usage, "reasoning_tokens"))
    if reasoning is None:
        reasoning = _count(field(field(usage, "completion_tokens_details", "output_tokens_details"),
                                 "reasoning_tokens"))
    # Native Gemini separates thoughts from candidate tokens. OpenAI-compatible
    # reasoning_tokens, in contrast, are a breakdown of completion_tokens.
    if thoughts is not None:
        reasoning = thoughts
        if outputs is not None and (reported is None or reported != (inputs or 0) + outputs):
            outputs += thoughts
    total = inputs + outputs if inputs is not None and outputs is not None else reported
    return dict(input_tokens=inputs, output_tokens=outputs, total_tokens=total,
                cached_tokens=cached, reasoning_tokens=reasoning)


def _rates(provider, requested, actual, custom):
    models = list(dict.fromkeys(m for m in (requested, actual) if m))
    for model in models:
        row = custom.get(f"{provider}:{model}")
        if row:
            return ("custom", model, number(row["input_per_million"]), number(row["output_per_million"]),
                    number(row.get("cached_per_million", row["input_per_million"])))
    if provider == "gemini":
        for model in models:
            if model in _GEMINI:
                return ("gemini_standard_text", model, *map(Decimal, _GEMINI[model]))
    if provider == "litellm":
        # Only consult the already loaded SDK. Never import LiteLLM on native paths.
        table = getattr(sys.modules.get("litellm"), "model_cost", {}) or {}
        for model in models:
            row = table.get(model) or {}
            inp = number(row.get("input_cost_per_token"))
            out = number(row.get("output_cost_per_token"))
            cache = number(row.get("cache_read_input_token_cost"))
            if inp is not None and out is not None:
                return ("litellm", model, inp * MILLION, out * MILLION,
                        (cache if cache is not None else inp) * MILLION)
    return ("unknown", None, None, None, None)


def response_usage(response, provider, requested, custom):
    usage = field(response, "usage", "usage_metadata")
    hidden = field(response, "_hidden_params")
    actual = identifier(field(response, "model", "model_version"))
    tokens = _tokens(usage)
    source, model, inp, out, cache = _rates(provider, requested, actual, custom)
    snapshot = dict(source=source, model=model, input_per_million=usd(inp),
                    output_per_million=usd(out), cached_per_million=usd(cache))
    input_cost = output_cost = cached_cost = estimate = None
    inputs, outputs = tokens["input_tokens"], tokens["output_tokens"]
    cached = tokens["cached_tokens"] or 0
    if inp is not None and inputs is not None and outputs is not None and cached <= inputs:
        input_cost = (inputs - cached) * inp / MILLION
        output_cost = outputs * out / MILLION
        cached_cost = cached * cache / MILLION
        estimate = input_cost + output_cost + cached_cost

    # The SDK may compute response_cost itself. Keep that distinct from an
    # explicit charge returned by the upstream provider.
    actual_cost = number(field(usage, "cost_usd"))
    if actual_cost is None:
        actual_cost = number(field(response, "cost_usd", "provider_cost_usd"))
    if actual_cost is None and field(usage, "currency") in (None, "USD"):
        actual_cost = number(field(usage, "cost"))
    sdk_cost = number(field(hidden, "response_cost")) if provider == "litellm" else None
    if actual_cost is not None:
        cost, kind, origin = actual_cost, "actual", "provider"
    elif source != "custom" and sdk_cost is not None and (sdk_cost > 0 or estimate == 0):
        cost, kind, origin = sdk_cost, "estimated", "litellm_response"
    elif source == "custom" and inp == out == cache == 0:
        cost, kind, origin = Decimal(0), "free", source
    elif estimate is not None:
        cost, kind, origin = estimate, "estimated", source
    else:
        cost, kind, origin = None, "unknown", "unknown"
    if cost == 0 and (actual_cost is not None or inp == out == cache == 0):
        kind = "free"
    if cost != estimate:
        # Do not present a calculated breakdown as an itemization of a different bill.
        input_cost = output_cost = cached_cost = None
    return dict(**tokens, actual_model=actual,
                routed_provider=identifier(field(hidden, "custom_llm_provider")),
                pricing_snapshot=snapshot, cost_type=kind, cost_source=origin,
                input_cost_usd=usd(input_cost), output_cost_usd=usd(output_cost),
                cached_cost_usd=usd(cached_cost), cost_usd=usd(cost))
