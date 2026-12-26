"""Measure complete AI requests and resolve the limits that apply to them.

Every stage budgets the whole serialized request: system prompt, instructions,
transcript, response schema, message formatting, reasoning/output reservation
and a safety margin. Unknown limits stay unknown; they are never replaced by an
invented number. ``math.inf`` means the provider reported no limit.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math

from .base import ProviderConfigError
from .capabilities import UNLIMITED


# Conservative for mixed-language text dense with timestamps and punctuation.
DEFAULT_CHARS_PER_TOKEN = 3.0
MIN_SAFETY_MARGIN = 64
MESSAGE_OVERHEAD_TOKENS = 4


def _known(value):
    return value is not None and value != UNLIMITED


def estimate_tokens(text, *, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Conservative token estimate used when no native tokenizer is available."""
    text = str(text or "")
    if not text:
        return 0
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be positive")
    return max(1, math.ceil(len(text) / chars_per_token))


def _count(text: str, tokenizer) -> int:
    if tokenizer is None:
        return estimate_tokens(text)
    counter = getattr(tokenizer, "count_tokens", tokenizer)
    return int(counter(text))


def message_tokens(messages, tokenizer=None) -> int:
    total = 0
    for message in messages:
        total += MESSAGE_OVERHEAD_TOKENS
        total += _count(str(message.get("content", "")), tokenizer)
        total += _count(str(message.get("role", "")), tokenizer)
    return total


def schema_tokens(schema, tokenizer=None) -> int:
    if schema is None:
        return 0
    serialized = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    return _count(serialized, tokenizer)


def request_bytes(messages, schema=None) -> int:
    payload = {"messages": messages}
    if schema is not None:
        payload["schema"] = schema
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


@dataclass(frozen=True)
class RequestMeasurement:
    prompt_tokens: int
    schema_tokens: int
    output_tokens: int
    reasoning_tokens: int
    safety_margin: int
    total: int
    serialized_bytes: int

    def as_meta(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "schema_tokens": self.schema_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "safety_margin": self.safety_margin,
            "total_tokens": self.total,
            "serialized_bytes": self.serialized_bytes,
        }


def dynamic_safety_margin(total: int, configured: int | None = None) -> int:
    """Use the operator margin when it is larger than the dynamic floor."""
    floor = max(MIN_SAFETY_MARGIN, math.ceil(total * 0.02))
    if configured is None:
        return floor
    return max(int(configured), floor)


def measure_request(
    messages,
    *,
    schema=None,
    max_output_tokens: int,
    reasoning_reserve: int = 0,
    safety_margin: int | None = None,
    tokenizer=None,
) -> RequestMeasurement:
    if (isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int)
            or max_output_tokens <= 0):
        raise ProviderConfigError("AI_MAX_OUTPUT_TOKENS harus integer positif.")
    prompt = message_tokens(messages, tokenizer)
    structured = schema_tokens(schema, tokenizer)
    reasoning = max(int(reasoning_reserve or 0), 0)
    base = prompt + structured + max_output_tokens + reasoning
    margin = dynamic_safety_margin(base, safety_margin)
    return RequestMeasurement(
        prompt_tokens=prompt,
        schema_tokens=structured,
        output_tokens=max_output_tokens,
        reasoning_tokens=reasoning,
        safety_margin=margin,
        total=base + margin,
        serialized_bytes=request_bytes(messages, schema),
    )


@dataclass(frozen=True)
class BudgetLimits:
    context_window: int | float | None = None
    request_budget: int | None = None
    single_request_quota: int | float | None = None
    max_output_tokens: int = 2048
    byte_limit: int | float | None = None

    @property
    def token_bound(self):
        """``min`` of the known bounds; ``None`` when every bound is unknown."""
        candidates = [
            value for value in (
                self.context_window, self.request_budget, self.single_request_quota,
            ) if _known(value)
        ]
        if not candidates:
            return None
        return int(min(candidates))

    def as_meta(self) -> dict:
        def limit(value):
            if value is None:
                return None
            return "unlimited" if value == UNLIMITED else value

        return {
            "context_window": limit(self.context_window),
            "request_budget": self.request_budget,
            "single_request_quota": limit(self.single_request_quota),
            "max_output_tokens": self.max_output_tokens,
            "byte_limit": limit(self.byte_limit),
            "planning_bound": self.token_bound,
        }


def resolve_limits(
    capabilities=None,
    *,
    request_budget: int | None = None,
    max_output_tokens: int | None = None,
) -> BudgetLimits:
    context = getattr(capabilities, "context_window", None)
    tpm = getattr(capabilities, "tpm", None)
    byte_limit = getattr(capabilities, "request_byte_limit", None)
    model_output = getattr(capabilities, "max_output_tokens", None)
    if not _known(model_output):
        model_output = None
    requested_output = max_output_tokens
    if requested_output is None:
        requested_output = model_output if model_output is not None else 2048
    elif model_output is not None:
        requested_output = min(int(requested_output), int(model_output))
    if request_budget is not None:
        if isinstance(request_budget, bool) or not isinstance(request_budget, int) or request_budget <= 0:
            raise ProviderConfigError("AI_REQUEST_BUDGET harus integer positif.")
    if requested_output <= 0:
        raise ProviderConfigError("AI_MAX_OUTPUT_TOKENS harus integer positif.")
    return BudgetLimits(
        context_window=context,
        request_budget=request_budget,
        single_request_quota=tpm,
        max_output_tokens=int(requested_output),
        byte_limit=byte_limit,
    )


def fits(measurement: RequestMeasurement, limits: BudgetLimits) -> bool:
    bound = limits.token_bound
    if bound is not None and measurement.total > bound:
        return False
    if _known(limits.byte_limit) and measurement.serialized_bytes > limits.byte_limit:
        return False
    return True


def explain(measurement: RequestMeasurement, limits: BudgetLimits) -> str:
    bound = limits.token_bound
    parts = [
        f"prompt {measurement.prompt_tokens}",
        f"schema {measurement.schema_tokens}",
        f"output {measurement.output_tokens}",
        f"reasoning {measurement.reasoning_tokens}",
        f"margin {measurement.safety_margin}",
        f"total {measurement.total}",
    ]
    if bound is not None:
        parts.append(f"batas {bound}")
    if _known(limits.byte_limit):
        parts.append(f"byte {measurement.serialized_bytes}/{limits.byte_limit}")
    return ", ".join(parts)


def require_fit(measurement: RequestMeasurement, limits: BudgetLimits, *, stage: str) -> None:
    """Raise a configuration error when one complete request cannot fit."""
    if fits(measurement, limits):
        return
    bound = limits.token_bound
    if bound is not None and measurement.total > bound:
        if measurement.prompt_tokens + measurement.schema_tokens >= bound:
            raise ProviderConfigError(
                f"Prompt dan schema saja tidak muat pada batas konteks/anggaran AI ({stage}): "
                f"{explain(measurement, limits)}. Perpendek instruksi, schema, atau naikkan batas."
            )
        raise ProviderConfigError(
            f"Request AI tidak muat ({stage}): {explain(measurement, limits)}. "
            "Kurangi output atau panjang transkrip per bagian."
        )
    raise ProviderConfigError(
        f"Request AI melebihi batas byte provider ({stage}): {explain(measurement, limits)}."
    )
