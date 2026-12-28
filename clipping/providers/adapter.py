"""The provider adapter contract used by the shared orchestrator.

Adapters own transport and model-specific details. They must expose
capabilities, token estimation, completion, usage extraction and normalized
errors. Reasoning is kept separate from the final text and is never logged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from .base import (
    ContextOverflowError, DailyQuotaExceededError, InvalidOutputError, ProviderConfigError,
    ProviderError, ProviderUnavailableError, QuotaExceededError, RequestTooLargeError,
)
from .capabilities import Capabilities
from .quota import (
    CONFIG_ERROR, CONTEXT_OVERFLOW, QUOTA_DAILY, QUOTA_TEMPORARY, REQUEST_TOO_LARGE,
    UNAVAILABLE, classify_error, error_headers, first_headers, headers_dict, inspect_error,
    retry_after_seconds,
)


_FINAL_MARKER = re.compile(r"^.*?</think>\s*", re.DOTALL)


@dataclass(frozen=True)
class Completion:
    text: str
    reasoning: str | None = None
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    headers: dict = field(default_factory=dict)

    def as_meta(self) -> dict:
        # Never include hidden reasoning in diagnostics.
        return {
            "finish_reason": self.finish_reason,
            "usage": dict(self.usage),
            "reasoning_present": bool(self.reasoning),
        }


def split_reasoning(content) -> tuple[str, str | None]:
    """Separate a leaked ``…`` block from the final answer text."""
    text = str(content or "")
    if "</think>" in text:
        match = _FINAL_MARKER.match(text)
        if match:
            return text[match.end():].strip(), text[:match.end()].strip()
        return "", text.strip()
    return text.strip(), None


def usage_dict(usage) -> dict:
    """Normalize provider usage objects to canonical token fields."""
    if usage is None:
        return {}

    def read(names):
        for name in names:
            if isinstance(usage, dict):
                if name in usage and usage[name] is not None:
                    value = usage[name]
                    break
            else:
                value = getattr(usage, name, None)
                if value is not None:
                    break
        else:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return value

    prompt = read(("prompt_tokens", "prompt_token_count", "input_tokens"))
    completion = read(("completion_tokens", "candidates_token_count", "output_tokens"))
    thoughts = read(("thoughts_token_count",))
    total = read(("total_tokens", "total_token_count"))
    result = {}
    if prompt is not None:
        result["prompt_tokens"] = prompt
    if completion is not None:
        result["completion_tokens"] = completion
    if isinstance(thoughts, int):
        result["reasoning_tokens"] = thoughts
    if total is not None:
        result["total_tokens"] = total
    elif isinstance(prompt, int) and isinstance(completion, int):
        result["total_tokens"] = prompt + completion + result.get("reasoning_tokens", 0)
    return result


def response_headers(response) -> dict:
    """Collect plain response headers from SDK response wrappers."""
    hidden = getattr(response, "_hidden_params", None)
    candidates = [
        getattr(response, "headers", None),
        getattr(getattr(response, "sdk_http_response", None), "headers", None),
        getattr(getattr(response, "http_response", None), "headers", None),
    ]
    if isinstance(hidden, dict):
        for key in ("headers", "response_headers", "additional_headers"):
            candidates.append(hidden.get(key))
        for key in ("original_response", "response", "http_response"):
            candidates.append(getattr(hidden.get(key), "headers", None))
    return first_headers(*candidates)


def normalize_transport_error(exc: Exception, *, provider: str,
                              config_hint: str = "", transport_hint: str = "") -> ProviderError:
    """Classify raw SDK/transport failures from underlying evidence, safely."""
    if isinstance(exc, ProviderError):
        return exc
    info = inspect_error(exc)
    kind = classify_error(exc)
    status = info.get("status")
    code = info.get("code") or None
    if code:
        cleaned = re.sub(r"[^a-z0-9_.:/-]+", "_", str(code)).strip("_")[:80]
        code = cleaned or None
    headers = error_headers(exc)
    retry_after = retry_after_seconds(exc)
    kwargs = {}
    if status is not None:
        kwargs["status_code"] = status
    if code:
        kwargs["code"] = code
    if headers:
        kwargs["headers"] = headers
    if retry_after is not None:
        kwargs["retry_after"] = retry_after

    suffix = f" (HTTP {status})" if status else ""
    if kind == REQUEST_TOO_LARGE:
        return RequestTooLargeError(
            f"{provider} request too large{suffix}. Split the input or reduce output.", **kwargs,
        )
    if kind == CONTEXT_OVERFLOW:
        return ContextOverflowError(
            f"{provider} context window exceeded{suffix}. Split the input.", **kwargs,
        )
    if kind == QUOTA_DAILY:
        return DailyQuotaExceededError(
            f"{provider} daily quota exhausted{suffix}. Resume later.", **kwargs,
        )
    if kind == QUOTA_TEMPORARY:
        return QuotaExceededError(
            f"{provider} temporary rate/quota limit{suffix}.", **kwargs,
        )
    if kind == CONFIG_ERROR:
        hint = f" {config_hint}" if config_hint else ""
        return ProviderConfigError(
            f"{provider} configuration rejected{suffix}.{hint}".strip(), **kwargs,
        )
    if kind == UNAVAILABLE:
        hint = f" {transport_hint}" if transport_hint else ""
        return ProviderUnavailableError(
            f"{provider} temporary failure{suffix}.{hint}".strip(), retryable=True, **kwargs,
        )
    return ProviderUnavailableError(
        f"{provider} request failed: {type(exc).__name__}{suffix}.", **kwargs,
    )


def normalize_finish_reason(reason) -> str | None:
    if reason is None:
        return None
    name = getattr(reason, "name", None) or str(reason)
    name = str(name).rsplit(".", 1)[-1].strip().lower()
    return {
        "stop": "stop", "end_turn": "stop", "length": "length", "max_tokens": "length",
        "content_filter": "content_filter", "safety": "content_filter",
        "recitation": "content_filter", "blocklist": "content_filter",
        "prohibited_content": "content_filter", "tool_calls": "tool_calls",
    }.get(name, name)


def _local_prompt(prompt):
    # Only change the template, never replace strings inside user transcripts.
    instruction, separator, transcript = prompt.partition("\nTranskrip:\n")
    instruction = instruction.replace(
        "Output HARUS berupa JSON array valid.",
        'Output HARUS berupa objek JSON valid dengan satu field "clips" berupa array.',
    )
    instruction = instruction.replace(
        "STRUKTUR JSON WAJIB (Ikuti nama field ini secara kaku):\n[",
        'STRUKTUR JSON WAJIB (Ikuti nama field ini secara kaku):\n{"clips": [',
        1,
    )
    if 'kaku):\n{"clips": [' in instruction:
        # The fixed template finishes with its example array before Transkrip.
        position = instruction.rfind("]")
        instruction = instruction[:position + 1] + "}" + instruction[position + 1:]
    return instruction + separator + transcript


class ProviderAdapter:
    """Minimal contract; subclasses implement transport-specific pieces."""

    name = "adapter"
    request_timeout = None

    def capabilities(self) -> Capabilities:
        raise NotImplementedError

    def count_tokens(self, messages, schema=None):
        """Exact token count when the provider supports it, else ``None``."""
        return None

    def count_request_tokens(self, messages, schema=None):
        """Exact count for the complete request when available."""
        return None

    def complete(self, messages, *, max_tokens, temperature, top_p, schema=None) -> Completion:
        raise NotImplementedError

    def normalize_error(self, exc: Exception) -> ProviderError:
        if isinstance(exc, ProviderError):
            return exc
        return ProviderUnavailableError(
            f"Provider {self.name} gagal tanpa detail yang aman: {type(exc).__name__}."
        )

    def require_finish(self, completion: Completion) -> None:
        if completion.finish_reason == "length":
            # Repeating the same bounded request cannot fix truncation; the
            # caller may raise the budget boundedly or split/replan the work.
            raise ContextOverflowError(
                f"Output {self.name} terpotong pada batas token. "
                "Kurangi jumlah klip atau naikkan anggaran output.",
                code="output_truncated",
            )
        if completion.finish_reason not in {None, "stop"}:
            raise InvalidOutputError(
                f"Output {self.name} tidak selesai normal ({completion.finish_reason})."
            )
