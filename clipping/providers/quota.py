"""Provider-neutral quota accounting, retry delays and failure classification.

TPM is not the context window: this module tracks rolling request/token quotas
across windows, retries and multiple videos. Local counters cannot guarantee
remaining account-wide quota when other clients share the account.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import random
import threading
import time

from .base import (
    ContextOverflowError, DailyQuotaExceededError, InvalidOutputError,
    ProviderConfigError, ProviderUnavailableError,
    QuotaExceededError, RequestTooLargeError,
)
from .capabilities import UNLIMITED


MINUTE_SECONDS = 60.0
DAY_SECONDS = 86400.0


def _known(value):
    return value is not None and value != UNLIMITED


@dataclass
class _RollingWindow:
    limit: float | None
    seconds: float
    events: deque = field(default_factory=deque)

    def _prune(self, now: float) -> None:
        while self.events and self.events[0][0] <= now - self.seconds:
            self.events.popleft()

    def used(self, now: float) -> float:
        self._prune(now)
        return sum(amount for _, amount in self.events)

    def wait_time(self, now: float, amount: float) -> float:
        """Seconds until ``amount`` fits; 0 when it fits now."""
        if not _known(self.limit):
            return 0.0
        if amount > self.limit:
            raise ProviderConfigError(
                "Satu request melebihi kuota provider. "
                "Kurangi anggaran request atau naikkan batas kuota yang terverifikasi."
            )
        self._prune(now)
        excess = sum(entry[1] for entry in self.events) + amount - self.limit
        if excess <= 0:
            return 0.0
        wait = 0.0
        for at, value in self.events:
            wait = max(wait, at + self.seconds - now)
            excess -= value
            if excess <= 0:
                break
        return max(wait, 0.0)

    def add(self, now: float, amount: float) -> None:
        if amount:
            self.events.append((now, amount))

    def reconcile(self, now: float, reserved: float, actual: float) -> None:
        if reserved == actual or not self.events:
            return
        for index in range(len(self.events) - 1, -1, -1):
            at, value = self.events[index]
            if value == reserved:
                self.events[index] = (at, max(actual, 0.0))
                return


class QuotaScheduler:
    """Sequential, thread-safe rolling-window reservations.

    ``sleep`` is injectable so offline tests never wait. A reservation that
    would need the daily window to reset raises a resumable daily-quota error
    instead of blocking forever.
    """

    def __init__(self, *, tpm=None, rpm=None, tpd=None, rpd=None,
                 clock=time.monotonic, sleep=time.sleep, jitter=None,
                 max_single_wait: float = 300.0):
        self._clock = clock
        self._sleep = sleep
        self._jitter = jitter if jitter is not None else random.random
        self._lock = threading.Lock()
        self._tokens_minute = _RollingWindow(tpm, MINUTE_SECONDS)
        self._requests_minute = _RollingWindow(rpm, MINUTE_SECONDS)
        self._tokens_day = _RollingWindow(tpd, DAY_SECONDS)
        self._requests_day = _RollingWindow(rpd, DAY_SECONDS)
        self._max_single_wait = max_single_wait
        self._retry_after_until = 0.0
        self.waited_seconds = 0.0
        self.reservations = 0
        self.reconciled_tokens = 0

    @classmethod
    def from_capabilities(cls, capabilities, **kwargs):
        return cls(
            tpm=getattr(capabilities, "tpm", None),
            rpm=getattr(capabilities, "rpm", None),
            tpd=getattr(capabilities, "tpd", None),
            rpd=getattr(capabilities, "rpd", None),
            **kwargs,
        )

    def note_retry_after(self, seconds) -> None:
        try:
            seconds = float(seconds)
        except (TypeError, ValueError):
            return
        if seconds > 0:
            with self._lock:
                self._retry_after_until = max(self._retry_after_until, self._clock() + seconds)

    def note_headers(self, headers) -> None:
        """Apply Retry-After or exhausted reset headers from a provider response."""
        delay = _reset_delay(headers)
        if delay is not None:
            self.note_retry_after(delay)

    def _wait_needed(self, now: float, tokens: float, requests: int) -> float:
        return max(
            self._retry_after_until - now,
            self._tokens_minute.wait_time(now, tokens),
            self._requests_minute.wait_time(now, requests),
            self._tokens_day.wait_time(now, tokens),
            self._requests_day.wait_time(now, requests),
            0.0,
        )

    def acquire(self, tokens: float = 0, *, requests: int = 1, deadline: float | None = None) -> None:
        """Reserve quota, sleeping for a reset when bounded and safe."""
        tokens = max(float(tokens), 0.0)
        while True:
            with self._lock:
                now = self._clock()
                wait = self._wait_needed(now, tokens, requests)
                if wait <= 0:
                    for window, amount in (
                        (self._tokens_minute, tokens), (self._requests_minute, requests),
                        (self._tokens_day, tokens), (self._requests_day, requests),
                    ):
                        window.add(now, amount)
                    self.reservations += 1
                    return
                day_wait = max(
                    self._tokens_day.wait_time(now, tokens),
                    self._requests_day.wait_time(now, requests),
                )
                if day_wait > 0:
                    raise DailyQuotaExceededError(
                        "Kuota harian AI provider habis. Progres disimpan; jalankan ulang dengan --ai-resume.",
                        retry_after=day_wait,
                    )
                if deadline is not None and now + wait >= deadline:
                    raise ProviderUnavailableError("Waktu reset kuota melebihi batas waktu job AI.")
                if wait > self._max_single_wait:
                    raise QuotaExceededError(
                        "Kuota AI provider perlu menunggu lebih lama dari batas aman. Coba lagi nanti.",
                        retry_after=wait,
                    )
            self.waited_seconds += wait
            self._sleep(wait)

    def reconcile(self, reserved_tokens: float, actual_tokens) -> None:
        """Replace an estimate with reported usage; never shrink to negative."""
        if actual_tokens is None:
            return
        actual = max(float(actual_tokens), 0.0)
        with self._lock:
            now = self._clock()
            self._tokens_minute.reconcile(now, float(reserved_tokens), actual)
            self._tokens_day.reconcile(now, float(reserved_tokens), actual)
            self.reconciled_tokens += 1


def retry_delay(attempt: int, *, retry_after=None, base: float = 1.0,
                cap: float = 60.0, jitter=None) -> float:
    """Bounded exponential backoff with jitter, honoring Retry-After."""
    attempt = max(int(attempt), 0)
    delay = min(cap, base * (2 ** attempt))
    if retry_after is not None:
        try:
            delay = max(delay, float(retry_after))
        except (TypeError, ValueError):
            pass
    source = jitter if jitter is not None else random.random
    return delay + source() * min(delay * 0.25, 5.0)


# Normalized outcomes; the underlying status/code wins over the SDK class.
CONTEXT_OVERFLOW = "context_overflow"
REQUEST_TOO_LARGE = "request_too_large"
QUOTA_TEMPORARY = "quota_temporary"
QUOTA_DAILY = "quota_daily"
CONFIG_ERROR = "config_error"
UNAVAILABLE = "unavailable"
INVALID_OUTPUT = "invalid_output"
UNKNOWN = "unknown"

_DAILY_HINTS = (
    "per day", "daily", "requests per day", "tokens per day", "rpd", "tpd",
    "day limit", "quota exhausted for today",
)
_OVERFLOW_HINTS = (
    "context length", "context_length", "context window", "maximum context",
    "too many tokens", "input is too long", "prompt is too long",
)
_TOO_LARGE_HINTS = (
    "request too large", "request_too_large", "payload too large", "request entity too large",
)
# Temporary token quota windows are rate limits, not payload/context limits.


def _json_body(value):
    """Best-effort parse of an SDK body string; never keeps or logs it."""
    if isinstance(value, dict):
        return value
    if isinstance(value, (bytes, bytearray)):
        try:
            value = bytes(value).decode("utf-8", errors="replace")
        except Exception:
            return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or text[0] not in "[{":
        return None
    try:
        parsed = json.loads(text)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, (dict, list)) else None


def _status_number(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if 100 <= value <= 599 else None
    if isinstance(value, float):
        return int(value) if value.is_integer() and 100 <= value <= 599 else None
    text = str(value).strip()
    if text.isdigit():
        number = int(text)
        return number if 100 <= number <= 599 else None
    return None


def _body_details(value) -> list[str]:
    parsed = _json_body(value)
    details: list[str] = []

    def collect(node, depth=0):
        if depth > 4 or len(details) >= 8:
            return
        if isinstance(node, list):
            for item in node[:4]:
                collect(item, depth + 1)
            return
        if not isinstance(node, dict):
            return
        for key in ("message", "detail", "description", "reason"):
            item = node.get(key)
            if isinstance(item, (str, int, float)) and not isinstance(item, bool):
                text = str(item).strip()
                if text:
                    details.append(text)
        error = node.get("error")
        if isinstance(error, (dict, list)):
            collect(error, depth + 1)

    collect(parsed)
    return details


def _underlying(exc) -> dict:
    """Read status/code/details from wrappers before trusting the SDK class."""
    status = _status_number(getattr(exc, "status_code", None))
    code_value = getattr(exc, "code", None)
    status = status or _status_number(code_value)
    if status is None:
        status = _status_number(getattr(exc, "status", None))
    details: list[str] = []
    code = ""
    body = getattr(exc, "body", None)
    for candidate in (body, getattr(exc, "response_body", None)):
        parsed = _json_body(candidate)
        if parsed is None:
            if isinstance(candidate, str) and candidate.strip():
                details.append(candidate.strip()[:1000])
            continue
        stack = [parsed]
        while stack and len(details) < 8:
            node = stack.pop()
            if isinstance(node, list):
                stack.extend(item for item in node[:8] if isinstance(item, (dict, list)))
                continue
            if not isinstance(node, dict):
                continue
            error = node.get("error") if isinstance(node.get("error"), (dict, list)) else node
            if isinstance(error, list):
                stack.extend(item for item in error[:8] if isinstance(item, (dict, list)))
                continue
            if not isinstance(error, dict):
                continue
            status = status or _status_number(error.get("status")) or _status_number(error.get("code"))
            for key in ("code", "type"):
                value = error.get(key)
                if value is not None and not isinstance(value, (dict, list, bool)):
                    text = str(value).strip()
                    if text and not text.isdigit():
                        code = code or text
            details.extend(_body_details(error))
            nested = error.get("error")
            if isinstance(nested, (dict, list)):
                stack.append(nested)
            break
    response = getattr(exc, "response", None)
    if status is None:
        status = _status_number(getattr(response, "status_code", None))
        if status is None:
            status = _status_number(getattr(response, "status", None))
    sdk_response = getattr(exc, "sdk_http_response", None)
    if status is None:
        status = _status_number(getattr(sdk_response, "status_code", None))
    if not code and code_value is not None and not isinstance(code_value, bool):
        text = str(code_value).strip()
        if text and not text.isdigit():
            code = text
    for value in (code, getattr(exc, "message", None), str(exc)):
        if value:
            details.append(str(value))
    text = " ".join(details).lower()
    return {"status": status, "code": code.lower(), "detail": text[:6000]}


def _kind_from_details(status, code: str, detail: str) -> str | None:
    """Status, error code and message beat the SDK exception class."""
    if (status == 413 or "request_too_large" in code or "payload_too_large" in code
            or any(h in detail for h in _TOO_LARGE_HINTS)):
        return REQUEST_TOO_LARGE
    if status == 429 or "resource_exhausted" in code or "rate_limit" in code:
        if (any(hint in detail for hint in _DAILY_HINTS)
                or "daily" in code or "insufficient_quota" in code
                or "insufficient_quota" in detail):
            return QUOTA_DAILY
        return QUOTA_TEMPORARY
    if status == 400:
        if any(h in detail for h in _OVERFLOW_HINTS) or "context" in code:
            return CONTEXT_OVERFLOW
        return CONFIG_ERROR
    if "context" in code and status in {None, 422}:
        return CONTEXT_OVERFLOW
    if status in {401, 403, 404}:
        return CONFIG_ERROR
    if status is not None and status >= 500:
        return UNAVAILABLE
    return None


def classify_details(status=None, code="", detail="") -> str | None:
    """Classify raw HTTP status/error-code/detail when no exception exists."""
    try:
        numeric = int(status) if status is not None else None
    except (TypeError, ValueError):
        numeric = None
    return _kind_from_details(numeric, str(code or "").lower(), str(detail or "").lower())


def inspect_error(exc) -> dict:
    """Safe structured view of an SDK/provider exception for normalization."""
    return _underlying(exc)


def classify_error(exc) -> str:
    """Classify a provider failure by its underlying status and code first."""
    if isinstance(exc, RequestTooLargeError):
        return REQUEST_TOO_LARGE
    if isinstance(exc, DailyQuotaExceededError):
        return QUOTA_DAILY
    if isinstance(exc, QuotaExceededError):
        return QUOTA_TEMPORARY
    if isinstance(exc, ContextOverflowError):
        return CONTEXT_OVERFLOW
    if isinstance(exc, InvalidOutputError):
        return INVALID_OUTPUT
    info = _underlying(exc)
    status, code, detail = info["status"], info["code"], info["detail"]
    # Underlying status/code beats any generic SDK or normalized class that
    # still carries HTTP 413/429/400 evidence (even ProviderConfigError).
    kind = _kind_from_details(status, code, detail)
    if kind is not None:
        return kind
    if isinstance(exc, ProviderConfigError):
        return CONFIG_ERROR
    if isinstance(exc, ProviderUnavailableError):
        return UNAVAILABLE
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return UNAVAILABLE
    name = type(exc).__name__.lower()
    if "timeout" in name or "connection" in name:
        return UNAVAILABLE
    if "ratelimit" in name or "rate_limit" in name or "resourceexhausted" in name or "resource_exhausted" in name:
        return QUOTA_DAILY if "daily" in name else QUOTA_TEMPORARY
    if "requesttoolarge" in name or "payloadtoolarge" in name or "request_too_large" in name:
        return REQUEST_TOO_LARGE
    if "contextoverflow" in name or "context_overflow" in name:
        return CONTEXT_OVERFLOW
    if any(h in detail for h in _OVERFLOW_HINTS):
        return CONTEXT_OVERFLOW
    return UNKNOWN


RECOVERY = {
    CONTEXT_OVERFLOW: "split",
    REQUEST_TOO_LARGE: "split",
    QUOTA_TEMPORARY: "backoff",
    QUOTA_DAILY: "checkpoint",
    CONFIG_ERROR: "fail",
    UNAVAILABLE: "retry",
    INVALID_OUTPUT: "repair",
    UNKNOWN: "fail",
}


def recovery_action(exc) -> str:
    return RECOVERY.get(classify_error(exc), "fail")


def _retry_after_value(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return max(float(text.rstrip("s")), 0.0)
    except ValueError:
        pass
    # Retry-After may be an HTTP-date.
    try:
        from email.utils import parsedate_to_datetime
        from datetime import datetime, timezone
        moment = parsedate_to_datetime(text)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return max((moment - datetime.now(timezone.utc)).total_seconds(), 0.0)
    except (TypeError, ValueError, OverflowError):
        pass
    # Reset headers from some providers use compact durations (e.g. 6m0s, 850ms).
    import re

    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?(?:(\d+)ms)?", text)
    if match and any(match.groups()):
        hours, minutes, seconds, millis = match.groups()
        return (int(hours or 0) * 3600 + int(minutes or 0) * 60
                + float(seconds or 0) + int(millis or 0) / 1000)
    return None


def headers_dict(value) -> dict:
    """Return a plain string-header mapping from dicts or SDK header objects."""
    if value is None:
        return {}
    if isinstance(value, dict):
        items = value.items()
    elif hasattr(value, "items"):
        try:
            items = value.items()
        except Exception:
            return {}
    else:
        return {}
    try:
        return {
            str(name): str(item)
            for name, item in items
            if name is not None and item is not None
        }
    except (TypeError, ValueError):
        return {}


def first_headers(*values) -> dict:
    for value in values:
        headers = headers_dict(value)
        if headers:
            return headers
    return {}


def error_headers(exc) -> dict:
    """Collect response headers from SDK errors without keeping response bodies."""
    response = getattr(exc, "response", None)
    sdk = getattr(exc, "sdk_http_response", None)
    return first_headers(
        getattr(exc, "headers", None),
        getattr(response, "headers", None),
        getattr(sdk, "headers", None),
    )


def _header_items(headers):
    return list(headers_dict(headers).items())


def _zero_remaining(value) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    if text in {"0", "0.0"}:
        return True
    try:
        return float(text) == 0.0
    except (TypeError, ValueError):
        return False


def _reset_delay(headers, now: float | None = None) -> float | None:
    """Read retry/reset headers; only honor reset when remaining is zero."""
    normalized = {str(name).lower(): value for name, value in _header_items(headers)}
    retry_after = _retry_after_value(normalized.get("retry-after"))
    if retry_after is not None:
        return retry_after
    delays = []
    for suffix in ("requests", "tokens"):
        remaining = normalized.get(f"x-ratelimit-remaining-{suffix}")
        if not _zero_remaining(remaining):
            continue
        for name in (f"x-ratelimit-reset-{suffix}", f"ratelimit-reset-{suffix}"):
            parsed = _retry_after_value(normalized.get(name))
            if parsed is not None:
                delays.append(parsed)
    return max(delays) if delays else None


def retry_after_seconds(exc) -> float | None:
    retry_after = _retry_after_value(getattr(exc, "retry_after", None))
    if retry_after is not None:
        return retry_after
    response = getattr(exc, "response", None)
    sdk_response = getattr(exc, "sdk_http_response", None)
    headers = first_headers(
        getattr(exc, "headers", None),
        getattr(response, "headers", None),
        getattr(sdk_response, "headers", None),
    )
    normalized = {str(name).lower(): value for name, value in headers.items()}
    for name in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        parsed = _retry_after_value(normalized.get(name))
        if parsed is not None:
            return parsed
    return None
