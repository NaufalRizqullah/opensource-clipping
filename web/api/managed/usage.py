"""Operational usage and hypothetical costs, separate from source-minute credits."""

from __future__ import annotations

import json
import math

from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool


RATE_KEYS = {"worker_second", "gpu_second", "input_1k", "output_1k", "storage_gib_day", "transfer_gib"}


def validate_rates(rates):
    if (not isinstance(rates, dict) or rates.keys() - RATE_KEYS
            or any(type(n) is not int or not 0 <= n <= 10**9 for n in rates.values())):
        raise ValueError("Expected non-negative integer sandbox rates")
    return dict(rates)


def token_counts(outputs):
    """Read only provider-reported usage, never prompts, logs or estimated budgets."""
    path = outputs / "ai_run_meta.json"
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("cache_hit") is True:
            return 0, 0
        usage = meta.get("usage")
        if isinstance(usage, dict):
            usage = [usage]
        if not isinstance(usage, list) or not usage:
            return None, None
        result = []
        for key in ("prompt_tokens", "completion_tokens"):
            counts = [call.get(key) for call in usage]
            if not all(type(value) is int and 0 <= value <= 10**12 for value in counts):
                return None, None
            result.append(sum(counts))
        return tuple(result)
    except (OSError, ValueError, AttributeError):
        return None, None


def attempt(outputs, elapsed, gpu_seconds):
    gpu_ms = None
    if (type(gpu_seconds) in (int, float) and 0 <= gpu_seconds < 10**9
            and math.isfinite(gpu_seconds)):
        gpu_ms = round(gpu_seconds * 1000)
    return (round(elapsed * 1000) if elapsed is not None else None, gpu_ms, *token_counts(outputs))


def report(db, job_id, now):
    row = db.execute("SELECT * FROM job_usage WHERE job_id=?", (job_id,)).fetchone()
    if not row:
        return None
    attempts = db.execute("SELECT * FROM attempt_usage WHERE job_id=?", (job_id,)).fetchall()
    events = db.execute("""SELECT event_id,kind,credits,created_at FROM credit_events
                           WHERE job_id=? ORDER BY rowid""", (job_id,)).fetchall()

    def total(key):
        if not attempts or any(a[key] is None for a in attempts):
            return None
        return sum(a[key] for a in attempts)

    source_ms = row["source_ms"]
    seconds = max(0, (row["removed_at"] or now) - row["stored_at"]) if row["stored_at"] else 0
    usage = {
        "source_ms": source_ms, "source_bytes": row["source_bytes"],
        "worker_ms": total("worker_ms"), "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"), "output_bytes": row["output_bytes"],
        "storage_byte_seconds": round(row["output_bytes"] * seconds),
        "transfer_bytes": row["transfer_bytes"],
    }
    gpu_ms = total("gpu_ms")
    if gpu_ms is not None:
        usage["gpu_ms"] = gpu_ms
    rates = json.loads(row["rates"])

    def cost(key, quantity, divisor):
        rate = rates.get(key)
        if rate == 0:
            return 0
        if rate is None or quantity is None:
            return None
        return round(rate * quantity / divisor, 9)

    components = {
        "worker": cost("worker_second", usage["worker_ms"], 1000),
        "gpu": cost("gpu_second", gpu_ms, 1000),
        "input": cost("input_1k", usage["input_tokens"], 1000),
        "output": cost("output_1k", usage["output_tokens"], 1000),
        "storage": cost("storage_gib_day", usage["storage_byte_seconds"], 86400 * 2**30),
        "transfer": cost("transfer_gib", row["transfer_bytes"], 2**30),
    }
    job_cost = None if None in components.values() else round(sum(components.values()), 9)
    per_minute = round(job_cost * 60000 / source_ms, 9) if job_cost is not None and source_ms else None
    return {"job_id": job_id, "channel": row["channel"], "usage": usage,
            "events": [dict(event) for event in events],
            "sandbox_cost": {"rates": rates, "components": components, "per_job": job_cost,
                             "per_source_minute": per_minute}}


class MeteredFile(FileResponse):
    """Count response body bytes after ASGI sends, including partial previews."""

    def __init__(self, *args, store, job_id, **kwargs):
        super().__init__(*args, **kwargs)
        self.store = store
        self.job_id = job_id

    async def __call__(self, scope, receive, send):
        sent = 0
        accepted = False

        async def count(message):
            nonlocal sent, accepted
            await send(message)
            if message["type"] == "http.response.start":
                accepted = message["status"] in (200, 206)
            elif accepted and message["type"] == "http.response.body":
                sent += len(message.get("body", b""))

        # Use streamed bodies instead of an opaque server-side sendfile.
        extensions = dict(scope.get("extensions", {}))
        extensions.pop("http.response.pathsend", None)
        try:
            await super().__call__({**scope, "extensions": extensions}, receive, count)
        finally:
            if sent:
                await run_in_threadpool(self._record, sent)

    def _record(self, sent):
        with self.store.connect(write=True) as db:
            db.execute("UPDATE job_usage SET transfer_bytes=transfer_bytes+? WHERE job_id=?",
                       (sent, self.job_id))
