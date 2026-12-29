"""Rebuild analytics from request and clip records without summing nested rollups."""

from collections import Counter, defaultdict
from decimal import Decimal

from .providers.pricing import usd


def _sum(rows, key):
    values = [row[key] for row in rows]
    if None in values:
        return None
    return sum(values)


def _money(rows, key):
    values = [row[key] for row in rows]
    if None in values:
        return None
    return sum(map(Decimal, values), Decimal(0))


def _ratio(amount, count):
    return usd(amount / count) if count and amount is not None else None


def _requests(rows):
    failures = sum(r["status"] == "failed" for r in rows)
    retries = [r for r in rows if r["retry_attempt"]]
    missing = sum(r["cost_usd"] is None for r in rows)
    known = sum((Decimal(r["cost_usd"]) for r in rows if r["cost_usd"] is not None), Decimal(0))
    response_ms = sum(r["response_ms"] for r in rows)
    return dict(
        requests=len(rows), successful_requests=len(rows) - failures, failed_requests=failures,
        retries=len(retries), input_tokens=_sum(rows, "input_tokens"),
        output_tokens=_sum(rows, "output_tokens"), total_tokens=_sum(rows, "total_tokens"),
        cached_tokens=_sum(rows, "cached_tokens"), reasoning_tokens=_sum(rows, "reasoning_tokens"),
        known_tokens=sum(r["total_tokens"] or 0 for r in rows),
        missing_usage_requests=sum(r["total_tokens"] is None for r in rows),
        llm_cost_usd=usd(known) if not missing else None, known_llm_cost_usd=usd(known),
        cost_complete=missing == 0, unknown_cost_requests=missing,
        cost_types=dict(Counter(r["cost_type"] for r in rows)),
        retry_cost_usd=usd(_money(retries, "cost_usd")),
        avg_response_ms=round(response_ms / len(rows), 2) if rows else None,
    )


def _group(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[key(row)].append(row)
    return grouped


def _status(rows):
    # A successful retry completes the operation. Earlier attempts still
    # contribute to latency, token counts, failure counts and cost.
    retried = {r["parent_request_id"] for r in rows}
    final = [r for r in rows if r["request_id"] not in retried]
    failed = sum(r["status"] == "failed" for r in final)
    if not failed:
        return "completed"
    return "failed" if failed == len(final) else "partially_completed"


def _summary(videos, rows):
    clips = [c for video in videos for c in video["clips"]]
    reviews = Counter(c["review_status"] for c in clips)
    accepted = reviews["accepted"]
    processed = sum(v["started_at"] is not None for v in videos)
    llm = _money(rows, "cost_usd")
    transcription = _money(videos, "transcription_cost_usd")
    total = llm + transcription if llm is not None and transcription is not None else None
    return dict(
        **_requests(rows), input_cost_usd=usd(_money(rows, "input_cost_usd")),
        output_cost_usd=usd(_money(rows, "output_cost_usd")),
        cached_cost_usd=usd(_money(rows, "cached_cost_usd")),
        transcription_cost_usd=usd(transcription), total_cost_usd=usd(total),
        candidate_clips=len(clips), accepted_clips=accepted, usable_clips=accepted,
        rejected_clips=reviews["rejected"], pending_clips=reviews["pending"],
        exported_clips=sum(c["exported"] for c in clips),
        acceptance_rate_pct=round(100 * accepted / len(clips), 4) if clips else None,
        avg_cost_per_video_usd=_ratio(total, processed),
        cost_per_generated_clip_usd=_ratio(llm, len(clips)),
        cost_per_usable_clip_usd=_ratio(llm, accepted),
        overall_cost_per_usable_clip_usd=_ratio(total, accepted),
    )


def _stages(rows):
    return {
        name: dict(**_requests(group), status=_status(group),
                   duration_seconds=round(sum(r["response_ms"] for r in group) / 1000, 6))
        for name, group in _group(rows, lambda r: r["stage"]).items()
    }


def _totals(videos, rows):
    counts = Counter(v["status"] for v in videos)
    models = _group(rows, lambda r: (r["provider"], r["routed_provider"],
                                     r["actual_model"] or r["requested_model"]))
    processed = len(videos) - counts["queued"]
    elapsed = sum(v["duration_seconds"] for v in videos)
    return dict(
        total_videos=len(videos), processed_videos=processed, successful_videos=counts["completed"],
        failed_videos=counts["failed"], partial_videos=counts["partially_completed"],
        cancelled_videos=counts["cancelled"], pending_videos=counts["queued"],
        running_videos=counts["running"], avg_video_seconds=round(elapsed / processed, 3) if processed else None,
        **_summary(videos, rows),
        by_model=[dict(provider=provider, routed_provider=route, model=model, **_requests(group))
                  for (provider, route, model), group in models.items()],
    )


def _all_requests(execution):
    yield from execution["shared_requests"]
    for video in execution["videos"]:
        yield from video["requests"]


def update_execution(execution):
    videos = execution["videos"]
    for video in videos:
        rows = video["requests"]
        video["summary"] = _summary([video], rows)
        video["stages"] = _stages(rows)
    rows = list(_all_requests(execution))
    execution["summary"] = _totals(videos, rows)
    execution["stages"] = _stages(rows)
    execution["shared_llm_cost_usd"] = usd(_money(execution["shared_requests"], "cost_usd"))


def global_usage(executions):
    videos = [v for e in executions for v in e["videos"]]
    rows = [r for e in executions for r in _all_requests(e)]
    elapsed = sum(e["duration_seconds"] for e in executions)
    days = _group(rows, lambda r: r["timestamp"][:10])
    return dict(
        total_executions=len(executions), **_totals(videos, rows),
        total_duration_seconds=round(elapsed, 3),
        avg_execution_seconds=round(elapsed / len(executions), 3) if executions else None,
        by_day={day: _requests(items) for day, items in sorted(days.items())},
    )
