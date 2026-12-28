"""Shared AI pipeline: normalization, budgets, quotas, checkpoints and recovery."""

import json
import math
from pathlib import Path
import time

import pytest

from clipping.providers.adapter import Completion, ProviderAdapter, usage_dict
from clipping.providers.ai_config import AiSettings, resolve_ai_settings
from clipping.providers.base import (
    ContextOverflowError, DailyQuotaExceededError, InvalidOutputError,
    ProviderConfigError, RequestTooLargeError,
)
from clipping.providers.budget import (
    BudgetLimits, estimate_tokens, fits, measure_request, resolve_limits,
)
from clipping.providers.capabilities import Capabilities, reject_incompatible_model
from clipping.providers.checkpoint import CheckpointStore, cache_key
from clipping.providers.orchestrator import AiOrchestrator, split_window
from clipping.providers.quota import (
    QuotaScheduler, classify_error, retry_delay,
    QUOTA_DAILY, QUOTA_TEMPORARY, REQUEST_TOO_LARGE,
)
from clipping.providers.schema import build_clips_schema
from clipping.providers.transcript import (
    TranscriptEntry, normalize_transcript, parse_json3, parse_subtitle,
    parse_timestamped, transcript_hash,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = build_clips_schema({"education": {}})


def clip(start, end, score=80):
    return {
        "rank": 1, "viral_score": score, "start_time": start, "end_time": end,
        "hook_start_time": start, "hook_end_time": min(start + 3, end),
        "bgm_mood": "chill", "typography_plan": [], "broll_list": [],
        "recommended_visual_broll_hook": [], "title_indonesia": "Judul",
        "title_inggris": "Title", "hastag": "#tag", "description_hook": "Hook",
        "description_context": "Context", "keyword_tags": ["tag"],
        "tiktok_title_id": "Judul", "tiktok_caption_id": "Caption",
        "tiktok_caption": "Caption", "alasan": "Reason",
        "klasifikasi_akun": {
            "tipe_akun": "education", "akun_tujuan": "Edu", "confidence": 90,
            "angle_utama": "Angle", "alasan": "Reason", "kata_kunci_pendukung": [],
            "bio_akun": "Bio", "alternatif_akun": {
                "tipe_akun": "education", "akun_tujuan": "Edu", "alasan": "Reason",
            },
        },
        "hook_v2": {"enabled": False, "items": [], "transition": {"type": "glitch"}},
        "keep_segments": [{"start_time": start, "end_time": end}],
    }


def transcript(seconds=600, step=10):
    lines = []
    for index in range(0, seconds, step):
        lines.append(
            f"[{index}.00 - {index + step}.00] Kalimat contoh nomor {index // step} "
            "tentang topik yang dibahas."
        )
    return "\n".join(lines)


class FakeAdapter(ProviderAdapter):
    name = "fake"

    def __init__(self, responses, *, caps=None, clock=None):
        self.responses = list(responses)
        self.calls = []
        self._caps = caps or Capabilities(provider="fake", model="fake-model")

    def capabilities(self):
        return self._caps

    def complete(self, messages, *, max_tokens, temperature, top_p, schema=None):
        self.calls.append({"messages": messages, "max_tokens": max_tokens, "schema": schema})
        outcome = self.responses.pop(0)
        if isinstance(outcome, Completion):
            return outcome
        if isinstance(outcome, BaseException):
            raise outcome
        if callable(outcome):
            outcome = outcome(messages, schema)
        text = outcome if isinstance(outcome, str) else json.dumps(outcome)
        return Completion(text=text, finish_reason="stop",
                          usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})


def fake_clock():
    state = {"time": 0.0}

    def clock():
        return state["time"]

    def sleep(seconds):
        state["time"] += seconds

    return clock, sleep, state


def make_orchestrator(responses, *, settings=None, caps=None, checkpoint=None, clock=None,
                      sleep=None):
    clock = clock or (lambda: 0.0)
    sleep = sleep or (lambda seconds: None)
    adapter = FakeAdapter(responses, caps=caps)
    values = dict(
        provider="fake", model="fake-model", chunk_mode="auto", strategy="full",
        max_output_tokens=256, chunk_overlap=0,
    )
    values.update(settings or {})
    orchestrator = AiOrchestrator(
        adapter, object(), settings=AiSettings(**values), checkpoint=checkpoint,
        clock=clock, sleep=sleep, jitter=lambda: 0.0, progress=lambda message: None,
    )
    return orchestrator, adapter


def run(orchestrator, *, source=None, clips=1, min_duration=20, max_duration=179):
    source = source or transcript()
    prompt = "Instruksi analisis.\nTranskrip:\n" + source
    return orchestrator.analyze(
        prompt, SCHEMA, transcript=source, requested_clips=clips,
        min_duration=min_duration, max_duration=max_duration,
    )


# -- transcript normalization ------------------------------------------------

def test_rolling_captions_are_deduplicated_but_repeated_speech_survives():
    entries = [
        TranscriptEntry(0.0, 2.0, "Saya akan"),
        TranscriptEntry(1.5, 3.5, "Saya akan membahas"),
        TranscriptEntry(3.0, 5.0, "Saya akan membahas topik ini"),
        # A genuinely repeated sentence after a pause is not rolling text.
        TranscriptEntry(20.0, 22.0, "Topik ini penting."),
        TranscriptEntry(40.0, 42.0, "Topik ini penting."),
    ]
    from clipping.providers.transcript import dedupe_rolling

    merged = dedupe_rolling(entries)
    texts = [entry.text for entry in merged]
    assert texts == ["Saya akan membahas topik ini", "Topik ini penting.", "Topik ini penting."]
    assert merged[0].start == 0.0 and merged[0].end == 5.0


def test_gaps_and_original_timestamps_are_preserved():
    text = "[0 - 5] Pertama.\n\n[120 - 125] Setelah jeda panjang."
    entries = parse_timestamped(text)
    assert [(entry.start, entry.end) for entry in entries] == [(0.0, 5.0), (120.0, 125.0)]
    normalized = normalize_transcript(text)
    assert "[0 - 5] Pertama." in normalized and "[120 - 125] Setelah jeda panjang." in normalized


def test_json3_and_subtitles_normalize_to_compact_entries():
    payload = {"events": [
        {"tStartMs": 0, "dDurationMs": 2000, "segs": [{"utf8": "Halo "}, {"utf8": "dunia"}]},
        {"tStartMs": 2000, "dDurationMs": 2000, "segs": [{"utf8": "Baris kedua"}]},
    ]}
    entries = parse_json3(payload)
    assert [entry.text for entry in entries] == ["Halo dunia", "Baris kedua"]
    srt = "1\n00:00:01,000 --> 00:00:04,000\nHalo dunia\n\n2\n00:00:05,000 --> 00:00:08,000\nBaris kedua\n"
    assert [(entry.start, entry.end) for entry in parse_subtitle(srt)] == [(1.0, 4.0), (5.0, 8.0)]


def test_transcript_hash_is_stable_and_ignores_input_format():
    compact = "[0 - 5] Halo.\n[5 - 10] Dunia."
    json3 = {"events": [
        {"tStartMs": 0, "dDurationMs": 5000, "segs": [{"utf8": "Halo."}]},
        {"tStartMs": 5000, "dDurationMs": 5000, "segs": [{"utf8": "Dunia."}]},
    ]}
    assert transcript_hash(compact) == transcript_hash(json3)
    assert transcript_hash(compact) != transcript_hash(compact + "\n[10 - 15] Lagi.")


# -- budgets -----------------------------------------------------------------

def test_unknown_limits_stay_unknown_and_unlimited_is_distinct():
    caps = Capabilities(provider="p", model="m", context_window=None, tpm=math.inf)
    limits = resolve_limits(caps, max_output_tokens=100)
    assert limits.context_window is None
    assert limits.single_request_quota == math.inf
    assert limits.token_bound is None
    meta = limits.as_meta()
    assert meta["context_window"] is None and meta["single_request_quota"] == "unlimited"


def test_measurement_includes_schema_output_reasoning_and_margin():
    messages = [{"role": "user", "content": "Halo"}]
    measurement = measure_request(messages, schema=SCHEMA, max_output_tokens=100,
                                  reasoning_reserve=50, safety_margin=64)
    assert measurement.total == (
        measurement.prompt_tokens + measurement.schema_tokens + 100 + 50 + measurement.safety_margin
    )
    assert measurement.schema_tokens > 0
    assert measurement.safety_margin >= 64


def test_classifier_rejection_happens_before_processing():
    from clipping.providers.base import UnsupportedModelError

    for model in ("meta-llama/llama-prompt-guard-2-86m", "text-embedding-3-small", "whisper-large-v3"):
        with pytest.raises(UnsupportedModelError):
            reject_incompatible_model("litellm", model)


# -- quota scheduling --------------------------------------------------------

def test_temporary_429_waits_and_daily_exhaustion_is_resumable():
    clock, sleep, state = fake_clock()
    scheduler = QuotaScheduler(tpm=1000, clock=clock, sleep=sleep, jitter=lambda: 0.0)
    scheduler.acquire(900)
    scheduler.acquire(900)
    assert state["time"] == 60.0
    day = QuotaScheduler(tpd=1000, clock=clock, sleep=sleep, jitter=lambda: 0.0)
    day.acquire(900)
    with pytest.raises(DailyQuotaExceededError):
        day.acquire(200)


def test_shared_scheduler_accounts_across_videos():
    clock, sleep, state = fake_clock()
    scheduler = QuotaScheduler(tpm=100, clock=clock, sleep=sleep, jitter=lambda: 0.0)
    scheduler.acquire(80)  # video one
    scheduler.acquire(80)  # video two shares the same minute
    assert state["time"] == 60.0


def test_retry_delay_is_bounded_exponential_with_jitter():
    delays = [retry_delay(attempt, jitter=lambda: 0.0, cap=10) for attempt in range(8)]
    assert delays == [1, 2, 4, 8, 10, 10, 10, 10]
    assert retry_delay(0, retry_after=7, jitter=lambda: 0.0) == 7


class WrappedRateLimit(Exception):
    status_code = 429
    code = None

    def __init__(self, message, body):
        super().__init__(message)
        self.body = body


def test_groq_413_wrapped_as_rate_limit_is_not_retried_as_quota():
    error = WrappedRateLimit("rate limit", {"error": {"code": "request_too_large", "message": "Request too large"}})
    assert classify_error(error) == REQUEST_TOO_LARGE
    temporary = WrappedRateLimit("rate limit", {"error": {"code": "rate_limit_exceeded", "message": "Please retry"}})
    assert classify_error(temporary) == QUOTA_TEMPORARY
    daily = WrappedRateLimit("rate limit", {"error": {"message": "Requests per day exhausted"}})
    assert classify_error(daily) == QUOTA_DAILY


# -- checkpoints -------------------------------------------------------------

def test_checkpoint_cache_key_invalidates_on_transcript_or_model(tmp_path):
    key = cache_key(transcript_hash="a", provider="vllm", model="m", strategy="full")
    same = cache_key(transcript_hash="a", provider="vllm", model="m", strategy="full")
    other = cache_key(transcript_hash="b", provider="vllm", model="m", strategy="full")
    assert key == same != other
    path = tmp_path / "checkpoint.json"
    store = CheckpointStore(path)
    store.init(key=key)
    store.put("windows", "0-10", {"clips": []})
    store.save()
    assert CheckpointStore(path).load(expected_key=key) is not None
    assert CheckpointStore(path).load(expected_key=other) is None


# -- orchestration -----------------------------------------------------------

def test_short_transcript_uses_one_request():
    orchestrator, adapter = make_orchestrator([{"clips": [clip(10, 40)]}])
    result = run(orchestrator, source="[0 - 60] Topik singkat yang lengkap.")
    assert len(result) == 1
    assert len(adapter.calls) == 1
    assert orchestrator.run_meta["mode"] == "single_pass"
    assert orchestrator.run_meta["status"] == "completed"


def _window_clip(messages, schema):
    import re

    stamps = re.findall(r"\[(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\]", messages[-1]["content"])
    start_bound = float(stamps[0][0])
    end_bound = float(stamps[-1][1])
    length = min(60.0, max(end_bound - start_bound, 20.0))
    start = max(start_bound, end_bound - length)
    return {"clips": [clip(start, end_bound)]}


def test_114k_transcript_under_8k_tpm_never_emits_oversized_request():
    lines = []
    for index in range(0, 4000):
        start = index * 10
        lines.append(
            f"[{start}.00 - {start + 10}.00] Bagian {index} menjelaskan satu topik panjang "
            "dengan kalimat yang cukup padat agar jumlah token besar dan realistis."
        )
    source = "\n".join(lines)
    clock, sleep, _ = fake_clock()
    caps = Capabilities(provider="fake", model="fake-model", context_window=128000, tpm=8000)
    orchestrator, adapter = make_orchestrator(
        [_window_clip for _ in range(400)],
        caps=caps,
        settings={"request_budget": 6000}, clock=clock, sleep=sleep,
    )
    result = run(orchestrator, source=source, clips=3)
    assert orchestrator.run_meta["mode"] == "chunked"
    assert len(orchestrator.run_meta["windows"]) > 10
    assert max(request["total_tokens"] for request in orchestrator.run_meta["requests"]) <= 6000
    assert all(call["max_tokens"] == 256 for call in adapter.calls)
    assert len(result) == 3


def test_prompt_alone_exceeding_budget_is_a_clear_config_error():
    caps = Capabilities(provider="fake", model="fake-model", context_window=120)
    orchestrator, adapter = make_orchestrator([], caps=caps, settings={"max_output_tokens": 100})
    with pytest.raises(ProviderConfigError, match="Prompt dan schema|tidak muat"):
        run(orchestrator)
    assert adapter.calls == []


def test_context_overflow_is_recovered_by_splitting():
    caps = Capabilities(provider="fake", model="fake-model", context_window=8192, tokenizer="unknown")
    def overflow(messages, schema):
        raise ContextOverflowError("Synthetic context overflow")

    orchestrator, adapter = make_orchestrator(
        [overflow] + [_window_clip for _ in range(100)], caps=caps,
        settings={"request_budget": 4000},
    )
    result = run(orchestrator, source=transcript(1200), clips=1)
    assert len(result) == 1
    statuses = [window.get("status") for window in orchestrator.run_meta["windows"]]
    assert "split" in statuses


def test_413_after_single_request_is_not_retried_identically():
    class PayloadTooLarge(Exception):
        status_code = 413

    orchestrator, adapter = make_orchestrator(
        [PayloadTooLarge("too large")] + [_window_clip for _ in range(100)],
        caps=Capabilities(provider="fake", model="fake-model", context_window=100000),
    )
    result = run(orchestrator, source=transcript(1200), clips=1)
    assert len(result) == 1
    assert orchestrator.run_meta["mode"] == "chunked"


def test_temporary_quota_retries_with_wait_then_succeeds():
    from clipping.providers.base import QuotaExceededError

    clock, sleep, state = fake_clock()
    orchestrator, adapter = make_orchestrator(
        [QuotaExceededError("temporary", retry_after=5), {"clips": [clip(10, 40)]}],
        clock=clock, sleep=sleep,
    )
    result = run(orchestrator, source="[0 - 60] Topik.")
    assert len(result) == 1
    assert state["time"] >= 5
    assert orchestrator.run_meta["waits"]


def test_daily_quota_pauses_with_resumable_checkpoint(tmp_path):
    checkpoint = CheckpointStore(tmp_path / "ai_checkpoint.json")
    orchestrator, adapter = make_orchestrator(
        [DailyQuotaExceededError("daily")],
        checkpoint=checkpoint,
        settings={"resume": True},
    )
    with pytest.raises(DailyQuotaExceededError):
        run(orchestrator)
    data = json.loads((tmp_path / "ai_checkpoint.json").read_text(encoding="utf-8"))
    assert data["status"] == "paused_daily_quota"


def test_interrupted_job_resumes_completed_windows(tmp_path):
    path = tmp_path / "ai_checkpoint.json"
    source = transcript(2400)
    caps = Capabilities(provider="fake", model="fake-model", context_window=8192)
    def daily(messages, schema):
        raise DailyQuotaExceededError("daily")

    first = CheckpointStore(path)
    orchestrator, adapter = make_orchestrator(
        [_window_clip, daily], caps=caps, checkpoint=first,
        settings={"request_budget": 4000, "resume": True},
    )
    with pytest.raises(DailyQuotaExceededError):
        run(orchestrator, source=source, clips=1)
    first_calls = len(adapter.calls)
    assert first_calls >= 1

    second = CheckpointStore(path)
    orchestrator2, adapter2 = make_orchestrator(
        [_window_clip for _ in range(200)], caps=caps, checkpoint=second,
        settings={"request_budget": 4000, "resume": True},
    )
    result = run(orchestrator2, source=source, clips=1)
    assert len(result) == 1
    assert orchestrator2.run_meta["resumed_windows"] >= 1


def test_malformed_json_is_repaired_without_echoing_model_text():
    orchestrator, adapter = make_orchestrator([
        "SECRET-MODEL-TEXT not json",
        {"clips": [clip(10, 40)]},
    ])
    result = run(orchestrator, source="[0 - 60] Topik.")
    assert len(result) == 1
    repair = adapter.calls[1]["messages"][-1]["content"]
    assert "Write the full answer again" in repair
    assert "SECRET-MODEL-TEXT" not in json.dumps(adapter.calls[1]["messages"])


def test_leaked_reasoning_is_separated_from_final_text():
    orchestrator, adapter = make_orchestrator([
        "pertimbangan tersembunyi</think>" + json.dumps({"clips": [clip(10, 40)]}),
    ])
    result = run(orchestrator, source="[0 - 60] Topik.")
    assert len(result) == 1
    assert "pertimbangan" not in json.dumps(orchestrator.run_meta)


def test_global_ranking_deduplicates_overlapping_window_candidates():
    orchestrator, _ = make_orchestrator([])
    orchestrator._requested = 2
    orchestrator._source_end = 1200
    orchestrator._min_duration = 20
    orchestrator._max_duration = 179
    result = orchestrator._finalize([
        clip(10, 70, 70), clip(20, 80, 95), clip(500, 560, 60),
    ])
    assert [(item["start_time"], item["end_time"]) for item in result] == [(20, 80), (500, 560)]


def test_fewer_valid_clips_are_returned_instead_of_engineered_ones():
    orchestrator, _ = make_orchestrator([])
    orchestrator._requested = 2
    orchestrator._source_end = 1200
    orchestrator._min_duration = 20
    orchestrator._max_duration = 179
    result = orchestrator._finalize([clip(10, 40, 80), clip(30, 50, 90)])
    assert len(result) == 1
    assert result[0]["start_time"] == 30


def test_split_window_keeps_absolute_timestamps():
    text = "\n".join(line for line in transcript(200).splitlines())
    left, right = split_window(text, min_duration=20)
    assert left.start == 0.0
    assert right.start > left.start
    assert right.end == 200.0
    assert left.text.endswith(left.text.splitlines()[-1])
    assert right.text.startswith(right.text.splitlines()[0])


def test_chunk_mode_off_reports_the_full_request_problem():
    caps = Capabilities(provider="fake", model="fake-model", context_window=600)
    orchestrator, adapter = make_orchestrator(
        [], caps=caps, settings={"chunk_mode": "off", "max_output_tokens": 256},
    )
    with pytest.raises(ProviderConfigError):
        run(orchestrator, source=transcript(600))
    assert adapter.calls == []


def test_shortlist_strategy_selects_then_generates_metadata_only():
    from clipping.providers.shortlist import metadata_fields

    full = clip(10, 40, 88)
    fields = SCHEMA["items"]["properties"]

    def respond(messages, schema):
        properties = schema["properties"]["clips"]["items"]["properties"]
        if "choice" in properties:
            return {"clips": [{"choice": 1, "viral_score": 91}]}
        editing = "hook_start_time" in properties
        group = metadata_fields(fields, editing=editing)
        return {"clips": [{name: full[name] for name in group}]}

    orchestrator, adapter = make_orchestrator(
        [respond, respond, respond],
        settings={"strategy": "shortlist"},
    )
    result = run(orchestrator, source="[0 - 60] Topik singkat yang lengkap.")
    assert len(result) == 1
    assert result[0]["viral_score"] == 91
    assert result[0]["title_indonesia"] == "Judul"
    stages = [request["stage"] for request in orchestrator.run_meta["requests"]]
    assert stages == ["shortlist_selection", "edit_metadata", "publishing_metadata"]
    assert orchestrator.run_meta["strategy"] == "shortlist"


def test_unknown_tokenizer_uses_conservative_estimate_and_exact_counter_overrides():
    caps = Capabilities(provider="p", model="m")
    assert caps.tokenizer == "unknown"
    messages = [{"role": "user", "content": "x" * 300}]
    conservative = measure_request(messages, max_output_tokens=10, safety_margin=0)
    exact = measure_request(messages, max_output_tokens=10, safety_margin=0,
                            tokenizer=lambda text: 1)
    assert conservative.prompt_tokens == 106
    assert exact.prompt_tokens == 6  # four message-overhead + content + role


def test_byte_limit_is_enforced_independently_of_token_limits():
    limits = BudgetLimits(byte_limit=20)
    measurement = measure_request(
        [{"role": "user", "content": "x" * 200}], max_output_tokens=10, safety_margin=0,
    )
    assert not fits(measurement, limits)


def _shortlist_answer(messages, schema):
    import re

    fields = schema["properties"]["clips"]["items"]["properties"]
    if "choice" in fields:
        menu = re.findall(r"^\d+: \[", messages[0]["content"], flags=re.MULTILINE)
        limit = schema["properties"]["clips"]["maxItems"]
        return {"clips": [{"choice": i, "viral_score": 96 - i}
                          for i in range(1, min(len(menu), limit) + 1)]}
    bounds = re.search(r"Selected clip: \[([\d.]+) - ([\d.]+)\]", messages[0]["content"])
    item = clip(float(bounds[1]), float(bounds[2]))
    if "klasifikasi_akun" in fields:
        account = fields["klasifikasi_akun"]["properties"]["tipe_akun"]["enum"][0]
        item["klasifikasi_akun"]["tipe_akun"] = account
        item["klasifikasi_akun"]["alternatif_akun"]["tipe_akun"] = account
    return {"clips": [{name: item[name] for name in fields}]}


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_truncated_gemini_output_is_reported_and_auto_replans(mode):
    counts = dict(prompt_token_count=19719, candidates_token_count=883, thoughts_token_count=1150)
    usage = usage_dict(counts)
    assert usage == usage_dict(dict(counts, total_token_count=21752))
    assert usage["total_tokens"] == 21752 and usage["reasoning_tokens"] == 1150
    truncated = Completion(text="private response", finish_reason="length", usage=usage)
    job, adapter = make_orchestrator(
        [truncated] + [_shortlist_answer] * 15,
        settings={"chunk_mode": mode, "strategy": "auto", "max_output_tokens": 2048},
    )
    if mode == "off":
        with pytest.raises(ContextOverflowError) as error:
            run(job, clips=3)
        assert error.value.code == "output_truncated"
        assert len(adapter.calls) == 1
    else:
        assert run(job, clips=3)
        assert job.run_meta["strategy"] == "shortlist"
        assert job.run_meta["requests"][-1]["finish_reason"] == "stop"
    assert job.run_meta["failures"][0]["kind"] == "output_truncated"
    assert job.run_meta["requests"][0]["finish_reason"] == "length"
    assert "private response" not in json.dumps(job.run_meta)


def test_real_groq_prompt_uses_compact_menu_for_all_windows(tmp_path):
    from clipping import engine
    from clipping.config import build_runtime_config
    from clipping.providers.capabilities import resolve_capabilities

    cfg = build_runtime_config(base_dir=str(tmp_path), url_list=["https://example.invalid"],
                               options={"ai_profile": "groq-gpt-oss-120b", "clips": 3}, environ={})
    source = transcript(3600, step=3)
    cfg.replay_peaks = [{"start": 12, "end": 18, "score": 1, "marked": True},
                        {"start": 3540, "end": 3545, "score": .8}]
    prompt = engine.get_analysis_prompt(source, 3, 3, cfg=cfg)
    schema = build_clips_schema(engine.TARGET_ACCOUNTS)
    clock, sleep, _ = fake_clock()
    adapter = FakeAdapter([_shortlist_answer] * 100, caps=resolve_capabilities(cfg))
    job = AiOrchestrator(adapter, cfg, clock=clock, sleep=sleep, progress=lambda _: None)
    result = job.analyze(prompt, schema, transcript=source, requested_clips=3)
    meta = job.run_meta
    assert len(result) == 3
    assert meta["strategy"] == "shortlist"
    assert meta["chunks_completed"] == meta["chunks_total"] > 1
    assert meta["windows"][0]["start"] == 0 and meta["windows"][-1]["end"] == 3600
    assert meta["full_request_tokens"] > 6000
    assert all(r["total_tokens"] <= 6000 for r in meta["requests"])
    assert sum(r["stage"] == "edit_metadata" for r in meta["requests"]) == 3
    assert "Most replayed" in adapter.calls[0]["messages"][0]["content"]
    assert "3540.00-" not in adapter.calls[0]["messages"][0]["content"]
    assert "Kalimat contoh nomor" not in json.dumps(meta)


def test_shortlist_multiple_candidates_skip_overlap_and_resume(tmp_path):
    path = tmp_path / "ai_checkpoint.json"
    options = dict(strategy="shortlist", shortlist_candidates=3, resume=True)
    job, adapter = make_orchestrator([_shortlist_answer] * 5, settings=options,
                                     checkpoint=CheckpointStore(path))
    source = transcript(180)
    result = run(job, source=source, clips=2)
    assert len(result) == 2 and result[0]["end_time"] <= result[1]["start_time"]
    assert len(adapter.calls) == 5
    assert "Kalimat contoh nomor" not in path.read_text()
    resumed, _ = make_orchestrator([], settings=options, checkpoint=CheckpointStore(path))
    assert run(resumed, source=source, clips=2) == result
    assert resumed.run_meta["cache_hit"] and resumed.run_meta["attempts"] == 0
    changed, _ = make_orchestrator([_shortlist_answer] * 3, settings=options,
                                    checkpoint=CheckpointStore(path))
    assert len(run(changed, source=source, clips=1)) == 1
    assert changed.run_meta["checkpoint_key"] != job.run_meta["checkpoint_key"]


def test_shortlist_413_splits_without_repeating_payload():
    job, adapter = make_orchestrator(
        [RequestTooLargeError("too large")] + [_shortlist_answer] * 8,
        settings={"strategy": "shortlist"},
    )
    assert len(run(job, source=transcript(300))) == 1
    assert job.run_meta["chunks_completed"] == job.run_meta["chunks_total"] == 2
    assert adapter.calls[0]["messages"] != adapter.calls[1]["messages"]


def test_scheduler_never_waits_past_job_deadline():
    from clipping.providers.base import ProviderUnavailableError
    clock, sleep, state = fake_clock()
    scheduler = QuotaScheduler(rpm=1, clock=clock, sleep=sleep)
    scheduler.acquire(10)
    with pytest.raises(ProviderUnavailableError):
        scheduler.acquire(10, deadline=5)
    assert state["time"] == 0


def test_window_prompts_use_only_relevant_heatmap_and_object_schema():
    from types import SimpleNamespace
    from clipping import engine

    source = transcript(200)
    job, adapter = make_orchestrator([_window_clip] * 2, settings={"chunk_mode": "always"})
    job._peaks = [{"start": 3, "end": 12, "score": .9}]
    prompt = engine.get_analysis_prompt(source, 1, 3, cfg=SimpleNamespace(replay_peaks=job._peaks))
    job.analyze(prompt, SCHEMA, transcript=source, requested_clips=1)
    first, second = [call["messages"][-1]["content"] for call in adapter.calls]
    assert first.count("3.00-12.00s") == 1 and "3.00-12.00s" not in second
    assert "Output HARUS berupa JSON array valid." not in first
    assert 'kaku):\n{"clips": [' in first


@pytest.mark.parametrize("provider", ["vllm", "litellm", "gemini", "nvidia"])
def test_legacy_flag_runs_end_to_end_for_every_provider(provider, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from clipping import engine
    from clipping.config import build_config
    from clipping.providers.gemini import GeminiAdapter
    from clipping.providers.litellm import LiteLLMAdapter
    from clipping.providers.nvidia import NvidiaAdapter
    from clipping.providers.vllm import VllmAdapter

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=None))
    cfg = build_config(["--url", "https://example.invalid", "--ai-provider", provider,
                        "--ai-model", "example/model", "--vllm-chunk-transcript", "--clips", "2"])
    adapter = {"gemini": GeminiAdapter, "vllm": VllmAdapter,
               "litellm": LiteLLMAdapter, "nvidia": NvidiaAdapter}[provider]
    monkeypatch.setattr(adapter, "count_request_tokens", lambda *a: None)
    calls = []

    def complete(self, messages, *, schema, **kwargs):
        calls.append(messages)
        return Completion(text=json.dumps(_shortlist_answer(messages, schema)), finish_reason="stop")

    monkeypatch.setattr(adapter, "complete", complete)
    result = engine.analyze_with_ai("[0 - 60] First.\n[60 - 120] Second.", cfg)
    assert [(c["start_time"], c["end_time"]) for c in result] == [(0, 60), (60, 120)]
    assert len(calls) == 6
    assert cfg.ai_run_meta["actual_provider"] == provider
    assert cfg.ai_run_meta["chunks_completed"] == cfg.ai_run_meta["chunks_total"] == 2


def test_timestamp_precision_repeated_speech_and_invalid_tail():
    text = "[12345.123 - 12346.345] Wow!\n[12346.345 - 12347.789] Wow!"
    assert normalize_transcript(text) == text
    job, adapter = make_orchestrator([])
    with pytest.raises(ProviderConfigError):
        run(job, source="[0 - 60] Valid.\n[60 - broken] Lost.")
    assert not adapter.calls


def test_shortlist_resume_after_metadata_quota_keeps_only_choice_numbers(tmp_path):
    path = tmp_path / "ai_checkpoint.json"
    args = dict(strategy="shortlist", resume=True)
    first, _ = make_orchestrator([_shortlist_answer, _shortlist_answer, DailyQuotaExceededError("daily")],
                                 settings=args, checkpoint=CheckpointStore(path))
    with pytest.raises(DailyQuotaExceededError):
        run(first)
    assert first.run_meta["status"] == "paused_daily_quota"
    assert "Kalimat contoh nomor" not in path.read_text()
    second, adapter = make_orchestrator([_shortlist_answer], settings=args, checkpoint=CheckpointStore(path))
    assert len(run(second)) == 1
    assert second.run_meta["resumed_windows"] == 1
    assert [req["stage"] for req in second.run_meta["requests"]] == ["publishing_metadata"]
