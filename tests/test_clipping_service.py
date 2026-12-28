"""Exercise the real Python API, config and runner with the offline media adapters."""

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from threading import Event
from unittest.mock import Mock

import pytest

import clipping
from clipping import ClipError, ClipRequest, ClipResult, ClippingEngine, ExecutionContext
from clipping import config, runner
from clipping.providers.base import ContextOverflowError, ProviderUnavailableError
from clipping.render_context import scratch_path, video_scale_algo


@pytest.fixture
def request_data(pipeline):
    return ClipRequest(source=pipeline.payload["url"], use_hook_glitch=False)


@pytest.fixture
def context(tmp_path):
    return ExecutionContext(job_id="one", work_dir=tmp_path, environ={"GOOGLE_API_KEY": "private"})


def test_service_calls_runner_once_with_programmatic_config(pipeline, request_data, context, monkeypatch):
    model = object()
    ctx = replace(context, whisper_device="cpu", whisper_model_instance=model)
    data = replace(request_data, max_clips=3, aspect_ratio="4:5", subtitles=False, use_broll=False)
    argv = sys.argv.copy()
    monkeypatch.setattr(config, "_build_parser", Mock(side_effect=AssertionError("CLI parser called")))
    spy = Mock(wraps=runner.run_pipeline)
    monkeypatch.setattr(runner, "run_pipeline", spy)
    events = []
    result = ClippingEngine().run(data, context=ctx, on_progress=events.append)
    assert isinstance(result, ClipResult)
    assert result.job_id == ctx.job_id and result.status == "completed"
    assert result.schema_version == 1 and result.core_version
    assert result.metrics["rendered"] == 1 and result.metrics["failed"] == 0
    assert len(result.clips) == 1 and not result.failures  # Fewer candidates than requested.
    assert Path(result.clips[0].artifacts["video"]).read_bytes() == b"clip"
    assert json.loads(Path(result.manifest_path).read_text())[0]["source_url"] == data.source
    assert "private" not in json.dumps(result.to_dict())
    assert [e.stage for e in events[:4]] == ["configure", "download", "transcribe", "analyze"]
    assert [e.clip_index for e in events if e.clip_index] == [1]
    assert [e.percent for e in events] == sorted(e.percent for e in events)
    assert events[-1].stage == "finalize" and events[-1].percent == 100
    spy.assert_called_once()
    cfg = spy.call_args.args[0]
    assert (cfg.jumlah_clip, cfg.pilihan_rasio, cfg.no_subs, cfg.use_broll) == (3, "4:5", True, False)
    assert cfg.api_key_gemini == "private"
    assert len(pipeline.calls.download) == len(pipeline.calls.transcribe) == len(pipeline.calls.analyze) == 1
    assert pipeline.calls.transcribe[0]["whisper_model_instance"] is model
    assert pipeline.calls.transcribe[0]["device"] == "cpu"
    assert pipeline.calls.render == [1] and sys.argv == argv


def test_explicit_cli_and_service_options_agree(request_data, context, monkeypatch):
    from clipping.service import _configure

    context.job_dir.mkdir()
    monkeypatch.chdir(context.job_dir)
    monkeypatch.setenv("GOOGLE_API_KEY", "private")
    cli = config.build_config(["--url", request_data.source, "--clips", "3", "--ratio", "1:1",
                               "--whisper-device", "cpu", "--no-hook", "--no-bgm"])
    api = _configure(replace(request_data, max_clips=3, aspect_ratio="1:1", use_auto_bgm=False),
                     replace(context, whisper_device="cpu", environ=None))
    assert all(getattr(api, name) == value for name, value in vars(cli).items())


def test_local_mp4_and_cache_skip_download_and_provider(pipeline, context):
    source = pipeline.root / "input.MP4"
    source.write_bytes(b"source")
    ctx = replace(context, use_cached_analysis=True, environ={})
    ctx.outputs_dir.mkdir(parents=True)
    (ctx.outputs_dir / "gemini_response.json").write_text('[{"rank": 1}, {"rank": 2}]')
    data = ClipRequest(source=str(source), source_platform="local", use_hook_glitch=False, max_clips=1)
    result = ClippingEngine().run(data, context=ctx)
    assert result.status == "completed" and pipeline.calls.render == [1]
    assert not pipeline.calls.download and not pipeline.calls.analyze
    assert len(pipeline.calls.transcribe) == 1 and source.read_bytes() == b"source"
    assert json.loads(Path(result.manifest_path).read_text())[0]["source_url"] is None


@pytest.mark.parametrize("bad", ["source", "empty", "no_key", "missing_cache", "invalid_cache"])
def test_preflight_and_cache_errors_never_start_inference(pipeline, request_data, context, bad):
    if bad in ("source", "empty"):
        source = context.job_dir.parent / "source.mp4"
        if bad == "empty":
            source.touch()
        request_data = replace(request_data, source=str(source), source_platform="local")
        code = "INVALID_SOURCE"
    elif bad == "no_key":
        context = replace(context, environ={})
        code = "PROVIDER_CONFIG"
    else:
        context = replace(context, use_cached_analysis=True)
        code = "CACHE_MISSING"
        if bad == "invalid_cache":
            context.outputs_dir.mkdir(parents=True)
            (context.outputs_dir / "gemini_response.json").write_text("{")
            code = "INVALID_CACHE"
    with pytest.raises(ClipError) as error:
        ClippingEngine().run(request_data, context=context)
    assert error.value.code == code
    assert not pipeline.calls.analyze and not pipeline.calls.render
    if bad != "invalid_cache":
        assert not pipeline.calls.download and not pipeline.calls.transcribe


def test_cancel_before_work_and_at_stage_boundary(pipeline, request_data, context):
    stop = Event()
    stop.set()
    engine = ClippingEngine()
    result = engine.run(request_data, context=context, is_cancelled=stop.is_set)
    assert result.status == "cancelled" and result.manifest_path is None
    assert not context.job_dir.exists() and not pipeline.calls.download
    stop.clear()
    pipeline.state.on_download = stop.set
    result = engine.run(request_data, context=context, is_cancelled=stop.is_set)
    assert result.status == "cancelled" and not result.clips
    assert len(pipeline.calls.download) == 1 and not pipeline.calls.transcribe


@pytest.mark.parametrize("count", [1, 3])
def test_cancel_after_first_render_keeps_durable_manifest(pipeline, request_data, context, count):
    pipeline.state.clips = [{"rank": n + 1} for n in range(count)]
    stop = Event()
    manifest = context.outputs_dir / "render_manifest.json"
    events = []

    def progress(event):
        events.append(event)
        if event.clip_index == 1:
            assert json.loads(manifest.read_text())[0]["rank"] == 1
            stop.set()

    result = ClippingEngine().run(request_data, context=context,
                                  on_progress=progress, is_cancelled=stop.is_set)
    assert result.status == "cancelled" and result.manifest_path == str(manifest)
    assert [c.rank for c in result.clips] == pipeline.calls.render == [1]
    assert all(e.percent < 100 for e in events)
    assert not manifest.with_suffix(".json.tmp").exists()


def test_partial_includes_only_valid_artifacts_and_keeps_legacy_rows(pipeline, request_data, context):
    fixture = Path(__file__).parent / "fixtures" / "runner_manifest.json"
    rows = json.loads(fixture.read_text(encoding="utf-8"))
    context.outputs_dir.mkdir(parents=True)
    (context.outputs_dir / "cover.jpg").write_bytes(b"photo")
    (context.outputs_dir / "text.srt").write_text("hello")
    rows[0].update(duration=30, thumbnail_path="cover.jpg", subtitle_path="text.srt")
    pipeline.state.results = rows
    pipeline.state.clips = [{"rank": 1}, {"rank": 2}]
    events = []
    result = ClippingEngine().run(request_data, context=context, on_progress=events.append)
    assert result.status == "partial" and [failure.rank for failure in result.failures] == [2]
    assert max(e.percent for e in events) < 100
    clip, = result.clips
    assert clip.rank == 1 and clip.title == "Contoh klip"
    assert (clip.start_time, clip.end_time, clip.duration_seconds) == (2, 32, None)
    assert set(clip.artifacts) == {"video", "thumbnail", "subtitle"}
    assert len(json.loads(Path(result.manifest_path).read_text())) == 2
    assert "Synthetic render failure" not in json.dumps(result.to_dict())


@pytest.mark.parametrize("case", ["no_candidates", "missing", "empty", "outside", "failed", "no_row"])
def test_no_highlights_and_failed_artifacts_are_distinct(pipeline, request_data, context, case):
    context.outputs_dir.mkdir(parents=True)
    row = dict(rank=1, status="success", video_exists=True, video_path="missing.mp4")
    if case == "no_candidates":
        pipeline.state.clips = []
    if case == "empty":
        (context.outputs_dir / row["video_path"]).touch()
    if case == "outside":
        path = pipeline.root / "elsewhere.mp4"
        path.write_bytes(b"other job")
        row["video_path"] = str(path)
    if case == "failed":
        row.update(status="failed", video_path="clip #1.mp4", error="private")
    pipeline.state.results = [None if case == "no_row" else row]
    events = []
    with pytest.raises(ClipError) as error:
        ClippingEngine().run(request_data, context=context, on_progress=events.append)
    assert max(e.percent for e in events) < 100
    if case == "no_candidates":
        assert error.value.code == "NO_HIGHLIGHTS" and not pipeline.calls.render
    else:
        assert error.value.code == "RENDER_FAILED"
        assert error.value.partial_result.failures[0].rank == 1
        assert "private" not in json.dumps(error.value.to_dict())


def test_provider_errors_keep_retryability_without_diagnostics(pipeline, context, request_data, monkeypatch):
    def fail(*args):
        raise ProviderUnavailableError("private", retryable=True)

    monkeypatch.setattr(clipping.engine, "analyze_with_ai", fail)
    with pytest.raises(ClipError) as error:
        ClippingEngine().run(request_data, context=context)
    assert error.value.code == "PROVIDER_FAILED" and error.value.stage == "analyze"
    assert error.value.retryable and "private" not in json.dumps(error.value.to_dict())
    assert not pipeline.calls.render


@pytest.mark.parametrize(("code", "hint"), [
    ("output_truncated", "--ai-max-output-tokens"),
    (None, "--ai-chunk-mode auto"),
])
def test_token_failure_reports_safe_recovery_hint(pipeline, context, request_data, monkeypatch, code, hint):
    def fail(*args):
        raise ContextOverflowError("private", code=code)

    monkeypatch.setattr(clipping.engine, "analyze_with_ai", fail)
    with pytest.raises(ClipError) as error:
        ClippingEngine().run(request_data, context=context)
    assert error.value.code == "PROVIDER_FAILED"
    assert hint in str(error.value)
    assert "private" not in json.dumps(error.value.to_dict())
    assert not pipeline.calls.render


def test_two_jobs_do_not_share_files_keys_or_scale(pipeline, context, request_data, monkeypatch):
    monkeypatch.setenv("OSC_VIDEO_SCALE_ALGO", "area")
    original = Path.cwd()
    scales = []
    pipeline.state.on_render = lambda: scales.append(video_scale_algo.get())
    engine = ClippingEngine()
    other = replace(context, job_id="two", environ={"GOOGLE_API_KEY": "other"})
    first = engine.run(request_data, context=context)
    second = engine.run(replace(request_data, video_scale_algo="bilinear"), context=other)
    assert first.manifest_path != second.manifest_path
    for ctx, result, (_, cfg) in zip((context, other), (first, second), pipeline.calls.analyze):
        assert Path(cfg.base_dir) == ctx.job_dir
        assert Path(cfg.file_video_asli).parent == ctx.job_dir
        assert Path(cfg.font_dir).parent == ctx.job_dir
        assert Path(result.clips[0].artifacts["video"]).parent == ctx.outputs_dir
        assert Path(scratch_path(cfg, "h_1.ts")).parent == ctx.job_dir / "tmp"
        assert cfg.api_key_gemini == ctx.environ["GOOGLE_API_KEY"]
    assert scales == ["lanczos", "bilinear"] and video_scale_algo.get() is None
    assert Path.cwd() == original and os.environ["OSC_VIDEO_SCALE_ALGO"] == "area"


def test_process_lock_is_released_after_failure(pipeline, context, request_data):
    def nested_run():
        with pytest.raises(ClipError) as error:
            ClippingEngine().run(request_data, context=replace(context, job_id="two"))
        assert error.value.code == "ENGINE_BUSY" and error.value.retryable
        raise RuntimeError("private")

    pipeline.state.on_download = nested_run
    with pytest.raises(ClipError) as error:
        ClippingEngine().run(request_data, context=context)
    assert error.value.code == "SOURCE_FAILED" and video_scale_algo.get() is None
    pipeline.state.on_download = None
    assert ClippingEngine().run(request_data, context=context).status == "completed"


def test_late_callback_error_includes_only_saved_clips(pipeline, context):
    pipeline.state.clips = [{"rank": 1}, {"rank": 2}]

    def fail(event):
        if event.clip_index == 1:
            raise ValueError("private")

    with pytest.raises(ClipError) as error:
        ClippingEngine().run(ClipRequest(source=pipeline.payload["url"]), context=context, on_progress=fail)
    assert error.value.code == "CALLBACK_FAILED"
    assert "private" not in json.dumps(error.value.to_dict())
    partial = error.value.partial_result
    assert partial.status == "partial" and [c.rank for c in partial.clips] == [1]
    assert len(json.loads(Path(partial.manifest_path).read_text())) == 1


def test_litellm_config_and_credential_are_per_context(request_data, context, monkeypatch):
    from clipping.service import _configure

    monkeypatch.setenv("LITELLM_API_KEY", "process")
    ctx = replace(context, ai_provider="litellm",
                  environ={"LITELLM_MODEL": "openai/test", "LITELLM_API_KEY": "private"})
    cfg = _configure(request_data, ctx)
    assert (cfg.litellm_model, cfg.litellm_api_key) == ("openai/test", "private")
    other = replace(ctx, job_id="two", environ={"LITELLM_MODEL": "openai/other"})
    assert not _configure(request_data, other).litellm_api_key
    assert os.environ["LITELLM_API_KEY"] == "process"


def test_worker_render_settings_restore_process_defaults(pipeline, monkeypatch):
    monkeypatch.setenv("OSC_VIDEO_SCALE_ALGO", "area")
    scales = []
    pipeline.state.on_render = lambda: scales.append(video_scale_algo.get())
    job = pipeline.run(video_scale_algo="bicubic")
    assert job["status"] == "completed"
    _, cfg = pipeline.calls.analyze[0]
    assert Path(cfg.scratch_dir).parent == pipeline.root / "outputs" / job["id"]
    assert scales == ["bicubic"] and video_scale_algo.get() is None
    assert os.environ["OSC_VIDEO_SCALE_ALGO"] == "area"
