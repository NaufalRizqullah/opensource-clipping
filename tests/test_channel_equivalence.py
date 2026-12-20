"""Tahap 2 — CLI, Python API and Studio share the same pipeline exactly once.

All expensive work is faked by the ``pipeline`` fixture: no model, GPU,
download, paid API or real renderer is involved.
"""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import clipping
from clipping import ClippingEngine
from clipping.config import build_config
import main
from web.api import config_adapter, store, worker


URL = "https://example.test/video"


def test_cli_render_crash_preserves_source_even_after_one_saved_clip(pipeline, monkeypatch):
    monkeypatch.chdir(pipeline.root)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    pipeline.state.clips = [{"rank": 1}, {"rank": 2}]
    cfg = build_config(["--url", URL, "--cleanup-source"])

    def crash_on_second():
        if len(pipeline.calls.render) == 2:
            raise RuntimeError("render interrupted")

    pipeline.state.on_render = crash_on_second
    with pytest.raises(clipping.ClipError) as error:
        main._run_single_url(cfg, URL, "test")
    assert error.value.code == "RENDER_FAILED"
    assert [clip.rank for clip in error.value.partial_result.clips] == [1]
    assert Path(cfg.file_video_asli).read_bytes() == b"video"


@pytest.mark.parametrize("mixed", [True, False])
def test_worker_hides_output_rejected_by_engine(pipeline, mixed):
    pipeline.state.clips = [{"rank": 1}, {"rank": 2}] if mixed else [{"rank": 1}]
    pipeline.state.results = [
        {"rank": 1, "video_path": "missing.mp4", "video_exists": True, "status": "success"}
    ]
    if mixed:
        pipeline.state.results.append(
            {"rank": 2, "video_path": "clip #2.mp4", "video_exists": True, "status": "success"}
        )
    job = pipeline.run()
    assert job["status"] == "failed"
    assert [clip.rank for clip in job["clips"]] == ([2] if mixed else [])


def _run_channel(pipeline, monkeypatch, channel):
    """Return status and manifest rows from one of the three public channels."""
    payload = dict(pipeline.payload)
    if channel == "cli":
        monkeypatch.chdir(pipeline.root)
        monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
        cfg = build_config(["--url", URL])
        rows = main._run_single_url(cfg, URL, "test")
        return "completed", rows

    if channel == "service":
        job_id = "service-test"
        cfg = config_adapter.build_config_from_payload(
            payload, job_id, env_overrides=worker._settings_env,
        )
        request, context = config_adapter.build_job_inputs(
            payload, job_id, cfg=cfg, settings_env=worker._settings_env, cookies="",
        )
        result = ClippingEngine().run(request, context=context)
        rows = json.loads((Path(cfg.outputs_dir) / "render_manifest.json").read_text(encoding="utf-8"))
        return result.status, rows

    job_id = store.create_job(config=payload)
    worker._run_pipeline_sync(job_id, payload)
    job = store.get_job(job_id)
    rows = json.loads(
        (pipeline.root / "outputs" / job_id / "render_manifest.json").read_text(encoding="utf-8")
    )
    return job["status"], rows


@pytest.mark.parametrize("channel", ["cli", "service", "worker"])
def test_all_channels_run_expensive_stages_once(pipeline, monkeypatch, channel):
    status, rows = _run_channel(pipeline, monkeypatch, channel)

    assert status == "completed"
    assert len(rows) == 1 and rows[0]["status"] == "success"
    assert Path(rows[0]["video_path"]).read_bytes() == b"clip"
    assert len(pipeline.calls.download) == 1
    assert len(pipeline.calls.transcribe) == 1
    assert len(pipeline.calls.analyze) == 1
    assert pipeline.calls.render == [1]


def test_cli_batch_continues_after_failure_and_reuses_whisper(pipeline, monkeypatch):
    monkeypatch.chdir(pipeline.root)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    model = object()
    monkeypatch.setitem(
        sys.modules, "faster_whisper",
        SimpleNamespace(WhisperModel=lambda *args, **kwargs: model),
    )
    monkeypatch.setattr(main, "whisper_runtime_compute_type", lambda *args: "int8")

    attempts = []

    def flaky_analyze(*args):
        attempts.append(args)
        if len(attempts) == 1:
            raise RuntimeError("synthetic batch failure")
        return pipeline.state.clips

    monkeypatch.setattr(clipping.engine, "analyze_with_ai", flaky_analyze)
    urls = ["https://example.test/first", "https://example.test/second"]
    monkeypatch.setattr(sys, "argv", ["main.py", "--url", *urls])
    main.main()

    batch = json.loads((pipeline.root / "outputs" / "batch_manifest.json").read_text(encoding="utf-8"))
    assert [entry["status"] for entry in batch["results"]] == ["failed", "success"]
    assert len(pipeline.calls.download) == 2
    assert len(pipeline.calls.transcribe) == 2
    assert all(call["whisper_model_instance"] is model for call in pipeline.calls.transcribe)
    assert pipeline.calls.render == [1]
    for entry in batch["results"]:
        assert (Path(entry["output_dir"]) / "video_asli.mp4").read_bytes() == b"video"


def test_cli_keeps_reuse_cleanup_cookie_and_voiceover_options(pipeline, monkeypatch):
    monkeypatch.chdir(pipeline.root)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    cookie = pipeline.root / "cookies.txt"
    cookie.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    args = [
        "--url", URL, "--yt-cookies", str(cookie), "--voiceover",
        "--voiceover-voice", "id-ID-ArdiNeural",
    ]
    cfg = build_config(args)
    request, context = main._job_inputs(cfg, URL, "cli-options")
    assert context.config_override.voiceover is True
    assert context.config_override.voiceover_voice == "id-ID-ArdiNeural"
    assert request.subtitles is True

    main._run_single_url(cfg, URL, "test")
    assert pipeline.calls.download[-1]["yt_cookies"] == str(cookie)

    source = pipeline.root / "previous" / "source.mp4"
    source.parent.mkdir()
    source.write_bytes(b"reused")
    reuse_cfg = build_config(["--url", URL, "--reuse-source-video", str(source)])
    manifest = main._run_single_url(reuse_cfg, URL, "test")
    assert len(manifest) == 1
    assert source.read_bytes() == b"reused"
    assert len(pipeline.calls.download) == 1  # only the first run downloaded

    cleanup_cfg = build_config(["--url", URL, "--cleanup-source"])
    assert len(main._run_single_url(cleanup_cfg, URL, "test")) == 1
    assert not (pipeline.root / "video_asli.mp4").exists()


def test_studio_upload_and_reuse_use_prepared_source_without_download(pipeline):
    upload = pipeline.root / "uploads" / "source.mp4"
    upload.parent.mkdir()
    upload.write_bytes(b"original")
    payload = dict(pipeline.payload, url=None, upload_filename=upload.name)
    job_id = store.create_job(config=payload)
    worker._run_pipeline_sync(job_id, payload)
    job = store.get_job(job_id)
    assert job["status"] == "completed"
    assert upload.read_bytes() == b"original"

    reused_id = "reused-job"
    original_url = "https://original.test/video"
    previous = pipeline.root / "outputs" / reused_id / "video_asli.mp4"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"saved source")
    store.create_job(job_id=reused_id, url=original_url, config={"url": original_url})
    worker._run_pipeline_sync(reused_id, {**pipeline.payload, "url": None})

    rows = json.loads(
        (pipeline.root / "outputs" / reused_id / "render_manifest.json").read_text(encoding="utf-8")
    )
    assert rows[0]["source_url"] == original_url
    assert store.get_job(reused_id)["status"] == "completed"
    assert pipeline.calls.download == []
    assert len(pipeline.calls.transcribe) == 2
    assert pipeline.calls.render == [1, 1]
