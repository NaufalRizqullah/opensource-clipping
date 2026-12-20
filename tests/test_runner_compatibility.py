"""Characterize the existing runner and Studio worker before sharing their orchestration."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import clipping
from clipping.providers.base import ProviderConfigError
from web.api import config_adapter, store, worker


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    # Keep imports bound to the test doubles local to this test.
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(pipeline, channel, *, cached_clips=None, **options):
    """Give each entry point the same settings and a fresh output directory."""
    payload = {**pipeline.payload, **options}
    job_id = store.create_job(config=payload)
    if cached_clips is not None:
        cache = manifest_path(pipeline, job_id).with_name("gemini_response.json")
        cache.parent.mkdir(parents=True)
        cache.write_text(json.dumps(cached_clips), encoding="utf-8")
    if channel == "worker":
        worker._run_pipeline_sync(job_id, payload)
        return store.get_job(job_id)

    cfg = config_adapter.build_config_from_payload(payload, job_id, env_overrides=worker._settings_env)
    if payload.get("upload_filename"):
        cfg.reuse_source_video = cfg.file_video_asli
    runner = load_module("clipping._offline_runner", ROOT / "clipping/runner.py")
    model = object()
    result = runner.run_pipeline(cfg, whisper_model_instance=model)
    assert pipeline.calls.transcribe[-1]["whisper_model_instance"] is model
    assert result == json.loads(manifest_path(pipeline, job_id).read_text(encoding="utf-8"))
    assert all(row["source_url"] == payload.get("url") for row in result)
    return {"id": job_id, "manifest": result}


def manifest_path(pipeline, job_id):
    return pipeline.root / "outputs" / job_id / "render_manifest.json"


@pytest.mark.parametrize("channel", ["runner", "worker"])
@pytest.mark.parametrize("source", ["url", "local", "cached"])
def test_success_and_skipped_work(pipeline, channel, source):
    options = {}
    if source == "local":
        video = pipeline.root / "uploads" / "source.mp4"
        video.parent.mkdir()
        video.write_bytes(b"original")
        options.update(url=None, upload_filename=video.name)
    if source == "cached":
        options.update(load_gemini_json=True, cached_clips=[{"rank": 1}])

    result = run(pipeline, channel, **options)
    rows = json.loads(manifest_path(pipeline, result["id"]).read_text(encoding="utf-8"))
    assert [row["status"] for row in rows] == ["success"]
    assert Path(rows[0]["video_path"]).read_bytes() == b"clip"
    assert len(pipeline.calls.download) == (0 if source == "local" else 1)
    assert len(pipeline.calls.analyze) == (0 if source == "cached" else 1)
    assert len(pipeline.calls.transcribe) == 1
    assert pipeline.calls.render == [1]
    if source == "local":
        assert video.read_bytes() == b"original"
    if channel == "worker":
        assert result["status"] == "completed"
        assert [clip.rank for clip in result["clips"]] == [1]


@pytest.mark.parametrize("channel", ["runner", "worker"])
def test_mixed_manifest_keeps_failed_row_but_only_success_can_upload(pipeline, channel, monkeypatch):
    fixture = ROOT / "tests/fixtures/runner_manifest.json"
    pipeline.state.results = json.loads(fixture.read_text(encoding="utf-8"))
    pipeline.state.clips = [{"rank": 2}, {"rank": 1}]
    result = run(pipeline, channel)
    assert pipeline.calls.render == [1, 2]
    path = manifest_path(pipeline, result["id"])
    if channel == "worker":
        assert result["status"] == "failed"
        assert [clip.rank for clip in result["clips"]] == [1]

    # Exercise both real manifest readers without SDKs, credentials or upload requests.
    monkeypatch.chdir(path.parent)
    for name, symbol in [
        ("google.auth.transport.requests", "Request"), ("google.oauth2.credentials", "Credentials"),
        ("googleapiclient.discovery", "build"), ("googleapiclient.errors", "HttpError"),
        ("googleapiclient.http", "MediaFileUpload"), ("requests", "post"),
    ]:
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**{symbol: None}))
    for package in ("extension/uploader/youtube", "extension/uploader/facebook"):
        uploader = load_module(package, ROOT / package / "uploader.py")
        rows = uploader.load_json_file(path)
        assert [(r["rank"], r["status"]) for r in rows] == [(1, "success"), (2, "failed")]
        assert all(Path(r["video_path"]).is_file() for r in rows)
        assert [r["rank"] for r in uploader.get_upload_candidates(rows)] == [1]


def test_no_highlights_is_empty_for_runner_and_failure_for_studio(pipeline):
    pipeline.state.clips = []
    assert run(pipeline, "runner")["manifest"] == []
    job = run(pipeline, "worker")
    assert job["status"] == "failed" and job["clips"] == []
    assert "tidak menghasilkan klip" in job["error"]
    assert not manifest_path(pipeline, job["id"]).exists()
    assert pipeline.calls.render == []


def test_missing_cache_stops_before_download_and_inference(pipeline):
    with pytest.raises(ProviderConfigError, match="Cached AI JSON"):
        run(pipeline, "runner", load_gemini_json=True)
    job = run(pipeline, "worker", load_gemini_json=True)
    assert job["status"] == "failed" and "Cached AI JSON" in job["error"]
    assert pipeline.calls.download == pipeline.calls.analyze == pipeline.calls.render == []


def test_provider_exception_propagates_to_runner_and_fails_studio_job(pipeline, monkeypatch):
    def fail(*args):
        raise RuntimeError("synthetic provider failure")

    monkeypatch.setattr(clipping.engine, "analyze_with_ai", fail)
    with pytest.raises(RuntimeError, match="synthetic provider failure"):
        run(pipeline, "runner")
    job = run(pipeline, "worker")
    assert job["status"] == "failed" and "synthetic provider failure" in job["error"]
    assert job["clips"] == [] and pipeline.calls.render == []
