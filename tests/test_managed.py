"""Managed HTTP jobs, real SQLite and core, isolated media/provider boundaries."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
from unittest.mock import Mock

from fastapi.testclient import TestClient
import httpx
import pytest

import clipping
from clipping import ClipError, ClipProgress
from web.api.managed import media
from web.api.managed.app import create_app
from web.api.managed.store import Limits


TOKENS = {"alice": "a" * 40, "bob": "b" * 40}
URL = "https://media.example.test/video.mp4?private=secret"
JOBS = "/api/v1/jobs"
UPLOADS = "/api/v1/uploads"


def auth(user="alice", key="request-1"):
    return {"Authorization": "Bearer " + TOKENS[user], "Idempotency-Key": key}


def make_app(root, **options):
    return create_app(root=root, tokens=TOKENS, urls={"alice": [URL]}, **options)


@pytest.fixture
def api(tmp_path, monkeypatch, pipeline):
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-provider-key")
    monkeypatch.setattr(media, "probe", lambda *args: None)
    app = make_app(tmp_path, start_worker=False)
    with TestClient(app, headers=auth()) as client:
        yield client, app.state.store, app.state.worker


def upload(client, data=b"mp4"):
    response = client.post(UPLOADS, headers={"Content-Type": "video/mp4"}, content=data)
    assert response.status_code == 201, response.text
    return response.json()


def submit(client, payload, **options):
    response = client.post(JOBS, json=payload, **options)
    assert response.status_code == 202, response.text
    return response.json()["status_url"]


def test_configuration_fails_closed(tmp_path):
    for tokens in ({}, {"alice": "weak"}, dict.fromkeys(TOKENS, "same" * 10)):
        with pytest.raises(ValueError):
            create_app(root=tmp_path, tokens=tokens)
    with pytest.raises(ValueError):
        create_app(root="relative", tokens=TOKENS)
    with pytest.raises(ValueError):
        create_app(root=Path(__file__).resolve().parents[1] / "docs", tokens=TOKENS)
    for url in ["http://media.test/1", "https://user:p@media.test/", "file:///test.mp4"]:
        with pytest.raises(ValueError):
            create_app(root=tmp_path, tokens=TOKENS, urls={"alice": [url]})


def test_isolation_authentication_and_downloads(api, pipeline):
    client, store, worker = api
    with TestClient(client.app) as anonymous:
        assert anonymous.post(JOBS, json={"url": URL}).status_code == 401
        assert anonymous.get(JOBS + "/unknown").status_code == 401
        assert anonymous.post(UPLOADS, content=b"x").status_code == 401
        assert anonymous.get("/api/jobs").status_code == 404
        assert anonymous.get("/api/settings").status_code == 404
    source = upload(client)
    assert client.post(JOBS, json=source, headers=auth("bob")).status_code == 404
    job = submit(client, source)
    assert client.get(job).json()["status"] == "queued"
    assert not pipeline.calls.render
    assert client.delete(job).status_code == 409
    for method, path in (("GET", job), ("DELETE", job), ("POST", job + "/cancel")):
        assert client.request(method, path, headers=auth("bob")).status_code == 404
    assert client.get(job, headers={"Authorization": "Bearer unknown"}).status_code == 401
    assert worker.step()
    result = client.get(job).json()
    assert result["status"] == "completed", result
    assert result["core_version"] == clipping.__version__
    assert result["progress"] == {"stage": "finalize", "percent": 100}
    assert str(store.root) not in json.dumps(result)
    path = result["clips"][0]["artifacts"]["video"]
    assert client.get(path, headers=auth("bob")).status_code == 404
    assert client.get(path + ".mp4").status_code == 404
    assert client.get(path).content == b"clip"
    assert not list(store.jobs.rglob("attempt-*"))
    assert client.delete(job, headers=auth("bob")).status_code == 404
    assert client.delete(job).status_code == 204
    assert client.get(path).status_code == 404
    assert not list(store.jobs.iterdir())


@pytest.mark.parametrize("option", [
    {"source": "C:/outside.mp4"}, {"upload_filename": "input.mp4"}, {"job_id": "mine"},
    {"owner": "bob"}, {"ai_provider": "vllm"}, {"litellm_api_key": "sensitive"},
    {"base_url": "http://localhost"}, {"work_dir": "/tmp"}, {"max_clips": 8},
    {"max_clips": True}, {"subtitles": "true"}, {"aspect_ratio": "auto"},
    {"url": URL}, {"upload_id": "../x"},
])
def test_rejects_unsafe_or_invalid_options(api, option):
    client, store, worker = api
    response = client.post(JOBS, json={**upload(client), **option})
    assert response.status_code == 422
    assert "sensitive" not in response.text
    assert not worker.step()


def test_idempotency_survives_restart_and_concurrent_requests(api, tmp_path, pipeline):
    client, store, worker = api
    payload = upload(client)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = list(pool.map(lambda _: submit(client, payload), range(6)))
    assert len(set(jobs)) == 1
    assert client.post(JOBS, json={**payload, "max_clips": 2}).status_code == 409
    assert submit(client, payload, headers=auth(key="second")) != jobs[0]
    assert client.post(JOBS, json=payload, headers=auth(key="third")).status_code == 429
    # The same key is independent for a second account.
    bob = client.post(UPLOADS, headers={**auth("bob"), "Content-Type": "video/mp4"}, content=b"b")
    assert submit(client, bob.json(), headers=auth("bob")) != jobs[0]
    # Process stopped after the durable insert, before the first poll.
    new = make_app(tmp_path, start_worker=False)
    with TestClient(new, headers=auth()) as restarted:
        assert submit(restarted, {**payload, "max_clips": 1}) == jobs[0]
        assert new.state.worker.step()
        assert restarted.get(jobs[0]).json()["status"] == "completed"
        assert submit(restarted, payload) == jobs[0]
    assert len(pipeline.calls.analyze) == 1


def test_upload_limits_and_cleanup(tmp_path, monkeypatch):
    app = make_app(tmp_path, limits=Limits(max_bytes=4, max_seconds=2), start_worker=False)
    with TestClient(app, headers=auth()) as client:
        assert client.post(UPLOADS, content=b"x").status_code == 415
        headers = {"Content-Type": "video/mp4"}
        for data, expected in ((b"", 422), (b"12345", 413)):
            assert client.post(UPLOADS, headers=headers, content=data).status_code == expected
        probe = Mock(stdout=b'{"streams":[{"width":20,"height":10,"duration":"3"}],"format":{"duration":"1"}}')
        monkeypatch.setattr(media.subprocess, "run", Mock(return_value=probe))
        assert client.post(UPLOADS, headers=headers, content=b"x").status_code == 413
        probe.stdout = b'{"streams":[]}'
        assert client.post(UPLOADS, headers=headers, content=b"x").status_code == 422
        assert not list(app.state.store.uploads.iterdir())


def test_url_approval_and_transient_source_retries(api, pipeline):
    client, store, worker = api
    for url in ("http://localhost/", URL + "#x", "file:///media.mp4", "https://media.example.test/other"):
        assert client.post(JOBS, json={"url": url}).status_code == 403
    assert client.post(JOBS, json={"url": URL}, headers=auth("bob")).status_code == 403
    job = submit(client, {"url": URL})
    handler = Mock(side_effect=[httpx.Response(503), httpx.Response(200, content=b"video")])
    worker.transport = httpx.MockTransport(handler)
    assert worker.step()
    assert client.get(job).json()["status"] == "queued"
    assert not pipeline.calls.analyze
    store.clock = lambda: time.time() + 5
    assert worker.step()
    assert client.get(job).json()["status"] == "completed"
    assert handler.call_count == 2 and len(pipeline.calls.analyze) == 1
    assert not pipeline.calls.download
    with store.connect() as db:
        dump = str(list(db.iterdump()))
    for secret in (URL, "offline-provider-key", TOKENS["alice"], str(store.root)):
        assert secret not in dump


@pytest.mark.parametrize("code,expected", [(302, "SOURCE_REJECTED"), (403, "SOURCE_REJECTED"),
                                            (200, "SIZE_LIMIT"), (503, "SOURCE_BUSY")])
def test_download_refuses_redirects_oversize_and_exhausted_retries(api, pipeline, code, expected):
    client, store, worker = api
    store.limits = Limits(max_bytes=2, attempts=1)
    job = submit(client, {"url": URL})
    handler = Mock(return_value=httpx.Response(code, headers={"Location": URL}, content=b"abc"))
    worker.transport = httpx.MockTransport(handler)
    worker.step()
    assert client.get(job).json()["error"] == expected
    assert handler.call_count == 1 and not worker.step()
    assert not pipeline.calls.transcribe
    assert not list(store.jobs.rglob("input.mp4"))


def test_cancel_before_claim_and_during_render_keeps_completed_clip(api, pipeline):
    client, store, worker = api
    payload = upload(client)
    first = submit(client, payload)
    assert client.post(first + "/cancel").json()["status"] == "cancelled"
    assert not worker.step()
    second = submit(client, dict(payload, max_clips=2), headers=auth(key="next"))
    pipeline.state.clips = [{"rank": 1}, {"rank": 2}]
    pipeline.state.on_render = lambda: client.post(second + "/cancel")
    worker.step()
    result = client.get(second).json()
    assert result["status"] == "cancelled" and result["cancel_requested"]
    assert pipeline.calls.render == [1]
    assert client.get(result["clips"][0]["artifacts"]["video"]).content == b"clip"


def test_real_worker_returns_id_and_progress_while_render_is_blocked(api, pipeline):
    client, store, worker = api
    started, release = threading.Event(), threading.Event()

    def block():
        started.set()
        assert release.wait(10)

    pipeline.state.on_render = block
    with worker.start():
        try:
            job = submit(client, upload(client))
            assert started.wait(8)
            result = client.get(job).json()
            assert result["status"] == "running" and result["progress"]["stage"] == "render"
            assert 0 < result["progress"]["percent"] < 100
            with pytest.raises(RuntimeError):
                with store.worker_lock():
                    pytest.fail("second worker acquired the lock")
        finally:
            release.set()
    assert client.get(job).json()["status"] == "completed"


def test_expiration_keeps_active_source_and_removes_terminal_files(api):
    client, store, worker = api
    now = [1000]
    store.clock = lambda: now[0]
    payload = upload(client)
    job = submit(client, payload)
    now[0] += store.limits.retention
    store.clean()
    assert client.post(JOBS, json=payload, headers=auth(key="late")).status_code == 404
    worker.step()
    result = client.get(job).json()
    assert result["status"] == "completed"
    path = result["clips"][0]["artifacts"]["video"]
    now[0] += store.limits.retention
    assert client.get(job).status_code == client.get(path).status_code == 404
    store.clean()
    assert not list(store.jobs.iterdir()) and not list(store.uploads.iterdir())


@pytest.mark.parametrize("interruption", ["rendered", "promoted"])
def test_recovery_after_render_does_not_repeat_processing(api, tmp_path, pipeline, monkeypatch, interruption):
    client, store, worker = api
    source = upload(client)
    job = submit(client, source)
    with monkeypatch.context() as patch:
        target, name = (media, "publish") if interruption == "rendered" else (store, "finish")
        patch.setattr(target, name, Mock(side_effect=SystemExit("worker stopped")))
        with pytest.raises(SystemExit):
            worker.step()
    assert client.get(job).json()["status"] == "running"
    app = make_app(tmp_path, start_worker=False)
    with TestClient(app, headers=auth()) as new:
        app.state.store.clean(startup=True)
        assert app.state.worker.step()
        assert not app.state.worker.step()
        assert submit(new, source) == job
        result = new.get(job).json()
        assert result["status"] == "completed"
        assert new.get(result["clips"][0]["artifacts"]["video"]).content == b"clip"
    assert len(pipeline.calls.analyze) == len(pipeline.calls.transcribe) == 1
    assert pipeline.calls.render == [1]
    assert len(list(store.jobs.rglob("*.mp4"))) == 1
    assert not list(store.jobs.rglob("attempt-*"))


def test_retry_only_safe_stages_with_separate_work_dirs(api, monkeypatch):
    client, store, worker = api
    store.limits = Limits(attempts=4)
    attempts = []

    def run(request, *, context, on_progress, **kwargs):
        attempts.append(context.job_dir)
        stage = "configure" if len(attempts) == 1 else "analyze"
        on_progress(ClipProgress(stage, "private"))
        raise ClipError("PROVIDER_FAILED", stage, "private", retryable=True)

    monkeypatch.setattr(worker.engine, "run", run)
    job = submit(client, upload(client))
    assert worker.step()
    store.clock = lambda: time.time() + 5
    assert worker.step()
    result = client.get(job)
    assert result.json()["status"] == "failed"
    assert len(set(attempts)) == 2 and "private" not in result.text
    assert not any(path.exists() for path in attempts)


def test_capacity_applies_across_users_and_key_is_required(api):
    client, store, worker = api
    store.limits = Limits(capacity=1)
    payload = upload(client)
    with TestClient(client.app) as second:
        response = second.post(JOBS, json=payload, headers={"Authorization": auth()["Authorization"]})
        assert response.status_code == 422
    job = submit(client, payload)
    bob = client.post(UPLOADS, headers={**auth("bob"), "Content-Type": "video/mp4"}, content=b"b")
    assert client.post(JOBS, json=bob.json(), headers=auth("bob")).status_code == 429
    assert submit(client, payload) == job
    assert client.post(job + "/cancel").status_code == 200
    assert submit(client, bob.json(), headers=auth("bob")) != job


def test_bounded_upload_and_startup_discards_abandoned_bytes(api, monkeypatch):
    client, store, worker = api
    entered, release = threading.Event(), threading.Event()

    def block(*args):
        entered.set()
        assert release.wait(8)

    monkeypatch.setattr(media, "probe", block)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(upload, client)
        try:
            assert entered.wait(6)
            other = client.post(UPLOADS, headers={"Content-Type": "video/mp4"}, content=b"x")
            assert other.status_code == 429
        finally:
            release.set()
        payload = first.result()
    for suffix in (".part", ".mp4"):
        (store.uploads / ("0" * 32 + suffix)).write_bytes(b"abandoned")
    store.clean(startup=True)
    assert [p.stem for p in store.uploads.iterdir()] == [payload["upload_id"]]


def test_corrupt_result_after_promotion_never_exposes_a_path(api, monkeypatch):
    client, store, worker = api
    job = submit(client, upload(client))
    with monkeypatch.context() as patch:
        patch.setattr(store, "finish", Mock(side_effect=SystemExit))
        with pytest.raises(SystemExit):
            worker.step()
    index, = store.jobs.rglob("index.json")
    receipt = json.loads(index.read_text())
    receipt["clips"][0]["artifacts"]["video"] = str(next(store.uploads.glob("*.mp4")))
    index.write_text(json.dumps(receipt))
    worker.step()
    result = client.get(job).json()
    assert result["status"] == "failed" and result["error"] == "INVALID_ARTIFACT"
    assert not result["clips"]
    assert client.get(job + "/clips/1/video").status_code == 404


def test_bad_delivery_does_not_block_following_job(api, monkeypatch):
    client, store, worker = api
    source = upload(client)
    first = submit(client, source)
    second = submit(client, source, headers=auth(key="next"))
    with monkeypatch.context() as patch:
        patch.setattr(media.shutil, "copyfile", Mock(side_effect=OSError("storage full")))
        worker.step()
    assert client.get(first).json()["error"] == "STORAGE_FAILED"
    assert not list(store.jobs.rglob("attempt-*"))
    assert worker.step()
    assert client.get(second).json()["status"] == "completed"


def test_partial_result_serves_only_verified_and_listed_artifacts(api, pipeline, monkeypatch):
    client, store, worker = api
    pipeline.state.clips = [{"rank": 1}, {"rank": 2}]
    payload = upload(client)
    outside = store.uploads / (payload["upload_id"] + ".mp4")

    def render(rank, clip, ratio, glitch, segments, cfg, encoder, **kwargs):
        output = Path(cfg.outputs_dir)
        (output / "safe.mp4").write_bytes(b"clip")
        (output / "sub.srt").write_bytes(b"caption")
        (output / "image.jpg").write_bytes(b"thumb")
        return dict(rank=rank, status="success", video_exists=True,
                    video_path="safe.mp4" if rank == 1 else str(outside),
                    subtitle_path="sub.srt", thumbnail_path="image.jpg")

    monkeypatch.setattr(clipping.studio, "proses_klip", render)
    job = submit(client, dict(payload, max_clips=2))
    assert worker.step()
    result = client.get(job).json()
    assert result["status"] == "partial"
    clip, = result["clips"]
    assert client.get(clip["artifacts"]["subtitle"]).content == b"caption"
    assert client.get(clip["artifacts"]["thumbnail"]).content == b"thumb"
    assert client.get(job + "/clips/2/video").status_code == 404
    assert client.get(job + "/clips/1/index.json").status_code == 404
    next(store.jobs.rglob("*.mp4")).write_bytes(b"")
    assert client.get(clip["artifacts"]["video"]).status_code == 404


def test_queued_core_version_must_match_and_source_can_be_revoked(api, pipeline):
    client, store, worker = api
    job = submit(client, upload(client))
    with store.connect(write=True) as db:
        db.execute("UPDATE jobs SET core_version='older'")
    worker.step()
    assert client.get(job).json()["error"] == "CORE_VERSION_MISMATCH"
    second = submit(client, {"url": URL}, headers=auth(key="new"))
    worker.sources.clear()
    worker.step()
    assert client.get(second).json()["error"] == "SOURCE_REVOKED"
    assert not pipeline.calls.analyze


def test_ambiguous_inference_interruption_never_repeats_provider(api, pipeline):
    client, store, worker = api
    job = submit(client, upload(client))
    row = store.claim()
    store.progress(row["id"], "analyze", 40)
    assert worker.step()
    assert client.get(job).json()["error"] == "WORKER_INTERRUPTED"
    assert not pipeline.calls.analyze and not worker.step()


def test_startup_recovers_incremental_manifest_without_rerender(api, pipeline, monkeypatch, tmp_path):
    client, store, worker = api
    payload = dict(upload(client), max_clips=2)
    job = submit(client, payload)
    pipeline.state.clips = [{"rank": 1}, {"rank": 2}]
    progress = store.progress

    def stop_after_clip(job_id, stage, percent):
        progress(job_id, stage, percent)
        if stage == "render" and percent > 60:
            raise SystemExit

    monkeypatch.setattr(store, "progress", stop_after_clip)
    with pytest.raises(SystemExit):
        worker.step()
    assert pipeline.calls.render == [1]
    monkeypatch.setenv("OSC_MANAGED_ROOT", str(tmp_path))
    monkeypatch.setenv("OSC_MANAGED_TOKENS", json.dumps(TOKENS))
    monkeypatch.setenv("OSC_MANAGED_LIMITS", '{"max_clips":2}')
    with TestClient(create_app(), headers=auth()) as restarted:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            result = restarted.get(job).json()
            if result["status"] != "running":
                break
            time.sleep(0.05)
        assert result["status"] == "partial" and result["error"] == "WORKER_INTERRUPTED"
        assert restarted.get(result["clips"][0]["artifacts"]["video"]).content == b"clip"
        assert restarted.get(job, headers=auth("bob")).status_code == 404
    assert pipeline.calls.render == [1] and len(pipeline.calls.analyze) == 1


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg and FFprobe required")
def test_real_mp4_upload_render_probe_download(tmp_path, pipeline, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "offline")
    video = tmp_path / "tiny.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=160x90:rate=5:duration=3", "-c:v", "libx264", "-threads", "1",
                    str(video)], check=True, timeout=30)

    def render(rank, clip, ratio, glitch, segments, cfg, encoder, **kwargs):
        path = Path(cfg.outputs_dir) / "short.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-i", cfg.file_video_asli, "-t", "1", "-c:v",
                        "libx264", "-threads", "1", str(path)], check=True, timeout=30)
        return {"rank": rank, "status": "success", "video_exists": True, "video_path": str(path)}

    monkeypatch.setattr(clipping.studio, "proses_klip", render)
    app = make_app(tmp_path, start_worker=False)
    with TestClient(app, headers=auth()) as client:
        assert client.post(UPLOADS, headers={"Content-Type": "video/mp4"}, content=b"bad").status_code == 422
        job = submit(client, upload(client, video.read_bytes()))
        app.state.worker.step()
        result = client.get(job).json()
        assert result["status"] == "completed", result
        download = client.get(result["clips"][0]["artifacts"]["video"])
        assert download.status_code == 200
        exported = tmp_path / "download.mp4"
        exported.write_bytes(download.content)
        media.check_source(exported, Limits(max_seconds=2))
