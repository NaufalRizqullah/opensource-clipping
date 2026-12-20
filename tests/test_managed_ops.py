"""Offline operations drills. Use temporary accounts, storage and synthetic sources only."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

import clipping
from clipping import ClipError, ClipProgress
from web.api.managed import media, ops, telemetry
from web.api.managed.app import create_app
from web.api.managed.store import Limits


TOKEN = "offline-operator-test-token-" + "x" * 16
AUTH = {"Authorization": "Bearer " + TOKEN}
JOBS = "/api/v1/jobs"
SANDBOX = {
    "accounts": {"test": {"channel": "saas", "max_seconds": 900}},
    "grants": [{"owner": "test", "event_id": "trial", "credits": 100}],
    "rates": {"worker_second": 1000, "gpu_second": 0, "input_1k": 0, "output_1k": 0,
              "storage_gib_day": 0, "transfer_gib": 0},
}


def managed(root, **kwargs):
    return create_app(root=root, tokens={"test": TOKEN}, sandbox=SANDBOX, start_worker=False, **kwargs)


def upload(client, data=b"video"):
    response = client.post("/api/v1/uploads", headers={"Content-Type": "video/mp4"}, content=data)
    assert response.status_code == 201
    return response.json()


def enqueue(client, source, key="private-request"):
    response = client.post(JOBS, json=source, headers={"Idempotency-Key": key})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def credits(client):
    account = client.get(JOBS).json()["quota"]["credits"]
    return account["available"], account["reserved"], account["spent"]


@pytest.fixture
def system(tmp_path, pipeline, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")
    monkeypatch.setattr(media, "probe", lambda path, max_seconds=None: 3000)
    app = managed(tmp_path)
    with TestClient(app, headers=AUTH) as client:
        yield client, app.state.store, app.state.worker


def test_trace_timings_privacy_retry_and_expiry(system, tmp_path, monkeypatch):
    client, store, worker = system
    now = [int(time.time())]
    store.clock = lambda: now[0]
    job = enqueue(client, upload(client))
    now[0] += 3
    secret = "private transcript and credentials"

    def fail(*args, on_progress, **kwargs):
        on_progress(ClipProgress("configure", secret, 0))
        raise ClipError("ENGINE_BUSY", "configure", secret, retryable=True)

    with monkeypatch.context() as patch:
        patch.setattr(worker.engine, "run", fail)
        assert worker.step()
    now[0] += 2
    assert worker.step()
    result = ops.trace(tmp_path, job)
    assert result["id"] == job and result["core_version"] == clipping.__version__
    first, second = result["attempts"]
    assert (first["queue_ms"], second["queue_ms"]) == (3000, 2000)
    assert first["outcome"] == "retry" and second["outcome"] == "completed"
    assert set(second["stage_ms"]) == telemetry.STAGES - {"queue"}
    assert all(value >= 0 for value in second["stage_ms"].values())
    assert second["source_ms"] == 3000 and result["sandbox_cost"] >= 0
    assert credits(client) == (99, 0, 1)
    command = [sys.executable, "-m", "web.api.managed.ops", "trace", str(tmp_path), job]
    out = subprocess.check_output(command, timeout=20, text=True)
    assert json.loads(out) == result
    for value in (secret, TOKEN, "private-request", "transcript", str(tmp_path), "owner"):
        assert value not in out
    assert client.delete(JOBS + "/" + job).status_code == 204
    with pytest.raises(ValueError):
        ops.trace(tmp_path, job)
    store.clean()
    with store.connect() as db:
        assert not db.execute("SELECT 1 FROM job_attempts").fetchone()
    assert credits(client) == (99, 0, 1)


def test_unknown_stage_and_error_cannot_record_secrets(system, tmp_path, monkeypatch):
    client, store, worker = system
    secret = "do-not-record-this"

    def fail(*args, on_progress, **kwargs):
        on_progress(ClipProgress(secret, secret, secret))
        raise ClipError(secret, secret, secret, retryable=True)

    monkeypatch.setattr(worker.engine, "run", fail)
    monkeypatch.setattr(telemetry, "resident_bytes", lambda: None)
    job = enqueue(client, upload(client))
    assert worker.step()
    trace = ops.trace(tmp_path, job)
    assert trace["status"] == "failed" and trace["stage"] == "unknown"
    assert trace["attempts"][0]["peak_rss_bytes"] is None
    assert secret not in json.dumps(trace)
    assert secret.encode() not in (store.root / "jobs.sqlite3").read_bytes()
    assert credits(client) == (100, 0, 0)


def test_snapshot_recovers_database_sources_results_and_credits(system, tmp_path, pipeline, monkeypatch):
    client, store, worker = system
    source = upload(client)
    done = enqueue(client, source)
    queued = enqueue(client, source, "second")
    assert worker.step()
    assert credits(client) == (98, 1, 1)
    snapshot, recovered = tmp_path / "snapshot", tmp_path / "recovered"
    (store.uploads / "abandoned.part").write_bytes(b"private")
    with store.worker_lock(), pytest.raises(RuntimeError):
        ops.backup(tmp_path, snapshot)
    assert not snapshot.exists()
    with monkeypatch.context() as patch:
        patch.setattr("web.api.managed.store.__file__", str(tmp_path / "web/api/managed/store.py"))
        (tmp_path / "docs").mkdir()
        with pytest.raises(ValueError, match="public"):
            ops.backup(tmp_path, tmp_path / "docs/private-snapshot")
    assert ops.backup(tmp_path, snapshot) == {"verified_files": 4}
    assert not list(snapshot.rglob("*.part"))
    # Simulate loss of the live database in this isolated test only.
    (store.root / "jobs.sqlite3").write_bytes(b"damaged")
    assert ops.restore(snapshot, recovered) == {"verified_files": 4}
    with pytest.raises(ValueError):
        ops.restore(snapshot, recovered)
    restored = managed(recovered)
    with TestClient(restored, headers=AUTH) as other:
        assert enqueue(other, source) == done
        assert enqueue(other, source, "second") == queued
        assert credits(other) == (98, 1, 1)
        result = other.get(JOBS + "/" + done).json()
        assert other.get(result["clips"][0]["artifacts"]["video"]).content == b"clip"
        assert restored.state.worker.step() and not restored.state.worker.step()
        assert other.get(JOBS + "/" + queued).json()["status"] == "completed"
        assert credits(other) == (98, 0, 2)
        assert other.get(JOBS).json()["quota"]["used"] == 2
    assert len(pipeline.calls.analyze) == 2


@pytest.mark.parametrize("damage", ["database", "result", "missing", "inventory"])
def test_restore_never_publishes_a_damaged_snapshot(system, tmp_path, damage):
    client, _, worker = system
    enqueue(client, upload(client))
    worker.step()
    snapshot, target = tmp_path / "snapshot", tmp_path / "new"
    ops.backup(tmp_path, snapshot)
    if damage == "database":
        (snapshot / "jobs.sqlite3").write_bytes(b"bad")
    elif damage == "missing":
        next((snapshot / "uploads").glob("*.mp4")).unlink()
    elif damage == "inventory":
        path = snapshot / "snapshot.json"
        manifest = json.loads(path.read_text())
        manifest["sha256"]["../foreign"] = "0" * 64
        path.write_text(json.dumps(manifest))
    else:
        next((snapshot / "jobs").rglob("*.mp4")).write_bytes(b"changed")
    with pytest.raises(ValueError):
        ops.restore(snapshot, target)
    assert not target.exists()
    assert not list(tmp_path.glob(".osc-copy-*"))


def test_expired_and_interrupted_jobs_block_new_snapshot(system, tmp_path):
    client, store, worker = system
    job = enqueue(client, upload(client))
    assert store.claim()["id"] == job
    with pytest.raises(ValueError, match="Reconcile"):
        ops.backup(tmp_path, tmp_path / "snapshot")
    store.progress(job, "analyze", 40)
    worker.step()
    # A crash between logical deletion and the physical cleanup sweep.
    store.owned("test", job, action="delete")
    with pytest.raises(ValueError, match="cleanup"):
        ops.backup(tmp_path, tmp_path / "snapshot")
    store.clean()
    ops.backup(tmp_path, tmp_path / "snapshot")
    assert not (tmp_path / "snapshot/jobs").exists()
    assert credits(client) == (100, 0, 0)


def test_abrupt_process_exit_during_settlement_is_recoverable(system, tmp_path, monkeypatch):
    client, store, worker = system
    source = upload(client)
    job = enqueue(client, source)
    # Kill only our disposable child, after SQLite has written the settlement
    # but before commit. The promoted media is already durable.
    child = """
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
from web.api.managed import media
from web.api.managed.app import create_app
from clipping import ClipProgress
app = create_app(root=Path(sys.argv[1]), tokens={"test": "f" * 40},
                 sandbox=json.loads(sys.argv[2]), start_worker=False)
store, worker = app.state.store, app.state.worker
media.probe = lambda *args: 3000
def run(request, *, context, on_progress, **kwargs):
    on_progress(ClipProgress("render", "no transcript stored", 70))
    outputs = context.job_dir / "outputs"
    outputs.mkdir(parents=True)
    (outputs / "cut.mp4").write_bytes(b"saved result")
    clip = SimpleNamespace(rank=1, artifacts={"video": "cut.mp4"})
    return SimpleNamespace(clips=[clip], status="completed", metrics={})
worker.engine.run = run
finish = store.billing.finish
def crash(*args):
    finish(*args)
    os._exit(87)
store.billing.finish = crash
with store.worker_lock():
    worker.step()
"""
    proc = subprocess.run([sys.executable, "-B", "-c", child, str(tmp_path), json.dumps(SANDBOX)],
                          timeout=25)
    assert proc.returncode == 87
    assert store.running()["id"] == job and credits(client) == (99, 1, 0)
    monkeypatch.setattr(worker.engine, "run", Mock(side_effect=AssertionError("unexpected replay")))
    with store.worker_lock():
        store.clean(startup=True)
        assert worker.step() and not worker.step()
    worker.engine.run.assert_not_called()
    assert enqueue(client, source) == job
    status = client.get(JOBS + "/" + job).json()
    assert status["status"] == "completed"
    assert client.get(status["clips"][0]["artifacts"]["video"]).content == b"saved result"
    assert credits(client) == (99, 0, 1)
    attempt, = ops.trace(tmp_path, job)["attempts"]
    assert attempt["recovered"] and attempt["last_stage"] == "render"
    assert attempt["peak_rss_bytes"] is attempt["stage_ms"] is None


def test_graceful_shutdown_finishes_only_the_active_job(system, pipeline):
    client, store, worker = system
    source = upload(client)
    first, second = (enqueue(client, source, key) for key in ("active", "queued"))
    rendering = threading.Event()

    def wait_for_shutdown():
        rendering.set()
        assert worker.stop.wait(8)

    pipeline.state.on_render = wait_for_shutdown
    with worker.start():
        assert rendering.wait(8)
    assert store.owned("test", first)["status"] == "completed"
    assert store.owned("test", second)["status"] == "queued"
    assert credits(client) == (98, 1, 1)
    pipeline.state.on_render = None
    assert worker.step() and not worker.step()
    assert credits(client) == (98, 0, 2)


def test_incompatible_start_preserves_queue_for_rollback(system, monkeypatch):
    client, store, worker = system
    job = enqueue(client, upload(client))
    with monkeypatch.context() as newer:
        newer.setattr("web.api.managed.store.__version__", "99.0.0")
        with pytest.raises(RuntimeError, match="different core"):
            with worker.start():
                pytest.fail("incompatible worker started")
    assert store.owned("test", job)["attempt"] == 0
    assert credits(client) == (99, 1, 0)
    with worker.start():
        deadline = time.monotonic() + 10
        while store.owned("test", job)["status"] != "completed" and time.monotonic() < deadline:
            time.sleep(0.03)
    assert store.owned("test", job)["status"] == "completed"
    assert credits(client) == (99, 0, 1)


def test_queue_pressure_and_disk_error_do_not_lose_next_job(system, monkeypatch):
    client, store, worker = system
    store.limits = Limits(capacity=2)
    source = upload(client)
    first, second = [enqueue(client, source, key) for key in ("one", "two")]
    assert client.post(JOBS, json=source, headers={"Idempotency-Key": "three"}).status_code == 429
    assert credits(client) == (98, 2, 0)
    with monkeypatch.context() as full:
        full.setattr(media.shutil, "copyfile", Mock(side_effect=OSError(28, "No space")))
        assert worker.step()
    assert store.owned("test", first)["error"] == "STORAGE_FAILED"
    assert worker.step() and store.owned("test", second)["status"] == "completed"
    assert credits(client) == (99, 0, 1)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_cpu_queue_over_three_source_lengths(tmp_path, pipeline, monkeypatch):
    """Small repeatable burst, deliberately no downloads, model loading or GPU."""
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")
    durations = (3, 90, 900)
    app = managed(tmp_path, limits=Limits(per_owner=6, capacity=6))
    worker = app.state.worker
    rows = []
    jobs = []

    def ffmpeg(output, *args):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *args, "-c:v", "libx264",
                        "-threads", "1", "-preset", "ultrafast", str(output)], check=True, timeout=60)

    def render(rank, clip, ratio, glitch, segments, cfg, encoder, **kwargs):
        output = Path(cfg.outputs_dir) / "last.mp4"
        # Output-side seek decodes through the synthetic video before cutting.
        ffmpeg(output, "-threads", "1", "-i", cfg.file_video_asli, "-ss", str(seconds - 1), "-t", "1")
        return {"rank": rank, "status": "success", "video_exists": True, "video_path": str(output)}

    monkeypatch.setattr(clipping.studio, "proses_klip", render)
    with TestClient(app, headers=AUTH) as client:
        sources = {}
        for duration in durations:
            output = tmp_path / f"{duration}.mp4"
            ffmpeg(output, "-f", "lavfi", "-i", f"testsrc2=size=160x90:rate=2:duration={duration}")
            sources[duration] = upload(client, output.read_bytes())
        for index, duration in enumerate(durations * 2):
            jobs.append((enqueue(client, sources[duration], str(index)), duration))
        for job, seconds in jobs:
            assert worker.step()
            job_trace = ops.trace(tmp_path, job)
            attempt, = job_trace["attempts"]
            rows.append({"seconds": seconds, "status": job_trace["status"],
                         "cost": job_trace["sandbox_cost"], **attempt})
        assert not worker.step()
        print("CAPACITY", json.dumps(rows))
        for row in rows:
            assert row["status"] == "completed" and row["source_ms"] == row["seconds"] * 1000
            assert row["stage_ms"]["render"] > 0 and row["cost"] > 0
            assert row["queue_ms"] >= 0
            if sys.platform == "win32" or sys.platform.startswith("linux"):
                assert row["peak_rss_bytes"] > 0
        assert credits(client) == (64, 0, 36)
