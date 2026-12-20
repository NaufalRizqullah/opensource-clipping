"""Managed Studio session, private history, quota and offline browser pilot."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
import httpx
import pytest

from web.api.managed import media, sessions
from web.api.managed.app import create_app
from web.api.managed.store import Limits


TOKENS = {"alice": "a" * 40, "bob": "b" * 40}
BASE = "/api/v1"
SESSION = BASE + "/session"
JOBS = BASE + "/jobs"


def login(client, owner="alice"):
    response = client.post(SESSION, headers={"Authorization": "Bearer " + TOKENS[owner]})
    assert response.status_code == 200
    client.headers["X-Studio-Session"] = response.json()["nonce"]
    return response


def upload(client):
    result = client.post(BASE + "/uploads", content=b"test", headers={"Content-Type": "video/mp4"})
    assert result.status_code == 201
    return result.json()


def submit(client, source, key="one"):
    return client.post(JOBS, json=source, headers={"Idempotency-Key": key})


@pytest.fixture
def studio(tmp_path, monkeypatch, pipeline):
    monkeypatch.setenv("GOOGLE_API_KEY", "offline")
    monkeypatch.setattr(media, "probe", lambda *args: None)
    return create_app(root=tmp_path, tokens=TOKENS, limits=Limits(daily_jobs=2), start_worker=False)


def test_session_cookie_revocation_nonce_and_expiry(studio, monkeypatch):
    with TestClient(studio, base_url="https://studio.test") as client:
        assert client.get(SESSION).status_code == 401
        assert client.post(SESSION, headers={"Authorization": "Bearer invalid"}).status_code == 401
        response = login(client)
        cookie = response.headers["set-cookie"].lower()
        assert all(part in cookie for part in ("httponly", "samesite=strict", "secure", "path=/api/v1"))
        assert TOKENS["alice"] not in cookie + response.text
        assert response.json()["owner"] == "alice"
        assert "no-store" in response.headers["cache-control"]
        assert client.get(SESSION).json() == response.json()
        key = client.cookies.get(sessions.COOKIE)
        nonce = client.headers.pop("X-Studio-Session")
        assert client.delete(SESSION).status_code == 403
        assert client.post(BASE + "/uploads", content=b"no").status_code == 403
        client.headers["X-Studio-Session"] = nonce
        assert client.get(JOBS, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.delete(SESSION).status_code == 204
        assert client.get(JOBS, headers={"Cookie": sessions.COOKIE + "=" + key}).status_code == 401
        monkeypatch.setattr(sessions, "LIFETIME", -1)
        login(client)
        assert client.get(SESSION).status_code == 401


def test_history_preview_and_owner_switch(studio):
    with TestClient(studio) as client:
        first = login(client).json()
        source = upload(client)
        job = submit(client, source).json()["status_url"]
        assert studio.state.worker.step()
        second = submit(client, source, "two").json()["status_url"]
        data = client.get(JOBS + "?limit=1").json()
        assert data["has_more"] and data["jobs"][0]["id"] == second.split("/")[-1]
        page = client.get(JOBS + "?offset=1").json()
        assert not page["has_more"]
        completed, = page["jobs"]
        assert completed["created_at"] <= completed["started_at"] <= completed["finished_at"]
        assert completed["status"] == "completed"
        path = completed["clips"][0]["artifacts"]["video"]
        assert client.get(path).headers["content-disposition"].startswith("attachment")
        part = client.get(path + "?preview=true", headers={"Range": "bytes=0-2"})
        assert part.status_code == 206 and part.content == b"cli"
        assert part.headers["content-disposition"].startswith("inline")
        assert "upload_id" not in str(page) and "request" not in completed
        login(client, "bob")
        assert client.get(JOBS).json()["jobs"] == []
        assert client.get(JOBS, headers={"X-Studio-Session": first["nonce"]}).status_code == 403
        assert client.get(path + "?preview=true").status_code == 404
        assert client.delete(job).status_code == 404
        assert client.post(second + "/cancel").status_code == 404
        assert client.get(SESSION).json()["quota"]["used"] == 0


def test_daily_limit_survives_delete_restart_and_resets_utc(studio, tmp_path):
    now = [86500]
    studio.state.store.clock = lambda: now[0]
    with TestClient(studio) as client:
        login(client)
        source = upload(client)
        first = submit(client, source)
        path = first.json()["status_url"]
        assert submit(client, source).json() == first.json()
        assert submit(client, dict(source, max_clips=2)).status_code == 409
        assert client.get(SESSION).json()["quota"]["used"] == 1
        client.post(path + "/cancel")
        client.delete(path)
        assert submit(client, source, "two").status_code == 202
    new = create_app(root=tmp_path, tokens=TOKENS, limits=Limits(daily_jobs=2), start_worker=False)
    new.state.store.clock = lambda: now[0]
    with TestClient(new) as client:
        login(client)
        quota = client.get(SESSION).json()["quota"]
        assert quota == {"used": 2, "limit": 2, "resets_at": 172800}
        assert submit(client, source, "two").status_code == 202
        assert submit(client, source, "three").json()["detail"] == "DAILY_LIMIT"
        assert client.get(JOBS).json()["quota"] == quota
        assert len(client.get(JOBS).json()["jobs"]) == 1
        now[0] = 172800
        assert submit(client, source, "three").status_code == 202
        assert client.get(JOBS).json()["quota"]["used"] == 1


def test_daily_limit_is_atomic_for_cookie_and_bearer(studio):
    with TestClient(studio) as client:
        login(client)
        source = upload(client)
        studio.state.store.limits = Limits(daily_jobs=1)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(submit, client, source)
            b = pool.submit(client.post, JOBS, json=source, headers={
                "Authorization": "Bearer " + TOKENS["alice"], "Idempotency-Key": "other",
            })
            responses = [a.result(), b.result()]
        assert sorted(r.status_code for r in responses) == [202, 429]
        assert client.get(SESSION).json()["quota"]["used"] == 1
        assert len(client.get(JOBS).json()["jobs"]) == 1


def test_migrate_existing_queue_and_keep_history(tmp_path):
    storage = tmp_path / "managed-v1"
    storage.mkdir()
    with sqlite3.connect(storage / "jobs.sqlite3") as db:
        db.execute("""CREATE TABLE jobs (id TEXT PRIMARY KEY, owner TEXT, idem TEXT, request TEXT,
            upload TEXT, core_version TEXT, status TEXT, stage TEXT, percent REAL, attempt INTEGER,
            cancel INTEGER, due REAL, clips TEXT, error TEXT, expires REAL, UNIQUE(owner, idem))""")
        db.execute("""INSERT INTO jobs VALUES ('previous','alice','one',?,NULL,'old','queued','queue',
                   0,0,0,123,'[]',NULL,NULL)""", ('{"max_clips":1,"aspect_ratio":"9:16"}',))
    db.close()
    for _ in range(2):
        with TestClient(create_app(root=tmp_path, tokens=TOKENS, start_worker=False)) as client:
            login(client)
            job, = client.get(JOBS).json()["jobs"]
            assert job["id"] == "previous" and job["created_at"] == 123
            assert job["started_at"] is None and job["finished_at"] is None


def test_studio_assets_are_local_and_do_not_expose_legacy_settings(studio):
    with TestClient(studio) as client:
        page = client.get("/")
        assert page.url.path == "/studio/" and page.status_code == 200
        assert "default-src 'self'" in page.headers["content-security-policy"]
        for name in ("studio.js", "managed.css", "job-ui.js", "studio.css", "mark.svg", "landscape.svg"):
            assert client.get("/studio/" + name).status_code == 200
        assert all(secret not in page.text for secret in TOKENS.values())
        assert client.get("/studio/settings.html").status_code == 404
        assert client.get("/api/settings").status_code == 404
        assert client.get(JOBS).status_code == 401


@pytest.mark.skipif(os.getenv("OSC_TEST_STUDIO_BROWSER") != "1", reason="Opt-in local browser and CPU render")
def test_two_account_browser_pilot(tmp_path, monkeypatch):
    """Synthetic input, real core/renderer, no model, asset or platform requests."""
    import cv2
    import uvicorn
    from clipping import __version__, config, engine, studio

    monkeypatch.setenv("GOOGLE_API_KEY", "offline")
    cv2.setNumThreads(1)
    source = tmp_path / "pilot.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=12:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-c:v", "libx264", "-threads", "1",
        "-c:a", "aac", str(source),
    ], check=True, timeout=30)
    monkeypatch.setitem(config._RUNTIME_DEFAULTS, "render_height", "source")
    encoder = {"name": "libx264", "args": ["-c:v", "libx264", "-threads", "1", "-preset", "ultrafast"]}
    hybrid = studio._core.render_hybrid
    for target in (studio, hybrid):
        monkeypatch.setattr(target, "detect_video_encoder", lambda *a, **kw: encoder)
    monkeypatch.setattr(hybrid, "get_face_detector", lambda cfg: SimpleNamespace(
        detect=lambda image: SimpleNamespace(detections=[])))
    monkeypatch.setattr(studio._core, "siapkan_font_tipografi", lambda cfg: None)
    monkeypatch.setattr(studio._core, "buat_thumbnail",
                        lambda path, dest, title, cfg, at: studio.buat_thumbnail(path, dest, "", cfg, at))
    monkeypatch.setattr(engine, "transcribe_video", Mock(return_value=("Offline", [])))
    monkeypatch.setattr(engine, "analyze_with_ai", Mock(side_effect=lambda *args: [
        {"rank": 1, "start_time": 0.0, "end_time": 2.0, "title_indonesia": "Offline"}]))

    url = "https://media.example.test/pilot.mp4"
    sandbox = {
        "accounts": {"alice": {"channel": "saas", "max_seconds": 120},
                     "bob": {"channel": "saas", "max_seconds": 90}},
        "grants": [{"event_id": "trial-" + name, "owner": name, "credits": 3} for name in TOKENS],
        # Illustrative units only. CPU rendering and a fake provider.
        "rates": {"worker_second": 1000, "gpu_second": 0, "input_1k": 0, "output_1k": 0,
                  "storage_gib_day": 1000000, "transfer_gib": 1000000},
    }
    app = create_app(root=tmp_path, tokens=TOKENS, urls={"bob": [url]}, sandbox=sandbox)
    app.state.worker.transport = httpx.MockTransport(lambda request: httpx.Response(200, content=source.read_bytes()))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 12
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.started
        port = server.servers[0].sockets[0].getsockname()[1]
        subprocess.run(["node", str(Path(__file__).with_name("managed-studio.cjs")),
                        f"http://127.0.0.1:{port}", str(source), url], check=True, timeout=125)
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert engine.transcribe_video.call_count == engine.analyze_with_ai.call_count == 2
    store = app.state.store
    report = {}
    for account in TOKENS:
        job, = store.history(account, 3, 0)
        assert job["status"] == "completed" and job["core_version"] == __version__
        saved = tmp_path / (account + ".mp4")
        media.check_source(saved, Limits(max_seconds=3))
        files = store.jobs / job["id"] / "files"
        assert saved.read_bytes() == (files / "1-video.mp4").read_bytes()
        with TestClient(app, headers={"Authorization": "Bearer " + TOKENS[account]}) as client:
            details = client.get(JOBS + "/" + job["id"] + "/usage").json()
        credits = store.quota(account)["credits"]
        assert (credits["available"], credits["reserved"], credits["spent"]) == (2, 0, 1)
        assert details["usage"]["transfer_bytes"] >= saved.stat().st_size
        assert "gpu_ms" not in details["usage"]
        assert details["sandbox_cost"]["per_source_minute"] > 0
        print("SANDBOX", account, json.dumps(details))
        report[account] = {
            "wait_s": round(job["started_at"] - job["created_at"], 3),
            "process_s": round(job["finished_at"] - job["started_at"], 3),
            "files_bytes": sum(p.stat().st_size for p in files.iterdir()),
            "download_bytes": saved.stat().st_size, "error": job["error"],
        }
    print("PILOT", __version__, json.dumps(report), "source", source.stat().st_size,
          "private total", sum(p.stat().st_size for p in store.root.rglob("*") if p.is_file()))
