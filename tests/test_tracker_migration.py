"""Exercise old and new Tracker paths without opening any user database."""

import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from unittest.mock import Mock

import pytest

from extension.other.youtube_tracker import db, server


ROOT = Path(__file__).resolve().parents[1]
TRACKER = ROOT / "extension/other/youtube_tracker"
VIDEO = "EXAMPLE1234"


@pytest.fixture
def old_playlist(tmp_path, monkeypatch):
    # Seed a separate file, then open a copy at the pre-migration location.
    seed = tmp_path / "seed.sqlite3"
    monkeypatch.setattr(db, "DB_PATH", str(seed))
    db.init_db()
    sid = db.upsert_source({"title": "Saved playlist", "source_key": "playlist:PL1",
                            "playlist_id": "PL1", "url": "https://example.test/playlist"})
    vid, _ = db.upsert_video({"video_id": VIDEO, "title": "Old video"})
    db.link_source_video(sid, vid, position=1)
    db.update_video_status(VIDEO, {"status": "candidate", "notes": "keep me"})
    target = tmp_path / "checkout/youtube_tracker/youtube_tracker.sqlite3"
    target.parent.mkdir(parents=True)
    shutil.copyfile(seed, target)
    monkeypatch.setattr(db, "DB_PATH", str(target))
    return sid, target


def test_compat_imports_share_the_same_implementation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "extension/compat"))
    from youtube_tracker import db as previous, server as old_server
    from youtube_tracker import youtube_fetcher as previous_fetcher
    from extension.other.youtube_tracker import youtube_fetcher

    assert previous is db and old_server is server and previous_fetcher is youtube_fetcher
    assert server.db is db
    assert Path(server.STATIC_DIR) == TRACKER / "static"


def test_old_playlist_survives_update_export_and_restart(old_playlist):
    sid, database = old_playlist
    db.init_db()
    video, = db.get_source_videos(sid)
    assert video["youtube_video_id"] == VIDEO and video["status"] == "candidate"
    assert db.get_source(sid)["title"] == "Saved playlist"
    db.update_video_status(VIDEO, {"status": "used"})
    db.init_db()
    exported = db.export_json()
    assert exported["sources"][0]["used_count"] == 1
    assert exported["videos"][0]["notes"] == "keep me"
    assert exported["videos"][0]["status"] == "used"
    assert VIDEO in db.export_csv_rows()
    with sqlite3.connect(database) as reopened:
        assert reopened.execute("SELECT status FROM video_status").fetchone() == ("used",)


@pytest.mark.parametrize("fast", [False, True])
def test_refresh_reuses_saved_playlist(old_playlist, monkeypatch, fast):
    sid, _ = old_playlist
    start = Mock()
    monkeypatch.setattr(server, "_start_async_pull", start)
    handler = object.__new__(server.TrackerHandler)
    handler._send_json = Mock()
    route = "/api/sources/refresh_all" + ("_latest" if fast else "")
    handler._route_post(route, {})
    assert start.call_args.args == ("https://example.test/playlist", sid)
    assert start.call_args.kwargs.get("fast_mode", False) == fast
    assert handler._send_json.call_args.args[1] == 202


def test_static_and_api_responses_after_move(old_playlist):
    handler = object.__new__(server.TrackerHandler)
    handler.send_response = Mock()
    handler.send_header = Mock()
    handler.end_headers = Mock()
    for route, name in [("/", "index.html"), ("/static/app.js", "app.js"), ("/static/style.css", "style.css")]:
        handler.wfile = io.BytesIO()
        handler._route_get(route, {})
        assert handler.wfile.getvalue() == (TRACKER / "static" / name).read_bytes()
    handler.wfile = io.BytesIO()
    handler._route_get("/api/sources", {})
    assert json.loads(handler.wfile.getvalue())["sources"][0]["title"] == "Saved playlist"


def test_fresh_checkout_keeps_new_data_under_extension(tmp_path):
    checkout = tmp_path / "fresh"
    tracker = checkout / "extension/other/youtube_tracker"
    tracker.mkdir(parents=True)
    shutil.copyfile(TRACKER / "db.py", tracker / "db.py")
    subprocess.run([sys.executable, "-B", "-S", "-c", """
from pathlib import Path
from extension.other.youtube_tracker import db
assert not Path(db.DB_PATH).exists()
db.init_db()
assert Path(db.DB_PATH) == Path.cwd() / "extension/other/youtube_tracker/data/youtube_tracker.sqlite3"
assert Path(db.DB_PATH).is_file()
assert not Path("youtube_tracker").exists()
"""], cwd=checkout, env={**os.environ, "PYTHONPATH": ""}, check=True, timeout=20)


@pytest.mark.parametrize("script", ["extension/compat/youtube_tracker/server.py",
                                    "extension/other/youtube_tracker/server.py"])
def test_direct_launch_uses_the_old_file_from_any_cwd(tmp_path, old_playlist, script):
    _, database = old_playlist
    checkout = database.parents[1]
    shutil.copytree(TRACKER, checkout / "extension/other/youtube_tracker",
                    ignore=shutil.ignore_patterns("__pycache__", "data", "*.sqlite3*"))
    shutil.copytree(ROOT / "extension/compat/youtube_tracker", checkout / "extension/compat/youtube_tracker",
                    ignore=shutil.ignore_patterns("__pycache__"))
    # Simulate the HTTP server without binding a socket or fetching any video.
    subprocess.run([sys.executable, "-B", "-S", "-c", """
import http.server, runpy, sys
from pathlib import Path
class FakeServer:
    def __init__(self, address, handler):
        assert address == ("127.0.0.1", 8765)
    def serve_forever(self): pass
    def server_close(self): pass
http.server.HTTPServer = FakeServer
runpy.run_path(sys.argv[1], run_name="__main__")
from extension.other.youtube_tracker import db
assert Path(db.DB_PATH) == Path(sys.argv[2])
assert db.export_json()["videos"][0]["status"] == "candidate"
""", str(checkout / script), str(database)], check=True, cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8"}, timeout=30)
    assert list(checkout.rglob("*.sqlite3")) == [database]
