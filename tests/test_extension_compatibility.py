"""Offline compatibility checks for old imports, launcher paths and upload state."""

from datetime import datetime, timedelta, timezone
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]
COMPAT = ROOT / "extension/compat"


def run_script(tmp_path, *args, no_packages=False):
    flags = ["-S"] if no_packages else []
    return subprocess.run(
        [sys.executable, "-B", *flags, *args], cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": "", "PYTHONIOENCODING": "utf-8"},
        capture_output=True, text=True, encoding="utf-8", timeout=90, check=True,
    )


@pytest.mark.parametrize("platform", ["facebook", "youtube"])
def test_public_upload_alias_is_identical_and_independent(tmp_path, platform):
    run_script(tmp_path, "-c", """
import importlib, sys
root, platform = sys.argv[1:]
sys.path[:0] = [root, root + "/extension/compat"]
legacy = importlib.import_module(platform + "_uploader")
current = importlib.import_module("extension.uploader." + platform)
name = "upload_manifest_to_" + platform
assert getattr(legacy, name) is getattr(current, name)
assert legacy.uploader is current.uploader
old = importlib.import_module(legacy.__name__ + ".uploader")
assert old is importlib.import_module(current.__name__ + ".uploader")
other = "youtube" if platform == "facebook" else "facebook"
assert not set(sys.modules).intersection({
    "extension.uploader." + other, "extension.agent", "extension.other",
    "googleapiclient", "requests", "clipping", "web",
})
""", str(ROOT), platform, no_packages=True)


@pytest.mark.parametrize("script", ["reschedule_youtube", "generate_youtube_token", "test_youtube_refresh"])
def test_old_and_new_youtube_tools_have_offline_help(tmp_path, script):
    for folder in ("extension/compat/youtube_uploader", "extension/uploader/youtube"):
        completed = run_script(tmp_path, ROOT / folder / (script + ".py"), "--help", no_packages=True)
        assert "--help" in completed.stdout
        if script == "reschedule_youtube":
            assert "--apply" in completed.stdout and "--start-local" in completed.stdout
    assert not list(tmp_path.iterdir())


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "clip.mp4"
    file.write_bytes(b"already rendered")
    rows = [{"rank": 1, "status": "success", "video_path": str(file)},
            {"rank": 2, "status": "failed", "video_path": str(file)}]
    path = tmp_path / "render_manifest.json"
    path.write_text(json.dumps(rows))
    return path


def test_youtube_failed_upload_retry_and_schedule(manifest, monkeypatch):
    from extension.uploader.youtube import uploader as yt
    from extension.uploader.youtube.reschedule_youtube import build_new_schedule

    local = timezone(timedelta(hours=8))
    monkeypatch.setattr(yt, "ZoneInfo", lambda name: local)
    first = datetime(2030, 2, 3, 10, tzinfo=local)
    times = build_new_schedule([{"old_publish_at_local": first}, {}], "Asia/Makassar", 5)
    assert times == [first, first + timedelta(hours=5)]
    monkeypatch.setattr(yt, "get_youtube_service", Mock(return_value=object()))
    upload = Mock(side_effect=[RuntimeError("synthetic failure"), {
        "video_id": "first", "youtube_url": "https://example.test/first",
        "scheduled_publish_local": first.isoformat(), "scheduled_publish_utc": yt.to_rfc3339_utc(first),
        "thumbnail_set": False, "thumbnail_error": None,
    }])
    monkeypatch.setattr(yt, "upload_video_to_youtube", upload)
    status = Path("render_manifest_uploaded.json")
    args = {"token_file": "fake.json", "start_local": "2030-02-03 10:00"}
    assert yt.upload_manifest_to_youtube(**args)[0]["status"] == "failed"
    assert json.loads(status.read_text())[0]["youtube_upload_status"] == "failed"
    args["manifest_file"] = str(status)
    assert yt.upload_manifest_to_youtube(**args)[0]["status"] == "uploaded"
    assert upload.call_args.args[-1] == first
    assert not yt.upload_manifest_to_youtube(**args)
    assert upload.call_count == 2 and not Path("render_manifest_fb_uploaded.json").exists()
    assert "youtube_upload_status" not in json.loads(manifest.read_text())[0]


def test_facebook_preserves_scheduled_status_on_retry(manifest, monkeypatch):
    from extension.uploader.facebook import uploader as fb

    monkeypatch.setattr(fb, "ZoneInfo", lambda name: timezone.utc)
    monkeypatch.setattr(fb, "get_meta_config", lambda: {"page_id": "page", "access_token": "fake"})
    monkeypatch.setattr(fb, "validate_page_token", lambda cfg: {"id": "page"})
    monkeypatch.setattr(fb, "refresh_existing_facebook_statuses", Mock())
    last = datetime.now(timezone.utc) + timedelta(hours=1)
    monkeypatch.setattr(fb, "get_latest_future_schedule", lambda *args: last)
    monkeypatch.setattr(fb, "create_reel_session", Mock(return_value={"video_id": "vid", "upload_url": "fake"}))
    binary = Mock()
    monkeypatch.setattr(fb, "upload_reel_binary", binary)
    finish = Mock(return_value={"post_id": "post"})
    monkeypatch.setattr(fb, "finish_reel", finish)
    monkeypatch.setattr(fb, "poll_reel_status", Mock(return_value={"complete": True, "publish_status": "scheduled"}))
    args = dict(manifest_file=str(manifest), updated_manifest_file="render_manifest_fb_uploaded.json",
                result_file="fb_upload_results.json", interval_hours=3, tz_name="UTC")
    assert fb.upload_manifest_to_facebook(**args)[0]["status"] == "scheduled"
    assert finish.call_args.kwargs["scheduled_timestamp"] == int((last + timedelta(hours=3)).timestamp())
    assert not fb.upload_manifest_to_facebook(**args)
    binary.assert_called_once()
    assert json.loads(Path(args["updated_manifest_file"]).read_text())[0]["fb_video_id"] == "vid"
    assert not Path("render_manifest_uploaded.json").exists()


@pytest.mark.parametrize("module", ["prepare_core", "build_manual", "build_providers", "preview_pause"])
def test_old_starwish_module_and_command(tmp_path, module, monkeypatch):
    monkeypatch.syspath_prepend(str(COMPAT))
    old = importlib.import_module("starwish." + module)
    new = importlib.import_module("extension.agent.starwish." + module)
    assert old is new
    assert "--help" in run_script(tmp_path, COMPAT / "starwish" / (module + ".py"), "--help").stdout


def test_legacy_starwish_build_verified_by_relocated_command(tmp_path):
    package = tmp_path / "full"
    run_script(tmp_path, COMPAT / "starwish/prepare_core.py", "--output", package)
    run_script(tmp_path, ROOT / "extension/agent/starwish/prepare_core.py", "--check", package)
    assert (package / "fixtures/color-bars.mp4").stat().st_size > 0
    assert (package / "clipping_core.sha256").is_file()
