"""Release tests with disposable media, volumes, and fail-fast provider guards."""
import json
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import threading

import pytest

from web.api.editor import archive, captions, detection, diagnostics, render, store, tasks


def layout(base):
    for name in archive.VOLUMES:
        (base / name).mkdir(parents=True)
    return base


@pytest.fixture
def volumes(tmp_path, monkeypatch):
    source = layout(tmp_path / "data")
    monkeypatch.setenv("OSC_EDITOR_ROOT", str(source / "editor"))
    store.initialize()
    (source / "outputs/jobs.json").write_text('{"local":{}}')
    (source / "uploads/input.mp4").write_bytes(b"sample")
    (source / "fonts/custom.ttf").write_bytes(b"fixture")
    backup = tmp_path / "backup"
    backup.mkdir()
    return source, backup


def test_roundtrip_and_collision(volumes, tmp_path):
    original, folder = volumes
    cid = store.uid()
    store.publish(cid, "local", store.uid(), 1, {"duration": 2000}, captions.Draft())
    media = store.clip_dir(cid)
    media.mkdir()
    (media / "master.mp4").write_bytes(b"data")
    os.link(media / "master.mp4", media / "original.mp4")
    assert archive.backup(original, folder) == 1
    assert archive.verify(folder) == 1
    target = layout(tmp_path / "copy")
    assert archive.restore(target, folder) == 1
    for item in original.rglob("*"):
        if item.is_file():
            assert (target / item.relative_to(original)).read_bytes() == item.read_bytes()
    with pytest.raises(ValueError, match="kosong"):
        archive.restore(target, folder)
    with pytest.raises(ValueError, match="baru"):
        archive.backup(original, folder)


@pytest.mark.parametrize("problem", ["changed", "missing", "link", "traversal", "schema"])
def test_invalid_backups_do_not_populate_target(volumes, tmp_path, problem):
    source, folder = volumes
    archive.backup(source, folder)
    target = layout(tmp_path / "copy")
    path = folder / "fonts.tar"
    manifest = folder / "manifest.json"
    meta = json.loads(manifest.read_text())
    if problem == "changed":
        path.write_bytes(b"broken")
    elif problem == "missing":
        path.unlink()
    elif problem == "schema":
        meta["schema"] = 999
    else:
        with tarfile.open(path, "w") as file:
            item = tarfile.TarInfo("link" if problem == "link" else "../escape")
            if problem == "link":
                item.type = tarfile.SYMTYPE
                item.linkname = "/etc"
            file.addfile(item)
        meta["volumes"]["fonts"] = archive.checksum(path)
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        archive.restore(target, folder)
    assert all(not list(v.iterdir()) for v in target.iterdir())


def test_incomplete_export_recovered_without_publishing(volumes):
    source, folder = volumes
    cid = store.uid()
    store.publish(cid, "local", store.uid(), 1, {"duration": 2000}, captions.Draft())
    eid, _ = store.queue(cid, 0, "request")
    store.update_task(eid, "verifying", 99)
    store.clip_dir(cid).mkdir()
    partial = store.clip_dir(cid) / (eid + ".mp4")
    partial.write_bytes(b"partial")
    version = store.clip_dir(cid) / "versions" / eid
    version.mkdir(parents=True)
    (version / "thumbnail.jpg").write_bytes(b"partial")
    with pytest.raises(ValueError, match="Ekspor"):
        archive.backup(source, folder)
    store.initialize()
    assert not partial.exists()
    assert not version.exists()
    assert not store.history(cid)[0]["thumbnail"]
    assert store.get("local", cid)["active"] is None
    assert store.task(cid, eid)["status"] == "interrupted"


def test_missing_assets_and_recovery(volumes, tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    shutil.copytree(captions.fonts_dir(), assets / "fonts")
    manifest = assets / "fonts.sha256"
    manifest.write_text("".join(f"{render.fingerprint(f)}  {f.name}\n" for f in (assets / "fonts").glob("*.ttf")))
    monkeypatch.setenv("OSC_ASSETS_DIR", str(assets))
    monkeypatch.setenv("OSC_EDITOR_DETECTOR", "opencv")
    monkeypatch.setenv("OSC_BGM_DIR", str(tmp_path / "empty"))
    monkeypatch.setattr(detection, "_classifier", lambda: None)
    assert len(captions.fonts()) == 4
    face = assets / "fonts/Anton-Regular.ttf"
    saved = face.read_bytes()
    face.write_bytes(b"changed")
    result = diagnostics.status(True)
    assert result["ready"] and result["music_tracks"] == 0
    assert result["capabilities"]["reframe"] and not result["capabilities"]["detector"]
    assert "HORMOZI" not in result["fonts"] and face.name not in result["font_sha256"]
    assert {item["code"] for item in result["issues"]} == {"detector_unavailable", "font_unavailable"}
    face.unlink()
    assert len(captions.fonts()) == 3
    face.write_bytes(saved)
    assert len(captions.fonts()) == 4


def test_library_is_read_only(monkeypatch):
    def unexpected(*args):
        pytest.fail("read-only mode probed editor data")
    monkeypatch.setattr(store, "root", unexpected)
    monkeypatch.setattr(detection, "available", unexpected)
    result = diagnostics.status(False)
    assert result["mode"] == "library" and result["offline"]
    assert not any(result["capabilities"].values())


def test_no_space(volumes, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: type("Disk", (), {"free": 0}))
    assert "disk_full" in {i["code"] for i in diagnostics.status(True)["issues"]}
    with pytest.raises(OSError) as error:
        render.require_space(store.root(), 100)
    assert error.value.errno == 28


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
def test_real_export_cannot_use_external_services(volumes, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("external provider requested")
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    for module in ("yt_dlp", "faster_whisper", "openai", "google.genai", "edge_tts", "huggingface_hub",
                   "clipping.runner", "clipping.engine", "litellm", "requests", "httpx"):
        monkeypatch.setitem(sys.modules, module, None)
    cid = store.uid()
    folder = store.clip_dir(cid)
    folder.mkdir()
    original = folder / "master.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=navy:s=180x320:d=1:r=30",
                    "-c:v", "libx264", str(original)], check=True)
    info = render.probe(original)
    info.update(parts=[dict(id="main",kind="main",start=0,end=1000,offset=0)])
    before = render.fingerprint(original)
    draft = captions.Draft(words=[captions.Word(text="Lokal",start=200,end=700)])
    store.publish(cid, "local", store.uid(), 1, info, draft)
    eid, _ = store.queue(cid, 0, "offline")
    tasks._export(store.get("local",cid), eid, threading.Event())
    assert store.task(cid, eid)["status"] == "succeeded"
    assert render.fingerprint(original) == before
    path = folder / (eid + ".mp4")
    def brightness(frame):
        raw = subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-vf",f"select='eq(n,{frame})'",
                                       "-frames:v","1","-pix_fmt","gray","-f","rawvideo","-"])
        return max(raw)
    assert brightness(5)<100 and brightness(6)>140 and brightness(20)>140 and brightness(21)<100
