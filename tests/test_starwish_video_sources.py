"""Public inputs through Starwish's harness, tool and workspace. No external requests."""

import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"
LINKS = {
    "gdrive": "https://drive.google.com/file/d/Ab_c-123/view?usp=sharing",
    "tiktok": "https://www.tiktok.com/@example/video/1234567891234567890?share=abc",
    "instagram": "https://www.instagram.com/reel/AbC_12-3/?igsh=abc",
}


@pytest.fixture(autouse=True)
def agent_path(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))


@pytest.mark.parametrize("url,platform,canonical", [
    (LINKS["gdrive"], "gdrive", "https://drive.google.com/uc?id=Ab_c-123"),
    ("https://drive.google.com/open?id=Ab_c-123&usp=sharing", "gdrive", "https://drive.google.com/uc?id=Ab_c-123"),
    ("https://drive.google.com/uc?export=download&id=ABC", "gdrive", "https://drive.google.com/uc?id=ABC"),
    (LINKS["tiktok"], "tiktok", LINKS["tiktok"].split("?")[0]),
    ("https://vt.tiktok.com/Zabcdef/?foo=bar", "tiktok", "https://vt.tiktok.com/Zabcdef/"),
    ("https://vm.tiktok.com/Zabcdef/", "tiktok", "https://vm.tiktok.com/Zabcdef/"),
    ("https://www.tiktok.com/t/Zabcdef/", "tiktok", "https://www.tiktok.com/t/Zabcdef/"),
    (LINKS["instagram"], "instagram", LINKS["instagram"].split("?")[0]),
    ("https://instagram.com/user/p/a-B_1", "instagram", "https://www.instagram.com/p/a-B_1/"),
    ("https://instagram.com/reels/xyz/", "instagram", "https://www.instagram.com/reels/xyz/"),
])
def test_studio_source_or_detection_strips_sharing_parameters(url, platform, canonical):
    from harness import requested_video
    from video_sources import PublicVideo

    expected = PublicVideo(platform, canonical)
    assert requested_video({"url": url}) == requested_video({"url": url, "source": platform}) == expected
    assert requested_video({"url": canonical}) == expected


def test_studio_and_legacy_youtube_keep_private_route():
    from harness import requested_video
    url = "https://youtu.be/kR8bhkVAgBY?t=20"
    for params in ({"url": url}, {"url": url, "source": "youtube"}, {"youtube_url": url}):
        assert requested_video({**params, "subtitle_source": "youtube", "source_height": 1080}) == "kR8bhkVAgBY"


@pytest.mark.parametrize("params", [
    {"source": "tiktok"}, {"source": None, "url": LINKS["tiktok"]}, {"url": None},
    {"url": LINKS["instagram"], "source": "gdrive"}, {"url": LINKS["gdrive"], "reuse": True},
    {"url": LINKS["tiktok"], "youtube_url": "https://youtu.be/kR8bhkVAgBY"},
    {"youtube_url": LINKS["instagram"]}, {"url": LINKS["tiktok"], "subtitle_source": "youtube"},
    {"url": LINKS["gdrive"], "source_height": 1080}, {"url": LINKS["instagram"], "exact_source_height": True},
    {"url": "https://drive.google.com/drive/folders/abc"}, {"url": "https://drive.google.com/open?id=a&id=b"},
    {"url": "https://drive.google.com/open?id=..%2Fetc"}, {"url": "https://www.tiktok.com/@user"},
    {"url": "https://www.tiktok.com/@user/live"}, {"url": "https://www.instagram.com/stories/alice/123/"},
    {"url": "https://www.instagram.com.evil.example/reel/123/"}, {"url": "http://instagram.com/p/abc/"},
    {"url": "https://drive.google.com@127.0.0.1/file/d/abc"}, {"url": "https://127.0.0.1/"},
    {"url": "https://www.instagram.com:443/p/abc/"}, {"url": "https://www.tiktok.com/@x/video/123\n"},
    {"url": "file:///video.mp4"}, {"url": "https://www.instagram.com/reel/abc/../../"},
])
def test_invalid_or_conflicting_sources_fail_before_rpc(params):
    import harness
    with pytest.raises(ValueError):
        harness.requested_video(params)


@pytest.mark.parametrize("platform", LINKS)
def test_public_job_keeps_url_out_of_workspace(monkeypatch, tmp_path, platform):
    import harness

    params = {"source": platform, "url": LINKS[platform], "clips": 2, "whisper_device": "cpu"}
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"params": params}))
    monkeypatch.setenv("STARWISH_REQUEST_FILE", str(request))
    monkeypatch.setenv("STARWISH_MCP_URL", "https://example.invalid")
    monkeypatch.setenv("STARWISH_MCP_TOKEN", "test")
    calls = []

    def rpc(self, method, payload, **kwargs):
        if method == "tools/list":
            return {"tools": [{"name": tool} for tool in ("youtube-source", "public-source", "run_command")]}
        if method == "tools/call":
            calls.append(payload)
            return {"content": [{"type": "text", "text": "STARWISH_CPU_CLIP_COMPLETE"}]}
        return {"protocolVersion": "2025-06-18"}

    monkeypatch.setattr(harness.Workspace, "rpc", rpc)
    harness.main()
    download, render = calls
    assert download == {"name": "public-source", "arguments": {"action": "download", "params": {
        "platform": platform, "url": harness.requested_video(params).url}}}
    assert render["name"] == "run_command"
    assert json.loads(render["arguments"]["stdin"]) == {
        "video_id": None, "source_platform": platform, "clips": 2, "whisper_device": "cpu"}


@pytest.mark.parametrize("bad", [
    {"_type": "playlist"}, {"entries": []}, {"availability": "private"}, {"is_live": True},
    {"live_status": "is_upcoming"}, {"extractor_key": "Generic"}, {"_type": "url"},
])
def test_social_rejects_non_video_results_before_download(monkeypatch, tmp_path, bad):
    import public_download
    yt_dlp = pytest.importorskip("yt_dlp")
    monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info",
                        lambda *a, **kw: {"extractor_key": "Instagram", **bad})
    monkeypatch.setattr(yt_dlp.YoutubeDL, "process_ie_result", lambda *a, **kw: pytest.fail("Unexpected download"))
    with pytest.raises(public_download.DownloadFailure):
        public_download.fetch("instagram", LINKS["instagram"], tmp_path)
    assert not list(tmp_path.iterdir())


def test_short_link_cannot_switch_platform(monkeypatch, tmp_path):
    import public_download
    yt_dlp = pytest.importorskip("yt_dlp")
    monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info", lambda *a, **kw: {
        "extractor_key": "TikTokVM", "_type": "url", "url": "https://example.invalid/other"})
    with pytest.raises(ValueError):
        public_download.fetch("tiktok", "https://vt.tiktok.com/Abcd/", tmp_path)


def test_error_omits_raw_urls_and_credentials(monkeypatch, tmp_path, capsys):
    import public_download
    monkeypatch.setenv("STARWISH_OUTPUT_DIR", str(tmp_path))

    def fail(*args):
        print("https://example.invalid?token=secret", file=sys.stderr)
        raise OSError("secret session cookie")

    monkeypatch.setattr(public_download, "_drive", fail)
    assert public_download.main(["gdrive", LINKS["gdrive"]]) == 1
    error = capsys.readouterr().err
    assert "gdrive" in error and "secret" not in error and "http" not in error
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="FFprobe required")
@pytest.mark.parametrize("platform", LINKS)
def test_public_tool_to_workspace_checks_mp4_and_hash(tmp_path, monkeypatch, platform):
    import public_download
    import workspace_job as job
    import media_parts

    fixture = AGENT / "fixtures" / "color-bars.mp4"
    tool = tmp_path / "tools" / "call"
    tool.mkdir(parents=True)
    stage = tmp_path / "stage"
    stage.mkdir()
    monkeypatch.setattr(job, "TOOL_OUTPUT", tool.parent)
    monkeypatch.setattr(media_parts, "PART_BYTES", 16384)
    url = LINKS[platform]
    if platform == "gdrive":
        def drive(url, output, **kwargs):
            assert url == "https://drive.google.com/uc?id=Ab_c-123"
            assert kwargs["verify"] and not kwargs["use_cookies"]
            shutil.copyfile(fixture, output)
        monkeypatch.setitem(sys.modules, "gdown", SimpleNamespace(download=drive))
    else:
        yt_dlp = pytest.importorskip("yt_dlp")

        def extract(self, link, *, download, process):
            assert not download and not process and not self.params.get("cookiefile")
            assert not self.params["nocheckcertificate"] and "?" not in link
            if link == "https://vm.tiktok.com/AbCd/":
                return {"extractor_key": "TikTokVM", "_type": "url", "url": LINKS["tiktok"]}
            assert link == LINKS[platform].split("?")[0]
            return {"extractor_key": "Instagram" if platform == "instagram" else "TikTok"}

        def download(self, info, *, download):
            assert download
            shutil.copyfile(fixture, self.params["outtmpl"]["default"].replace("%(ext)s", "mp4"))

        if platform == "tiktok":
            url = "https://vm.tiktok.com/AbCd/"
        monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info", extract)
        monkeypatch.setattr(yt_dlp.YoutubeDL, "process_ie_result", download)

    receipt = public_download.fetch(platform, url, tool)
    assert receipt["sha256"] == hashlib.sha256(fixture.read_bytes()).hexdigest()
    assert len(list(tool.iterdir())) == receipt["parts"] + 1
    (tool / "captions.json").write_text("unexpected")
    source = job.tool_media(platform, stage)
    assert source.read_bytes() == fixture.read_bytes() and not (stage / "captions.json").exists()
    with (tool / f"{platform}.0000.part").open("r+b") as f:
        f.write(b"BAD")
    with pytest.raises(ValueError, match="SHA-256"):
        job.tool_media(platform, stage)


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="FFprobe required")
def test_html_response_is_not_delivered_as_mp4(tmp_path, monkeypatch):
    import public_download
    monkeypatch.setattr(public_download, "_drive", lambda url, path, budget: path.write_text("<html>Sign in</html>"))
    with pytest.raises(public_download.DownloadFailure, match="video track"):
        public_download.fetch("gdrive", LINKS["gdrive"], tmp_path)
    assert not list(tmp_path.iterdir())


def test_workspace_rejects_mixed_sources_and_missing_manifest(tmp_path, monkeypatch):
    import workspace_job as job

    source = tmp_path / "in"
    source.mkdir()
    monkeypatch.setattr(job, "TOOL_OUTPUT", tmp_path / "tools")
    with pytest.raises(ValueError, match="one supported"):
        job.process(source, tmp_path / "out", "kR8bhkVAgBY", source_platform="gdrive")
    with pytest.raises(ValueError, match="one supported"):
        job.process(source, tmp_path / "out", None, source_platform="../local")
    with pytest.raises(ValueError, match="YouTube"):
        job.process(source, tmp_path / "out", None, source_platform="tiktok", subtitle_source="youtube")
    with pytest.raises(job.RenderError, match="download tool"):
        job.process(source, tmp_path / "out", None, source_platform="instagram")
    (source / "video.mp4").touch()
    with pytest.raises(job.RenderError, match="exactly one source"):
        job.process(source, tmp_path / "out", None, source_platform="tiktok")
