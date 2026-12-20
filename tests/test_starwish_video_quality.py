"""Encoder options, CPU fallback and Studio's split layouts."""

from pathlib import Path

import pytest


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"


@pytest.fixture(autouse=True)
def agent(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))


def test_legacy_encode_and_scale_flags_are_unchanged():
    from video_quality import VideoQuality, quality_overrides

    assert quality_overrides({"reuse": True}) == {}
    quality = VideoQuality()
    assert quality.video_encoder == "cpu"
    assert quality.encoder_args(quality.maxrate(1080)) == ["-preset", "veryfast", "-crf", "20"]
    assert quality.scale_filter(1080, 1920) == "scale=1080:1920,setsar=1"


@pytest.mark.parametrize("bad", [
    {"video_encoder": "unknown"}, {"video_encoder": None},
    {"video_crf": -1}, {"video_crf": 52}, {"video_crf": True}, {"video_crf": 18.5},
    {"video_preset": "p1"}, {"video_preset": None}, {"video_scale_algo": "lanczos,negate"},
    {"video_bitrate": "0M"}, {"video_bitrate": "8M -i URL"}, {"video_bitrate": 8},
    {"video_bitrate": "auto", "video_crf": 0},
])
def test_invalid_quality_rejected_before_source_download(tmp_path, bad):
    import harness
    import workspace_job

    with pytest.raises(ValueError, match="video_"):
        harness.requested_video({"youtube_url": "https://youtu.be/D5MnF6tq8ao", **bad})
    with pytest.raises(ValueError, match="video_"):
        workspace_job.process(tmp_path, tmp_path / "output", "D5MnF6tq8ao", **bad)


@pytest.mark.parametrize("height,limit,maximum,buffer", [
    (360, "auto", "4M", "8M"), (720, "auto", "4M", "8M"), (1080, "auto", "8M", "16M"),
    (720, "12M", "12M", "24M"), (480, "1500k", "1500k", "3000k"),
])
def test_cpu_uses_studio_maxrate_and_double_buffer(height, limit, maximum, buffer):
    from video_quality import VideoQuality

    quality = VideoQuality(video_preset="medium", video_crf=18, video_bitrate=limit)
    assert quality.encoder_args(quality.maxrate(height)) == [
        "-preset", "medium", "-crf", "18", "-maxrate", maximum, "-bufsize", buffer]


@pytest.mark.parametrize("error", [None, "Unknown encoder 'h264_nvenc'", "Cannot load libcuda.so.1"])
def test_nvenc_uses_cpu_only_when_unavailable(tmp_path, monkeypatch, error):
    import render
    from video_quality import VideoQuality

    clip = tmp_path / "clip.mp4"
    calls = []

    def capture(cmd, stage, **kwargs):
        codec = cmd[cmd.index("-c:v") + 1]
        calls.append(codec)
        assert cmd[cmd.index("-maxrate") + 1] == "8M"
        if codec == "h264_nvenc":
            assert "-crf" not in cmd and "-cq" in cmd
            if error:
                clip.touch()
                raise render.RenderError(error)
        else:
            assert not clip.exists() and "-cq" not in cmd
            assert cmd[cmd.index("-crf") + 1] == "18"

    monkeypatch.setattr(render, "run_media", capture)
    quality = VideoQuality(video_encoder="nvenc", video_crf=18)
    result = render.encode_clip(clip, [], 1, quality, "8M")
    assert calls == (["h264_nvenc", "libx264"] if error else ["h264_nvenc"])
    assert result == (("libx264", "nvenc_unavailable") if error else ("h264_nvenc", None))


def test_nvenc_does_not_retry_unrelated_errors_and_keeps_lossless_on_cpu(tmp_path, monkeypatch):
    import render
    from video_quality import VideoQuality

    calls = []

    def capture(cmd, stage, **kwargs):
        calls.append(cmd[cmd.index("-c:v") + 1])
        if calls[-1] == "h264_nvenc":
            raise render.RenderError("No space left on device")

    monkeypatch.setattr(render, "run_media", capture)
    clip = tmp_path / "clip.mp4"
    with pytest.raises(render.RenderError, match="No space"):
        render.encode_clip(clip, [], 1, VideoQuality(video_encoder="nvenc"), None)
    assert calls == ["h264_nvenc"]
    lossless = VideoQuality(video_encoder="nvenc", video_crf=0)
    assert render.encode_clip(clip, [], 1, lossless, None) == ("libx264", "lossless_requires_cpu")
    assert calls == ["h264_nvenc", "libx264"]


@pytest.mark.parametrize("algo", ["lanczos", "bicubic", "bilinear", "area"])
def test_scale_applies_to_both_panels_solo_and_cover(algo):
    from dynamic_split import Layout, layout_filter
    from video_quality import VideoQuality

    quality = VideoQuality(video_scale_algo=algo)
    scene = Layout(0, False, (.4, .4), (.7, .4))
    graph = layout_filter(720, 1280, "1", scene, "layout.txt", quality=quality)
    assert graph.count(f"scale=720:640:flags={algo}") == 2
    assert graph.count(f"scale=720:1280:flags={algo}") == 1
    assert f"scale=720:1280:flags={algo}" in layout_filter(720, 1280, "1", scene, quality=quality)


def test_job_quality_reaches_encoder_main_and_broll(tmp_path, monkeypatch):
    import render
    import workspace_job

    root = tmp_path / "input"
    root.mkdir()
    (root / "main.mp4").touch()
    (root / "insert.mp4").touch()
    monkeypatch.setattr(workspace_job, "prepare_transcript", lambda *args: ([], None, "none"))
    monkeypatch.setattr(render, "probe", lambda path: {
        "streams": [{"index": 0, "codec_type": "video", "duration": "15"}]})

    def capture(cmd, *args, **kwargs):
        graph = cmd[cmd.index("-filter_complex") + 1]
        assert graph.count("scale=1080:1920:flags=lanczos") == 2
        assert cmd[cmd.index("-preset") + 1] == "fast"
        assert cmd[cmd.index("-crf") + 1] == "19"
        assert cmd[cmd.index("-maxrate") + 1] == "8M"
        raise render.RenderError("Captured export")

    monkeypatch.setattr(render, "run_media", capture)
    with pytest.raises(render.RenderError, match="Captured export"):
        workspace_job.run_job(root, tmp_path / "out", {
            "video_id": None, "ranges": [{"start": 0, "end": 12}],
            "hook": {"start": 2, "end": 5}, "broll": {"file": "insert.mp4"},
            "video_crf": 19, "video_preset": "fast", "video_scale_algo": "lanczos", "video_bitrate": "auto",
        })
