"""Studio sharpening and ambient edges in the Starwish render path."""

from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"


@pytest.fixture(autouse=True)
def agent(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))


@pytest.mark.parametrize("bad", [
    {"video_sharpen": 1}, {"video_sharpen": "yes"}, {"edge_glow": None}, {"edge_glow": "false"},
    {"edge_glow_mode": "off"}, {"edge_glow_mode": []},
])
def test_invalid_effects_are_rejected_before_download(bad):
    import harness

    with pytest.raises(ValueError, match=next(iter(bad))):
        harness.requested_video({"youtube_url": "https://youtu.be/D5MnF6tq8ao", **bad})


@pytest.mark.parametrize("mode,seconds,frames,loop", [
    ("smooth", 3.01, 91, False), ("smooth", 10, 300, False), ("smooth", 11, 300, True),
    ("default", 24, 300, True), ("full", 11.5, 345, False), ("full", 123 / 30, 123, False),
])
def test_glow_uses_studio_generator_and_caches_by_canvas_mode_and_frames(
        tmp_path, monkeypatch, mode, seconds, frames, loop):
    import video_effects

    calls = []

    def generate(path, width, height, **settings):
        assert (width, height) == (1080, 1920)
        assert int(settings["duration"] * settings["fps"]) == frames
        assert settings["seamless_loop"] == (mode == "smooth")
        assert settings["opacity"] == .45 and settings["glow_speed"] == .15
        Path(path).touch()
        calls.append(path)

    def studio(name):
        assert name == "edge_glow"
        return SimpleNamespace(generate_edge_glow_video=generate)

    monkeypatch.setattr(video_effects, "studio_module", studio)
    for _ in range(2):
        path, count, repeat = video_effects.glow_overlay(tmp_path, 1080, 1920, seconds, mode)
        assert path.is_file() and count == frames and repeat is loop
    assert len(calls) == 1


@pytest.mark.parametrize("glow,sharpen", [(False, False), (False, True), (True, False), (True, True)])
def test_effects_compose_with_hook_broll_and_subtitles(tmp_path, monkeypatch, glow, sharpen):
    from caption_timing import Cue
    import render

    source = tmp_path / "original.mp4"
    source.touch()
    overlay = tmp_path / "glow.mp4"
    monkeypatch.setattr(render, "probe", lambda path: {
        "streams": [{"index": 0, "codec_type": "video", "duration": "10" if path == overlay else "15"}]})

    def prepare(stage, width, height, length, mode):
        assert glow and mode == "smooth"
        assert length == pytest.approx(12 + 3 + 4 / 30 - 1)
        return overlay, 300, True

    def intercept(command, *args, **kwargs):
        graph = command[command.index("-filter_complex") + 1]
        assert ("unsharp=" in graph) is sharpen
        assert ("blend=all_mode=screen" in graph) is glow
        if sharpen:
            assert graph.index("overlay=") < graph.index("unsharp=") < graph.index("ass=filename=")
        if glow:
            assert "[2:0]" in graph and "[3:v:0]" in graph
            assert graph.index("drawbox=color=white") < graph.index("blend=")
            assert "-stream_loop" in command and str(overlay) in command
        raise render.RenderError("Intercepted encode")

    monkeypatch.setattr(render, "glow_overlay", prepare)
    monkeypatch.setattr(render, "run_media", intercept)
    with pytest.raises(render.RenderError, match="Intercepted encode"):
        render.render_interval(source, tmp_path, 0, 12, captions=[Cue(0, 2, "Hello")],
                               broll_file=source, cuts=[(120, 150)], micro_hooks=[{"start": 0, "end": 3}],
                               video_sharpen=sharpen, edge_glow=glow)
    assert (tmp_path / "clip.srt").read_text().count("Hello") == 2


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_smooth_glow_preserves_neutral_center_and_audio_across_loop(tmp_path):
    pytest.importorskip("cv2")
    from caption_timing import Cue
    from render import render_interval

    source = tmp_path / "gray.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=360x360:r=30",
                    "-f", "lavfi", "-i", "sine=frequency=440", "-t", "11", "-c:v", "mpeg4", str(source)], check=True)
    record = render_interval(source, tmp_path, 0, 10.5, render_height=360, ratio="1:1", edge_glow=True,
                             subtitle_mode="off", captions=[Cue(9.9, 10.15, "Still here")])
    assert record["edge_glow_mode"] == "smooth" and record["has_audio"]
    assert record["duration_seconds"] == pytest.approx(10.5, abs=.034)
    assert "00:00:09,900 --> 00:00:10,150" in (tmp_path / "clip.srt").read_text()
    frames = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / "clip.mp4"),
                                     "-an", "-vf", "scale=36:36", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    stride = 36 * 36 * 3
    assert len(frames) == 315 * stride
    for i in (0, 150, 299, 300, 314):
        offset = i * stride
        corner = frames[offset:offset + 3]
        assert max(corner) - min(corner) > 15
        center = offset + (18 * 36 + 18) * 3
        assert all(abs(value - 128) < 6 for value in frames[center:center + 3])
    before = frames[299 * stride:299 * stride + 3]
    after = frames[300 * stride:300 * stride + 3]
    assert max(abs(a - b) for a, b in zip(before, after)) < 12
