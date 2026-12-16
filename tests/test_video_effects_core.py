"""Shared effects must cover the edited frame clock without touching audio."""

import json
import runpy
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipping import hook_core, video_effects_core as effects


@pytest.mark.parametrize("seconds, mode, frames, loop", [
    (0.001, "default", 1, False),
    (123 / 30, "full", 123, False),
    (10 + 1e-12, "smooth", 300, False),
    (10.001, "default", 300, True),
    (301 / 30, "smooth", 300, True),
    (10.001, "full", 301, False),
])
def test_glow_covers_partial_frames_and_only_loops_beyond_ten_seconds(seconds, mode, frames, loop):
    plan = effects.glow_plan(seconds, mode)
    generate = Mock()
    plan.generate(generate, Path("glow.mp4"), 360, 640)
    assert plan.frames == frames and plan.loop is loop
    assert generate.call_args.args == ("glow.mp4", 360, 640)
    settings = generate.call_args.kwargs
    assert settings["fps"] == 30
    assert int(settings["duration"] * settings["fps"]) == frames
    assert settings["seamless_loop"] is (mode == "smooth")


@pytest.mark.parametrize("frames, start", [(1, 0), (4, 0), (30, 26)])
def test_single_hook_shift_is_limited_to_the_cut(frames, start):
    assert effects.hook_cut_filter(frames) == f"chromashift=cbh=4:crh=-4:enable='gte(n,{start})'"


def test_transition_asset_uses_center_crop_only_when_requested():
    assert effects.transition_filter(640, 360, "bicubic") == "scale=640:360:flags=bicubic,setsar=1"
    assert effects.transition_filter(360, 640, "lanczos", (9, 16)) == (
        "crop=ih*9/16:ih:(iw-ih*9/16)/2:0,scale=360:640:flags=lanczos,setsar=1"
    )


@pytest.mark.parametrize("sharpen", [False, True])
def test_studio_intro_uses_shared_sharpen_and_gates_every_glitch_filter(sharpen):
    helpers = runpy.run_path(str(Path(effects.__file__).parent / "studio" / "v2_helpers.py"))
    spans = hook_core.intro_spans([{"start": 1, "end": 4}], flash_frames=4, source_start=0, source_end=5)
    command = helpers["intro_command"]("source.mp4", ["crop.mp4"], spans, glitch=True, sharpen=sharpen)
    graph = command[command.index("-filter_complex") + 1]
    assert graph.count(effects.SHARPEN) == int(sharpen)
    enable = "enable='between(n,90,93)'"
    assert f"drawbox=color=black:t=fill:{enable}" in graph
    for effect in hook_core.glitch_filter().split(","):
        assert f"{effect}:{enable}" in graph
    if sharpen:
        assert graph.index(effects.SHARPEN) < graph.index("drawbox=")


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_studio_glow_loop_keeps_the_last_frame_and_audio(tmp_path, monkeypatch):
    for name in ("mediapipe.tasks.python.vision", "cv2", "PIL", "requests", "yt_dlp"):
        pytest.importorskip(name)
    process = runpy.run_path(str(Path(effects.__file__).parent / "studio" / "core.py"))["proses_klip"]
    monkeypatch.chdir(tmp_path)

    def ffmpeg(*args):
        return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", *args], timeout=25)

    ffmpeg("-f", "lavfi", "-i", "color=gray:s=160x90:r=30", "-f", "lavfi", "-i", "sine=f=440",
           "-t", "10.5", "-c:v", "mpeg4", "source.mp4")
    # The input already has the target dimensions. Exercise the real Studio
    # encode and post-processing without running face detection or font setup.
    def crop(source, output, *args, **kwargs):
        ffmpeg("-i", source, "-an", "-c:v", "copy", output)

    monkeypatch.setitem(process.__globals__, "buat_video_hybrid", crop)
    monkeypatch.setitem(process.__globals__, "siapkan_font_tipografi", lambda *args: None)
    monkeypatch.setitem(process.__globals__, "buat_thumbnail", lambda *args: None)
    cfg = SimpleNamespace(file_video_asli="source.mp4", outputs_dir=str(tmp_path), font_dir=str(tmp_path),
                          durasi_hook=3, hook_v2=False, use_hook_glitch=False, use_broll=False, no_subs=True,
                          video_sharpen=True, use_auto_bgm=False, render_output_height=90, edge_glow_mode="smooth")

    def render(rank, enabled):
        cfg.edge_glow = enabled
        result = process(rank, dict(start_time=0, end_time=10.5), "16:9", None, [], cfg,
                         {"name": "CPU", "args": ["-c:v", "libx264"]})
        assert result["status"] == "success", result.get("error")
        path = result["video_path"]
        media = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=format_name:stream=codec_type,start_time,duration",
            "-of", "json", path], timeout=10))
        assert "mp4" in media["format"]["format_name"].split(",")
        frames = ffmpeg("-i", path, "-an", "-vf", "scale=16:9", "-fps_mode", "passthrough",
                        "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
        audio_hash = ffmpeg("-i", path, "-map", "0:a:0", "-c:a", "copy", "-f", "hash", "-")
        return frames, audio_hash, media["streams"]

    original, sound, timing = render(1, False)
    glowed, copied, glow_timing = render(2, True)
    stride = 16 * 9 * 3
    assert len(original) == len(glowed) == 315 * stride
    assert copied == sound
    assert glow_timing == timing
    for i in (0, 299, 300, 314):
        corner = glowed[i * stride:i * stride + 3]
        assert max(corner) - min(corner) > 10
