"""Offline B-roll checks across the Studio and Starwish timelines."""

from pathlib import Path
import runpy
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from clipping import broll_core as core, trim_core


ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "clipping/studio"
MEDIA = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")


@pytest.fixture(autouse=True)
def agent(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "extension/agent/starwish/opensource-clipping"))


@pytest.mark.parametrize("duration", [3, 4, 5])
def test_center_duration_and_round_trip_through_hook_and_narration(duration):
    assert core.FPS == trim_core.FPS
    span = core.place(9, duration, footage_seconds=duration)
    assert span.frames == duration * core.FPS
    assert span.first == 9 * core.FPS - span.stop
    assert span.elapsed(span.first / core.FPS) == pytest.approx(0)
    assert span.elapsed(span.stop / core.FPS) is None
    final = span.shifted(282).shifted(67)
    assert core.restore(final.timestamps(), 9, 282, 67) == span
    assert core.place(duration, duration) == (0, duration * core.FPS)


def test_center_rounds_once_for_a_fractional_source_range():
    assert core.place(10.045, 4) == (91, 211)


@pytest.mark.parametrize("kwargs", [
    {"duration": True}, {"duration": 2}, {"duration": 6}, {"footage_seconds": 3.99},
    {"footage_seconds": float("nan")}, {"first": True}, {"first": -1}, {"first": 31},
])
def test_bad_assets_and_frame_bounds_fail_before_ffmpeg(kwargs):
    with pytest.raises(ValueError, match="(?i)b-?roll"):
        core.place(5, **kwargs)


def test_replay_rejects_a_saved_insert_inside_the_intro_or_after_the_trimmed_end():
    from render import RenderError
    from reuse import _edits

    clip = {"hook": {"start": 1, "end": 2}, "voiceover_intro": {"duration_frames": 30},
            "silence_trim": True, "keep_segments": trim_core.source_segments(10, 16, [(0, 60), (90, 180)])}
    for first in (59, 91):
        clip["broll"] = {"file": "a.mp4", **core.Placement(first, first + 120).timestamps()}
        with pytest.raises(RenderError, match="outside"):
            _edits(clip, 10, 16, {"a.mp4": Path("a.mp4")})


def test_dialogue_is_bounded_deduplicated_and_can_end_at_the_last_frame():
    from broll_placement import dialogue_windows
    from caption_timing import Cue

    cues = [Cue(i, i + 1, str(i)) for i in range(100)]
    windows = dialogue_windows(cues, 100, 4)
    assert len(windows) == len({item["frame"] for item in windows}) == 48
    assert windows[0] == {"frame": 0, "dialogue": "0 1 2 3"}
    assert windows[-1] == {"frame": 2880, "dialogue": "96 97 98 99"}
    assert dialogue_windows(cues, 3.99, 4) == []


@pytest.fixture
def studio():
    for name in ("mediapipe.tasks.python.vision", "cv2", "PIL", "requests", "yt_dlp"):
        pytest.importorskip(name)
    return runpy.run_path(str(STUDIO / "core.py"))


def test_studio_continues_footage_at_each_splice_without_reset_or_seek_jump(studio):
    origin = 192.297
    cuts = [(30, 45), (90, 105)]
    items = [{"start_time": origin + .5, "end_time": origin + 5.5},
             {"start_time": origin + 1, "end_time": origin + 1.5}]
    samples = []
    for first, stop in trim_core.kept_spans(0, 180, cuts):
        item, = studio["broll"].segment_broll(items, origin, first, stop, cuts)
        span = item["_placement"]
        assert span.frames == 120
        for frame in range(stop - first):
            elapsed = span.elapsed(frame / 30)
            if elapsed is not None:
                samples.append(round(elapsed * 30))
    assert samples == list(range(120))
    assert "_placement" not in items[0]


def ffmpeg(*args):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", *map(str, args)], timeout=35)


def footage(path, color, rate, tone, length):
    ffmpeg("-f", "lavfi", "-i", f"color={color}:s=160x90:r={rate}", "-f", "lavfi", "-i",
           f"sine=f={tone}:r=48000", "-t", length, "-c:v", "mpeg4", "-c:a", "aac", path)


@MEDIA
@pytest.mark.parametrize("mode", ["hybrid", "split_screen", "camera_switch"])
def test_studio_modes_use_the_same_overlay_clock(studio, mode, tmp_path, monkeypatch):
    source, insert, output = (str(tmp_path / name) for name in ("blue.mp4", "red.mp4", "clip.mp4"))
    footage(source, "blue", 30, 330, 2)
    footage(insert, "red", 25, 880, 1)
    render = studio["buat_video_" + mode]
    monkeypatch.setitem(render.__globals__, "get_face_detector",
                        lambda cfg: SimpleNamespace(detect=lambda image: SimpleNamespace(detections=[])))
    monkeypatch.setitem(render.__globals__, "detect_video_encoder",
                        lambda cfg: {"name": "cpu", "args": ["-c:v", "libx264"]})
    cfg = SimpleNamespace(track_step=None, track_deadzone=None, track_smooth=None, track_jitter=None,
                          track_snap=None, face_detector="mediapipe", dev_mode=False, dev_mode_with_output=False,
                          dev_mode_with_output_merge=False, box_face_detection=False, split_auto_zoom=False,
                          split_trigger="face", render_output_height=90)
    args = [cfg] if mode == "hybrid" else [[], cfg]
    render(source, output, 0, 2, "16:9", *args,
           broll_data=[{"start_time": .5, "end_time": 1.5, "filepath": insert}])
    pixels = ffmpeg("-i", output, "-vf", "scale=2:2", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    red = [i for i, value in enumerate(pixels[::12]) if value > 200]
    assert 30 in red and min(red) >= 15 and max(red) < 45


@MEDIA
def test_starwish_first_body_frame_after_hook_trim_and_narration(tmp_path, monkeypatch):
    import render
    import voiceover
    from caption_timing import Cue, _stamp

    np = pytest.importorskip("numpy")
    source, insert = tmp_path / "blue.mp4", tmp_path / "red.mp4"
    footage(source, "blue", 30, 330, 8)
    footage(insert, "red", 25, 880, 4)
    monkeypatch.setattr(voiceover, "speech_chunks", lambda *args: [
        ("Intro", 0.5 * np.sin(2 * np.pi * 660 * np.arange(22050) / 44100))])
    result = render.render_interval(
        source, tmp_path, 0, 8, ratio="16:9", render_height=360,
        micro_hooks=[{"start": 0, "end": 3}, {"start": 5, "end": 8}],
        voiceover={"mode": "manual", "script": "Intro"}, cuts=[(30, 45), (90, 105)],
        broll_file=insert, broll_start_frame=0, captions=[Cue(4, 4.8, "Dialog")], subtitle_mode="plain")
    first = 188 + result["voiceover_intro"]["duration_frames"]
    assert result["broll"] == {"file": "red.mp4", "start_seconds": first / 30, "end_seconds": (first + 120) / 30}
    assert _stamp(round((first + 90) * 1000 / 30), 1000) in (tmp_path / "clip.srt").read_text()
    path = tmp_path / "clip.mp4"
    pixels = ffmpeg("-i", path, "-vf", "crop=4:4:90:70", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, 16, 3)[:, 0, :]
    assert len(rgb) == first + 210
    assert np.flatnonzero((rgb[:, 0] > 200) & (rgb[:, 2] < 50)).tolist() == list(range(first, first + 120))
    assert rgb[190, 2] > rgb[190, 0]  # Narration freezes the original blue frame.
    audio = ffmpeg("-i", path, "-ss", (first + 15) / 30, "-t", 1, "-vn", "-ar", 48000, "-ac", 1,
                   "-f", "f32le", "-")
    assert np.argmax(abs(np.fft.rfft(np.frombuffer(audio, "<f4")))) == 330
