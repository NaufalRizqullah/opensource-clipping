"""Offline checks for the Studio and Starwish Hook V2 frame clock."""

import json
from array import array
from pathlib import Path
import runpy
import shutil
import subprocess

import pytest

from clipping import hook_core as hooks


def test_absolute_and_relative_hooks_share_the_same_cut_and_trailing_flash():
    # Studio supplies absolute timestamps. Starwish stores offsets from the clip.
    absolute = [{"start_time": 204, "end_time": 207.15}, {"start_time": 193, "end_time": 196}]
    selected = hooks.studio_excerpts(absolute, 192, 195)
    studio = hooks.intro_spans(selected, flash_frames=hooks.transition_frames(), source_start=192, source_end=232)
    agent = hooks.hook_timeline([{"start": 12, "end": 15.15}, {"start": 1, "end": 4}], 40,
                                flash_frames=hooks.WHITE_FLASH_FRAMES)
    for timeline in (studio, agent[:-1]):
        assert [(s.offset_frames, s.flash_start, s.next_frame) for s in timeline] == [(0, 95, 99), (99, 189, 193)]
    assert agent[-1].offset_frames == studio[-1].next_frame
    assert agent[-1].duration == 40
    assert hooks.flash_overlay(studio) == hooks.flash_overlay(agent)
    assert "between(n,95,98)+between(n,189,192)" in hooks.flash_overlay(agent)


def test_only_studio_splits_a_fallback_when_no_moments_were_selected():
    assert hooks.studio_excerpts([], 18, 19.25, 4) == [
        {"start": 18, "end": 18.5}, {"start": 18.5, "end": 19}, {"start": 19, "end": 19.25}]
    assert hooks.selected_ids([], [], 3) == []
    main, = hooks.hook_timeline([], 40, flash_frames=4)
    assert main.offset == 0 and main.flash_frames == 0


@pytest.mark.parametrize("ids", [[-1], [True], ["0"], None, [1], [0] * 4])
def test_model_cannot_choose_outside_the_candidate_list(ids):
    with pytest.raises(ValueError, match="invalid micro-hook"):
        hooks.selected_ids([{"start": 0, "end": 3, "text": "Hello"}], ids, 3)


def test_frame_rounding_does_not_extend_a_quote_or_shift_later_cuts():
    parts = [{"start": i * 4, "end": i * 4 + 3.014} for i in range(6)]
    spans = hooks.hook_timeline(parts, 24, flash_frames=4)
    assert spans[0].content_end == 3
    assert spans[-1].offset_frames == 6 * 94
    with pytest.raises(ValueError, match="outside"):
        hooks.intro_spans(parts, flash_frames=4, source_end=23)
    with pytest.raises(ValueError, match="frame count"):
        hooks.hook_timeline(parts, 24, flash_frames=-1)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
@pytest.mark.parametrize("kind,duration,fps,frames", [
    ("white_flash", 0.12, 30, 4), ("glitch", 0.12, 30, 4), ("white_flash", 0.15, 24, 4)])
def test_studio_transition_uses_same_frame_duration_for_audio_and_picture(tmp_path, kind, duration, fps, frames):
    helpers = runpy.run_path(str(Path(hooks.__file__).parent / "studio" / "v2_helpers.py"))
    output = str(tmp_path / "transition.mp4")
    assert helpers[f"create_{kind}_transition"](output, duration, fps, 96, 160) == output
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_entries", "stream=codec_type,nb_frames,duration", output
    ]))["streams"]
    video, audio = streams
    assert (video["codec_type"], audio["codec_type"]) == ("video", "audio")
    assert int(video["nb_frames"]) == frames == hooks.transition_frames(duration, fps)
    assert float(video["duration"]) == pytest.approx(frames / fps, abs=.001)
    assert float(audio["duration"]) == pytest.approx(frames / fps, abs=.002)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
@pytest.mark.parametrize("glitch", [False, True])
def test_studio_intro_encodes_reordered_cuts_and_audio_in_one_pass(tmp_path, glitch):
    helpers = runpy.run_path(str(Path(hooks.__file__).parent / "studio" / "v2_helpers.py"))
    source = str(tmp_path / "source.mp4")
    output = str(tmp_path / "intro.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=navy:s=96x160:r=25",
                    "-f", "lavfi", "-i", "sine=frequency=480:sample_rate=44100", "-t", "5",
                    "-c:v", "mpeg4", "-c:a", "aac", source], check=True)
    items = [{"start": s, "end": s + 1} for s in (4, 0, 2)]
    spans = hooks.intro_spans(items, flash_frames=4, source_end=5)
    cmd = helpers["intro_command"](source, [source] * 3, spans, glitch=glitch, sharpen=True)
    subprocess.run(cmd + ["-c:v", "libx264", "-r", "30", "-c:a", "aac", output], check=True, timeout=30)
    frames = subprocess.check_output(["ffmpeg", "-v", "error", "-i", output, "-an",
                                      "-pix_fmt", "gray", "-f", "rawvideo", "-"])
    pixels = 96 * 160
    assert len(frames) == 102 * pixels
    # Uniform navy elsewhere. Flash or noise must occupy exactly four frames at each cut.
    transitions = [i for i in range(102) if max(frames[pixels*i:pixels*(i+1)]) > 60]
    assert transitions == [*range(30, 34), *range(64, 68), *range(98, 102)]
    samples = array("h", subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", output, "-vn", "-ac", "1", "-ar", "48000", "-f", "s16le", "-"]))
    assert abs(len(samples) - 102 * 1600) <= 1024
    for first in (30, 64, 98):
        boundary = first * 1600
        assert max(map(abs, samples[boundary - 3200:boundary - 1600])) > 500
        assert max(map(abs, samples[boundary + 1600:boundary + 4800])) < 100
