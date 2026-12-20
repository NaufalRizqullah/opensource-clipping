from fractions import Fraction
import json
import shutil
import subprocess

import pytest

from extension.agent.starwish.preview_pause import preview_pause, retime_srt


def test_cues_before_inside_across_and_after_the_cut():
    text = ("1\n00:00:00,000 --> 00:00:00,500\nfirst\n\n"
            "2\n00:00:00,500 --> 00:00:01,100\nsecond\n\n"
            "3\n00:00:01,100 --> 00:00:01,200\nremoved\n\n"
            "4\n00:00:01,200 --> 00:00:02,500\nnew\nline\n\n")
    assert retime_srt(text, 1000, 2000) == (
        "1\n00:00:00,000 --> 00:00:00,500\nfirst\n\n"
        "2\n00:00:00,500 --> 00:00:01,000\nsecond\n\n"
        "3\n00:00:01,000 --> 00:00:01,500\nnew\nline\n\n")
    assert retime_srt("1\n00:00:00,200 --> 00:00:03,200\nspans both sides", 1000, 2000) == (
        "1\n00:00:00,200 --> 00:00:02,200\nspans both sides\n\n")
    assert retime_srt("", 1000, 2000) == ""


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg is required")
@pytest.mark.parametrize("with_audio", [False, True])
def test_manual_pause_keeps_frame_count_audio_and_srt_in_step(tmp_path, with_audio):
    video = tmp_path / "source.mp4"
    srt = tmp_path / "source.srt"
    dest = tmp_path / "preview"
    inputs = ["-f", "lavfi", "-i", "testsrc2=size=96x160:rate=30"]
    if with_audio:
        inputs += ["-f", "lavfi", "-i", "sine=frequency=420:sample_rate=44100"]
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *inputs, "-t", "2", "-c:v", "mpeg4", str(video)], check=True)
    srt.write_text("1\n00:00:01,500 --> 00:00:02,000\nafter\n\n", encoding="utf-8")
    # Snap to frames 15 and 30. Both video and text must lose exactly half a second.
    preview_pause(video, srt, dest, Fraction("0.512"), Fraction("1.012"))
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=nb_frames,codec_type,duration", "-of", "json", str(dest / "clip.mp4")
    ]))["streams"]
    assert int(streams[0]["nb_frames"]) == 45
    assert [s["codec_type"] for s in streams] == (["video", "audio"] if with_audio else ["video"])
    assert all(float(s["duration"]) == pytest.approx(1.5, abs=0.001) for s in streams)
    assert (dest / "clip.srt").read_text() == "1\n00:00:01,000 --> 00:00:01,500\nafter\n\n"
    with pytest.raises(FileExistsError):
        preview_pause(video, srt, dest, Fraction("0.5"), Fraction("1"))
