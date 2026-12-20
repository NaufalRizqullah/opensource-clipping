import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.fixture(autouse=True)
def agent(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"))


def test_qwen_can_preserve_some_pauses_across_batches():
    from silence_trim import choose_cuts

    gaps = [[20, 40], [80, 96], [115, 130], [150, 180]]

    class Model:
        def complete(self, messages, schema, budget):
            options = json.loads(messages[-1]["content"])["plans"]
            chosen = [[0, 20], [40, 115], [130, 150]] if len(options) == 8 else [[130, 200]]
            return {"plan": next(p["id"] for p in options if p["keep_segments"] == chosen)}

    assert choose_cuts([{"gap": g, "dialogue": []} for g in gaps], 200, Model()) == [gaps[0], gaps[2]]


def test_no_candidate_keeps_whole_source_range_without_qwen(tmp_path, monkeypatch):
    import workspace_job
    monkeypatch.setattr(workspace_job.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected worker"))
    cuts, meta = workspace_job.plan_trim(tmp_path / "unused.mp4", 10, 50, [], tmp_path)
    assert cuts == [] and meta["trim_model"] is None
    assert meta["keep_segments"] == [{"start_time": 10, "end_time": 50}]


def test_silence_trim_is_strictly_opt_in():
    from harness import requested_video
    for bad in (None, 1, "true"):
        with pytest.raises(ValueError, match="silence_trim"):
            requested_video({"silence_trim": bad})


def test_detector_keeps_clip_edges_and_word_onsets(monkeypatch):
    from caption_timing import Cue, Word
    import silence_trim

    diagnostics = b"silence_start: 0\nsilence_end: 1\nsilence_start: 2\nsilence_end: 3\nsilence_start: 4\nsilence_end: 5\nsilence_start: 6\nsilence_end: 7"
    monkeypatch.setattr(silence_trim.subprocess, "run",
                        lambda *a, **kw: subprocess.CompletedProcess([], 0, stderr=diagnostics))
    cues = [Cue(1, 6, "a quiet word", (Word(2.9, 3.2, "word"),))]
    found = silence_trim.pause_candidates("source.mp4", 10, 7, cues, [])
    assert [c["gap"] for c in found] == [[122, 148]]


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
@pytest.mark.parametrize("hook", [None, {"start": 0.0, "end": 0.5}])
def test_render_retimes_multiple_pauses_and_preserves_hook(tmp_path, hook):
    import render
    from caption_timing import Cue, Word

    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-t", "4", "-c:v", "mpeg4",
                    str(source)], check=True)
    cues = [Cue(0, 0.4, "hi", (Word(0, 0.4, "hi"),)), Cue(3.5, 4, "bye", (Word(3.5, 4, "bye"),))]
    record = render.render_interval(source, tmp_path, 0, 4, captions=cues, render_height=360,
                                    cuts=[(30, 45), (60, 75)], hook=hook)
    assert record["has_audio"]
    data = render.probe(tmp_path / "clip.mp4")
    length = 3.5 if hook else 3
    assert all(abs(float(s["duration"]) - length) < 0.04 for s in data["streams"])
    srt = (tmp_path / "clip.srt").read_text()
    assert srt.count("hi") == (2 if hook else 1)
    assert ("00:00:03,000 --> 00:00:03,500" if hook else "00:00:02,500 --> 00:00:03,000") in srt
    ass = (tmp_path / "clip.ass").read_text(encoding="utf-8")
    source_times = "0:00:04.00,0:00:04.50" if hook else "0:00:03.50,0:00:04.00"
    assert any(source_times in line and "bye" in line for line in ass.splitlines())
