from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.fixture(autouse=True)
def agent_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "starwish" / "opensource-clipping"))


def test_candidates_use_whole_cues_or_words_and_keep_to_the_clip():
    from caption_timing import Cue, Word
    from hook_v2 import candidates

    words = tuple(Word(i, i + 1, f" {i}") for i in range(7, 14))
    cues = [Cue(0, 1, "one"), Cue(1, 3, "two"), Cue(3, 6, "whole cue"),
            Cue(7, 14, "long cue", words), Cue(17.01, 19, "short cue")]
    items = candidates(cues, 18)
    assert [(i["start"], i["end"], i["text"]) for i in items] == [
        (0, 3, "one two"), (3, 6, "whole cue"), (7, 10, "7 8 9"), (10, 13, "10 11 12")]
    assert not candidates([Cue(0.001, 3, "less than 90 frames")], 3)
    assert not candidates([Cue(0, 1, "one"), Cue(2, 4, "two")], 4)


def test_qwen_orders_distinct_excerpts_and_captions_follow_the_same_clock():
    from caption_timing import Cue, prepend_hook_cues
    from clip_ranges import hook_timeline
    from hook_v2 import candidates, select_items

    cues = [Cue(i * 5, i * 5 + 3, text) for i, text in enumerate(("first", "second", "third", "fourth"))]
    options = candidates(cues, 18)
    class Model:
        def complete(self, messages, schema, budget):
            allowed = schema["properties"]["clips"]["items"]["properties"]["ids"]["items"]["enum"]
            assert allowed == [0, 1, 2, 3]
            return {"ids": [3, 0, 2]}
    selected = select_items(options, Model())
    timeline = hook_timeline([options[i] for i in selected], 18)
    result = prepend_hook_cues(cues, timeline)
    assert [c.text for c in result] == ["fourth", "first", "third", *[c.text for c in cues]]
    assert [(c.start, c.end) for c in result] == [(0, 3), (3, 6), (6, 9), *[(9+c.start, 9+c.end) for c in cues]]


@pytest.mark.parametrize("picks,expected", [([], []), ([0], [0]), ([0, 1, 2], [0]), ([0, 2, 3], [0, 3])])
def test_joint_selection_does_not_fill_weak_slots(picks, expected):
    from hook_v2 import select_items

    options = [{"start": a, "end": a+3, "text": text} for a, text in
               [(0, "The clinic opens late"), (3.9, "This continues"), (9, "the clinic opens late!"),
                (13, "A new emergency team arrived")]]
    class Model:
        def complete(self, *args):
            return {"ids": picks}

    assert select_items(options, Model()) == expected


def test_short_transcript_skips_hook_without_starting_model(tmp_path, monkeypatch):
    import workspace_job
    from caption_timing import Cue

    monkeypatch.setattr(workspace_job.subprocess, "run", lambda *args, **kw: pytest.fail("Unexpected model run"))
    plan = workspace_job.plan_micro_hooks([Cue(0, 1, "hello")], 1, tmp_path)
    assert plan["items"] == [] and plan["duration_seconds"] == 0 and plan["reason"]


@pytest.mark.parametrize("ids", [[], [1], [1, 0]])
def test_workspace_renders_only_selected_moments(tmp_path, monkeypatch, ids):
    import json
    import workspace_job
    from caption_timing import Cue

    def worker(command, **kwargs):
        Path(command[2]).write_text(json.dumps(ids))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(workspace_job.subprocess, "run", worker)
    cues = [Cue(0, 3, "opening"), Cue(7, 11, "second thought")]
    plan = workspace_job.plan_micro_hooks(cues, 12, tmp_path)
    assert [item["text"] for item in plan["items"]] == [cues[i].text for i in ids]
    assert plan["reason"]
    assert plan["duration_seconds"] == pytest.approx(sum(cues[i].end - cues[i].start + 4/30 for i in ids))


@pytest.mark.parametrize("params", [{"hook_v2": 1}, {"hook_v2": None},
                                    {"hook_v2": True, "hook": {"start": 0, "end": 1}}])
def test_rejects_invalid_hook_request(params):
    from harness import requested_video

    with pytest.raises(ValueError, match="hook_v2"):
        requested_video(params)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_render_retimes_multiple_pauses_and_preserves_hook_v2(tmp_path):
    from caption_timing import Cue
    from render import probe, render_interval, video_stream

    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x72:rate=30",
                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "5",
                    "-c:v", "mpeg4", str(source)], check=True)
    cues = [Cue(0, 1, "first"), Cue(1.750001, 1.750002, "sub-millisecond"),
            Cue(2, 3, "second"), Cue(4, 5, "third")]
    intro = [{"start": 4, "end": 5}, {"start": 0, "end": 1}, {"start": 2, "end": 3}]
    result = render_interval(source, tmp_path, 0, 5, captions=cues, render_height=360, subtitle_mode="plain",
                             cuts=[(30, 45), (90, 105)], micro_hooks=intro)
    assert result["has_audio"] and result["caption_count"] == 6
    media = probe(tmp_path / "clip.mp4")
    assert abs(float(video_stream(media)["duration"]) - 7.4) < 0.04
    blocks = (tmp_path / "clip.srt").read_text().strip().split("\n\n")
    assert result["caption_count"] == len(blocks)
    assert [block.splitlines()[2] for block in blocks] == ["third", "first", "second", "first", "second", "third"]
    assert [block.splitlines()[1] for block in blocks[:4]] == [
        "00:00:00,000 --> 00:00:01,000", "00:00:01,133 --> 00:00:02,133",
        "00:00:02,267 --> 00:00:03,267", "00:00:03,400 --> 00:00:04,400",
    ]
    assert "00:00:06,400 --> 00:00:07,400" in blocks[5]

    # Decode rather than inspect the filter string: protect all three whites,
    # including the trailing one, and both neighbouring picture frames.
    pixels = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / "clip.mp4"),
                                      "-an", "-vf", "scale=36:64", "-pix_fmt", "gray", "-f", "rawvideo", "-"])
    size = 36 * 64
    whites = [i for i in range(len(pixels) // size) if min(pixels[i * size:(i + 1) * size]) >= 250]
    assert whites == [*range(30, 34), *range(64, 68), *range(98, 102)]
    from array import array
    samples = array("h", subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(tmp_path / "clip.mp4"), "-map", "0:a:0",
        "-ac", "1", "-ar", "48000", "-f", "s16le", "-"]))
    for first_frame in (30, 64, 98):
        start = first_frame * 1600
        assert max(map(abs, samples[start + 480:start + 4320])) > 500
        assert max(map(abs, samples[start - 2400:start - 1200])) < 100
        assert max(map(abs, samples[start + 7600:start + 8800])) < 100
