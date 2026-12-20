from contextlib import nullcontext
from io import StringIO
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.fixture(autouse=True)
def agent_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"))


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


def test_agent_limits_match_workspace_defaults():
    import yaml
    from hook_v2 import DEFAULT_HOOK_V2_ITEMS
    from caption_timing import DEFAULT_WORDS_PER_SUB

    manifest = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping" / "agent.yaml"
    fields = yaml.safe_load(manifest.read_text(encoding="utf-8"))["inputs"]["params"]["properties"]
    assert fields["hook_v2"]["default"] is False
    for key, low, default, high in [("words_per_sub", 1, DEFAULT_WORDS_PER_SUB, 15),
                                     ("hook_v2_items", 2, DEFAULT_HOOK_V2_ITEMS, 6)]:
        spec = fields[key]
        assert spec["type"] == "integer"
        assert (spec["minimum"], spec["default"], spec["maximum"]) == (low, default, high)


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
    assert (plan["requested_items"], plan["returned_items"]) == (3, 0)


def test_workspace_rejects_repeated_moments_from_worker(tmp_path, monkeypatch):
    import workspace_job
    from caption_timing import Cue

    def worker(command, **kwargs):
        Path(command[2]).write_text("[1, 0]")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(workspace_job, "run_worker", worker)
    with pytest.raises(workspace_job.RenderError, match="invalid Hook V2 selections"):
        workspace_job.plan_micro_hooks([Cue(0, 3, "one idea"), Cue(6, 9, "One idea!")], 12, tmp_path)


@pytest.mark.parametrize("params,limit,words", [
    ({}, 3, 5),
    ({"hook_v2_items": 2, "words_per_sub": 1}, 2, 1),
    ({"hook_v2_items": 6, "words_per_sub": 15}, 6, 15),
])
def test_workspace_passes_limit_to_qwen_and_groups_display_separately(tmp_path, monkeypatch, params, limit, words):
    from caption_timing import Cue, Word
    import qwen_worker
    import workspace_job as job

    (tmp_path / "source.mp4").touch()
    cues = []
    for i in range(6):
        start = i * 6
        timed = tuple(Word(start + j / 2, start + (j + 1) / 2, f" w{i}_{j}") for j in range(10))
        cues.append(Cue(start, start + 5, "".join(w.text for w in timed).strip(), timed))
    monkeypatch.setattr(job, "prepare_transcript", lambda *args: (cues, "id", "whisper_cpu"))

    class Model:
        def complete(self, messages, schema, budget):
            ids = schema["properties"]["clips"]["items"]["properties"]["ids"]
            assert ids["maxItems"] == limit and ids["minItems"] == 0
            assert ids["items"]["enum"] == list(range(6))
            assert f"up to {limit} " in messages[0]["content"]
            return {"ids": list(reversed(range(limit)))}

    def run(command, **kwargs):
        with monkeypatch.context() as worker:
            worker.setattr(sys, "argv", command[1:])
            worker.setattr(sys, "stdin", StringIO(kwargs["input"]))
            worker.setattr(qwen_worker, "start_qwen", lambda: nullcontext(Model()))
            qwen_worker.main()
        return subprocess.CompletedProcess(command, 0)

    def render(*args, **settings):
        assert settings["words_per_sub"] == words
        assert len(settings["captions"]) == 6 * ((10 + words - 1) // words)
        assert [part["text"] for part in settings["micro_hooks"]] == [c.text for c in reversed(cues[:limit])]
        return {}

    records = []
    monkeypatch.setattr(job.subprocess, "run", run)
    monkeypatch.setattr(job, "render_interval", render)
    monkeypatch.setattr(job, "finish_render", lambda stage, out, clips, *args: records.extend(clips))
    job.process(tmp_path, tmp_path / "out", None, [{"start": 0, "end": 36}], hook_v2=True, **params)
    intro = records[0]["hook_v2"]
    assert intro["requested_items"] == intro["returned_items"] == limit
    assert intro["duration_seconds"] == pytest.approx(limit * (5 + 4 / 30))
    assert "reason" not in intro


@pytest.mark.parametrize("key,invalid", [
    ("words_per_sub", [0, 16, True, "5", 2.5, None]),
    ("hook_v2_items", [1, 7, False, "3", 3.0, None]),
])
def test_limits_checked_before_download_or_inference(tmp_path, key, invalid):
    from harness import requested_video
    from workspace_job import process

    for value in invalid:
        with pytest.raises(ValueError, match=key):
            requested_video({key: value})
        with pytest.raises(ValueError, match=key):
            process(tmp_path, tmp_path / "out", None, **{key: value})


def test_selection_rejects_extra_ids_for_smaller_limit():
    from hook_v2 import select_items

    class Model:
        def complete(self, *args):
            return {"ids": [0, 1, 2]}

    options = [{"start": i, "end": i + 3, "text": str(i)} for i in (0, 5, 10)]
    with pytest.raises(ValueError, match="invalid micro-hook"):
        select_items(options, Model(), hook_v2_items=2)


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
    assert (plan["requested_items"], plan["returned_items"]) == (3, len(ids))
    assert plan["duration_seconds"] == pytest.approx(sum(cues[i].end - cues[i].start + 4/30 for i in ids))


@pytest.mark.parametrize("params", [{"hook_v2": 1}, {"hook_v2": None},
                                    {"hook_v2": True, "hook": {"start": 0, "end": 1}}])
def test_rejects_invalid_hook_request(params):
    from harness import requested_video

    with pytest.raises(ValueError, match="hook_v2"):
        requested_video(params)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_six_hooks_keep_full_video_audio_and_word_timed_srt(tmp_path):
    from caption_timing import Cue, Word, clip_cues
    from render import probe, render_interval

    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=navy:s=160x90:r=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "24",
                    "-c:v", "mpeg4", "-c:a", "aac", str(source)], check=True)
    intro = [{"start": i, "end": i + 3} for i in range(0, 24, 4)]
    words = tuple(Word(i / 4, (i + 1) / 4, f" w{i}") for i in range(12))
    line = "".join(w.text for w in words).strip()
    cues = clip_cues([Cue(0, 3, line, words)], 0, 24, words_per_sub=15)
    result = render_interval(source, tmp_path, 0, 24, captions=cues, render_height=360, subtitle_mode="plain",
                             micro_hooks=intro, words_per_sub=15)
    assert result["caption_count"] == 2 and result["words_per_sub"] == 15
    srt = (tmp_path / "clip.srt").read_text()
    assert srt.count(line) == 2 and "00:00:18,800 --> 00:00:21,800" in srt
    streams = probe(tmp_path / "clip.mp4")["streams"]
    durations = {s["codec_type"]: float(s["duration"]) for s in streams}
    assert durations == pytest.approx({"audio": 42.8, "video": 42.8}, abs=0.02)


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
