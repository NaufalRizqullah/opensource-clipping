"""Offline checks for Starwish YouTube and MP4 highlight selection."""

from contextlib import nullcontext
from dataclasses import asdict
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import pytest


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"


@pytest.fixture(autouse=True)
def agent_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))


class MockQwen:
    def __init__(self):
        self.seen = set()
        self.windows = 0

    def token_count(self, messages):
        return sum(len(m["content"].split()) for m in messages) + 12

    def complete(self, messages, schema, budget):
        assert self.token_count(messages) + budget <= 16384
        content = messages[-1]["content"]
        fields = schema["properties"]["clips"]["items"]["properties"]
        if "choice" in fields:
            self.seen.update(re.findall(r"cue_\d+", content))
            self.windows += 1
            choice = fields["choice"]["enum"][-1] if "PAYOFF" in content else 1
            return {"choice": choice, "viral_score": 99 if "PAYOFF" in content else 40}
        assert "PAYOFF" in content
        return {"title": "A final answer", "reason": "The last exchange resolves the opening question."}


def test_long_transcript_covers_every_cue_and_selects_late_highlight():
    from highlight import select_highlight

    lines = [f"[{i*2} - {i*2+2}] cue_{i} " + "dialogue " * 125 for i in range(410)]
    lines[-1] += "PAYOFF"
    text = "\n".join(lines)
    model = MockQwen()
    assert len(text.split()) > 50000
    chosen = select_highlight(text, model)
    assert model.seen == {f"cue_{i}" for i in range(410)}
    assert chosen["windows_evaluated"] == model.windows >= 4
    assert chosen["start"] >= 760 and chosen["end"] == 820
    assert 20 <= chosen["end"] - chosen["start"] <= 60
    assert chosen["title"] and chosen["reason"]


@pytest.mark.parametrize("source", ["youtube_auto", "youtube_asr", "mp4", "mp4_broll", "gdrive", "tiktok", "instagram"])
@pytest.mark.parametrize("social", [None, False])
def test_no_ranges_defaults_to_one_highlight(source, social, monkeypatch, tmp_path):
    import workspace_job as job
    from caption_timing import Cue
    from highlight import select_highlights

    cues = [Cue(i, i+5, "PAYOFF" if i == 95 else "Speech") for i in range(0, 100, 5)]
    cues[-1] = Cue(95, 104, "PAYOFF")  # The last subtitle outlasts the media stream.
    calls = []

    video_id = "kR8bhkVAgBY" if source.startswith("youtube") else None
    public = source if source in ("gdrive", "tiktok", "instagram") else None
    download = tmp_path / "in" if source.startswith("mp4") else tmp_path / "tool-output" / "call"
    download.mkdir(parents=True)
    name = f"{public or video_id or 'podcast'}.mp4"
    if public:
        from media_parts import split_file
        media = tmp_path / name
        media.write_bytes(b"synthetic video")
        split_file(media, download, public)
    else:
        (download / name).touch()
    broll = None
    if source == "mp4_broll":
        broll = {"file": "insert.mp4"}
        (download / broll["file"]).touch()
    monkeypatch.setattr(job, "TOOL_OUTPUT", tmp_path / "tool-output")
    with_track = source == "youtube_auto"
    if with_track:
        (download / "captions.json").write_text(json.dumps({"cues": [asdict(c) for c in cues],
                                                          "source": "youtube_auto", "language": "en"}))

    def run(cmd, **kwargs):
        assert cmd[0] == sys.executable and Path(cmd[1]).name == "qwen_worker.py"
        assert cmd[3] == "1"
        expected = ["--social"] if social is None else []
        if expected and video_id:
            expected.append(video_id)
        assert cmd[4:] == expected
        selected = select_highlights(kwargs["input"], MockQwen(), int(cmd[3]))
        Path(cmd[2]).write_text(json.dumps(selected))
        calls.append("select")
        return subprocess.CompletedProcess(cmd, 0)

    def asr(model, path, stage, language):
        assert path.name == name and path.is_file()
        model.source = "whisper_cuda"
        calls.append("whisper")
        return cues, "en"

    def render(path, stage, start, end, *, source_offset, index, captions, thumbnail_title, subtitle_mode, **settings):
        assert subtitle_mode == "karaoke"
        assert thumbnail_title == "A final answer"
        assert path.name == name
        if broll:
            assert settings["broll_file"] == download / broll["file"]
        assert path.is_file() and source_offset == 0 and index == 1 and end == 100
        assert 20 <= end-start <= 60 and any(c.text == "PAYOFF" for c in captions)
        calls.append("render")
        for output_name in ["clip.mp4", "thumbnail.jpg", "clip.srt"]:
            (stage / output_name).touch()
        return dict(start_seconds=start, end_seconds=end, video="clip.mp4", thumbnail="thumbnail.jpg", subtitle="clip.srt")

    monkeypatch.setattr(job.subprocess, "run", run)
    monkeypatch.setattr(job, "probe", lambda path: {"streams": [{"codec_type": "video", "duration": "100"},
                                                                {"codec_type": "audio"}]})
    monkeypatch.setattr(job, "transcribe_audio", asr)
    monkeypatch.setattr(job, "render_interval", render)
    out = tmp_path / "out"
    job.process(tmp_path / "in", out, video_id, social_metadata=social, broll=broll, source_platform=public)
    assert calls == [*([] if with_track else ["whisper"]), "select", "render"]
    manifest = json.loads((out / "metadata.json").read_text())
    assert manifest["requested_clips"] == manifest["returned_clips"] == 1
    record, = manifest["clips"]
    assert record["source_platform"] == (public or ("youtube" if video_id else "mp4"))
    if public:
        assert "source_url" not in record
    assert record["caption_source"] == ("youtube_auto" if with_track else "whisper_cuda")
    assert record["selection_mode"] == "automatic" and record["title"] and record["reason"]
    assert record["model"] == "Qwen/Qwen3-4B-GGUF" and record["provider"] == "llama.cpp"
    assert len(json.loads((out / "transcript.json").read_text())["cues"]) == len(cues)


@pytest.mark.parametrize("params", [{}, {"clips": 1}, {"clips": 2}, {"clips": 3, "social_metadata": False}])
def test_mp4_request_goes_straight_to_workspace(tmp_path, monkeypatch, params):
    import harness

    request = tmp_path / "request.json"
    request.write_text(json.dumps({"params": params}))
    monkeypatch.setenv("STARWISH_REQUEST_FILE", str(request))
    monkeypatch.setenv("STARWISH_MCP_URL", "https://example.invalid")
    monkeypatch.setenv("STARWISH_MCP_TOKEN", "test")
    calls = []

    def rpc(self, method, payload, **kwargs):
        if method == "tools/call":
            calls.append(payload["name"])
            assert json.loads(payload["arguments"]["stdin"]) == {"video_id": None, **params}
            return {"content": [{"type": "text", "text": "STARWISH_CPU_CLIP_COMPLETE"}]}
        return {"protocolVersion": "2025-06-18", "tools": [{"name": "run_command"}]}

    monkeypatch.setattr(harness.Workspace, "rpc", rpc)
    harness.main()
    assert calls == ["run_command"]


@pytest.mark.parametrize("has_audio", [False, True])
def test_unusable_mp4_transcript_requests_manual_ranges_before_qwen(tmp_path, monkeypatch, has_audio):
    import workspace_job as job
    from caption_timing import Cue

    source = tmp_path / "in"
    source.mkdir()
    (source / "podcast.mp4").touch()
    streams = [{"codec_type": "video", "duration": "60"}]
    if has_audio:
        streams.append({"codec_type": "audio"})
    monkeypatch.setattr(job, "probe", lambda path: {"streams": streams})
    monkeypatch.setattr(job, "transcribe_audio", lambda *args: ([Cue(5, 12, "Short")], "en"))
    monkeypatch.setattr(job.subprocess, "run", lambda *a, **k: pytest.fail("unexpected worker"))
    with pytest.raises(job.RenderError, match="manual ranges"):
        job.run_job(source, tmp_path / "out", {"video_id": None})
    assert not (tmp_path / "out").exists()


def test_no_speech_fails_without_selecting_a_default_range(tmp_path):
    from workspace_job import choose_highlights, RenderError

    with pytest.raises(RenderError, match="needs speech"):
        choose_highlights([], tmp_path, 1)


@pytest.mark.parametrize("params", [
    {"clips": 2, "ranges": [{"start": 0, "end": 10}]},
    {"youtube_url": "https://youtu.be/kR8bhkVAgBY", "clips": 1, "ranges": []},
    *[{"clips": n} for n in (0, 31, True, 2.5, "3", None)],
    *[{"youtube_url": "https://youtu.be/kR8bhkVAgBY", "clips": n} for n in (0, 31, True, 2.5, "3", None)],
])
def test_invalid_automatic_count_rejected(params):
    from harness import requested_video
    with pytest.raises(ValueError, match="clips"):
        requested_video(params)


@pytest.mark.parametrize("video_id", ["kR8bhkVAgBY", None])
@pytest.mark.parametrize("requested,source_length,expected", [
    (1, 240, 1), (2, 240, 2), (3, 240, 3), (3, 35, 1), (4, 240, 4), (30, 600, 30), (30, 35, 1),
])
def test_automatic_ranked_outputs_and_shortfall(video_id, requested, source_length, expected, monkeypatch, tmp_path):
    from caption_timing import Cue, write_captions
    import qwen_worker
    import workspace_job as job
    import social_metadata

    def draft(excerpt, instance, source):
        assert source == video_id and instance is model
        return {"youtube_title_final": "Draft " + re.search(r"cue_\d+", excerpt)[0]}

    monkeypatch.setattr(social_metadata, "generate_social", draft)

    class RankedQwen(MockQwen):
        rated = 0

        def complete(self, messages, schema, budget):
            fields = schema["properties"]["clips"]["items"]["properties"]
            if "score_1" in fields or "choice" in fields:
                expected_hint = bool(video_id) and "cue_0 " in messages[-1]["content"]
                assert ("10.00-20.00s" in messages[0]["content"]) == expected_hint
                assert "replay heatmap" not in messages[-1]["content"]
            if "score_1" in fields:
                self.windows += 1
                self.seen.update(re.findall(r"cue_\d+", messages[-1]["content"]))
                assert len(fields) <= 12
                scores = {key: 99 - self.rated - i for i, key in enumerate(fields)}
                self.rated += len(fields)
                return scores
            if "choice" in schema["properties"]["clips"]["items"]["properties"]:
                pick = super().complete(messages, schema, budget)
                pick["viral_score"] = 100 - self.windows
                return pick
            cue = re.search(r"cue_\d+", messages[-1]["content"])[0]
            return {"title": cue, "reason": f"Moment beginning at {cue}"}

    model = RankedQwen()
    directory = tmp_path / "tool-output" / "c1" if video_id else tmp_path / "input"
    directory.mkdir(parents=True)
    cues = [Cue(t, t+5, f"cue_{t} PAYOFF") for t in range(0, source_length, 5)]
    if video_id:
        from media_parts import split_stream
        split_stream(BytesIO(b"mp4"), directory, video_id)
        (directory / "replay.json").write_text(json.dumps([dict(start=10, end=20, score=.8)]))
        (directory / "captions.json").write_text(json.dumps({"cues": [asdict(c) for c in cues],
                                                           "language": "en", "source": "youtube_auto"}))
        monkeypatch.setattr(job, "TOOL_OUTPUT", directory.parent)
    else:
        (directory / "podcast.mp4").touch()
        def transcribe(model, path, stage, language):
            assert path == directory / "podcast.mp4"
            model.source = "whisper_cpu"
            return cues, "en"

        monkeypatch.setattr(job, "transcribe_audio", transcribe)
    monkeypatch.setattr(job, "probe", lambda p: {"streams": [{"codec_type": "video", "duration": str(source_length)},
                                                            {"codec_type": "audio"}]})
    monkeypatch.setattr(qwen_worker, "start_qwen", lambda: nullcontext(model))

    def run(cmd, **kwargs):
        assert int(cmd[3]) == requested
        with monkeypatch.context() as worker:
            if requested > 3:
                assert 0 < kwargs["timeout"] <= 600
                for name in ("OSC_SELECTION_DEADLINE", "OSC_CALLS_PER_CLIP"):
                    worker.setenv(name, kwargs["env"][name])
            worker.setattr(sys, "argv", cmd[1:])
            worker.setattr(sys, "stdin", StringIO(kwargs["input"]))
            qwen_worker.main()
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(job.subprocess, "run", run)
    def render(path, stage, start, end, *, index, captions, thumbnail_title, subtitle_mode, **settings):
        assert subtitle_mode == "plain"
        assert thumbnail_title.startswith("cue_")
        assert captions and all(0 <= c.start < c.end <= end-start for c in captions)
        suffix = "" if index == 1 else f"_{index}"
        video, thumb, srt = f"clip{suffix}.mp4", f"thumbnail{suffix}.jpg", f"clip{suffix}.srt"
        (stage / video).touch()
        (stage / thumb).touch()
        write_captions(captions, stage / srt, stage / f"clip{suffix}.ass", subtitle_mode=subtitle_mode)
        return dict(start_seconds=start, end_seconds=end, video=video, thumbnail=thumb, subtitle=srt)
    monkeypatch.setattr(job, "render_interval", render)
    output = tmp_path / "out"
    job.process(tmp_path / "input", output, video_id, clips=requested, subtitle_mode="plain")
    manifest = json.loads((output / "metadata.json").read_text())
    results = manifest["clips"]
    drafts = json.loads((output / manifest["metadata_preview"]).read_text())
    assert len(drafts) == len(results)
    assert manifest["requested_clips"] == requested and manifest["returned_clips"] == len(results) == expected
    assert bool(manifest.get("shortfall_reason")) == (expected < requested)
    if expected > 3:
        assert len(list(output.iterdir())) == 13
        with zipfile.ZipFile(output / manifest["clips_archive"]) as bundle:
            assert bundle.testzip() is None
            assert len(bundle.namelist()) == (expected - 3) * 3
            for result in results[3:]:
                assert result["archive"] == "clips_extra.zip"
                assert result["title"] in bundle.read(result["subtitle"]).decode()
                assert result["video"] in bundle.namelist() and result["thumbnail"] in bundle.namelist()
        assert model.windows < expected
    else:
        assert "clips_archive" not in manifest and not (output / "clips_extra.zip").exists()
    assert model.seen == {f"cue_{c.start}" for c in cues}
    for index, result in enumerate(results):
        assert drafts[index]["video"] == result["video"]
        if video_id is None:
            assert "source_url" not in result and "source_url" not in drafts[index]
        assert drafts[index]["youtube_title_final"] == result["youtube_title_final"] == "Draft " + result["title"]
        assert result["rank"] == index + 1 and result["viral_score"] == 99-index
        if index < 3:
            assert result["title"] in (output / result["subtitle"]).read_text() and (output / result["video"]).is_file()
        else:
            assert drafts[index]["archive"] == result["archive"]
            assert not (output / result["video"]).exists()
        for previous in results[:index]:
            assert result["end_seconds"] <= previous["start_seconds"] or previous["end_seconds"] <= result["start_seconds"]


def test_speech_after_long_silence_is_considered():
    from highlight import select_highlight

    model = MockQwen()
    result = select_highlight("[0 - 2] cue_0 Opening\n[900 - 901] cue_1 PAYOFF", model)
    assert model.seen == {"cue_0", "cue_1"}
    assert result["start"] == 881 and result["end"] == 901


def test_too_short_transcript_does_not_invent_a_cut():
    from clipping.providers.base import ProviderConfigError
    from highlight import select_highlight

    model = MockQwen()
    with pytest.raises(ProviderConfigError):
        select_highlight("[1 - 6] A short sentence.", model)
    assert model.windows == 0


def test_adapter_budgets_exact_input_and_rejects_bad_choices(monkeypatch):
    from clipping.providers.base import ContextOverflowError, InvalidOutputError
    from clipping.providers.shortlist import one_clip_schema
    from qwen_worker import Qwen

    model = Qwen("test.sock")
    ids = [1, 5, 42]
    schema = one_clip_schema({"choice": {"type": "integer", "minimum": 1, "maximum": 2}})
    reply = {"content": '{"clips":[{"choice":2}]}', "stop_type": "eos"}

    def request(path, payload):
        if path == "/apply-template":
            return {"prompt": "formatted"}
        if path == "/tokenize":
            assert payload == {"content": "formatted", "add_special": True, "parse_special": True}
            return {"tokens": ids}
        assert path == "/completion" and payload["prompt"] == ids and payload["n_predict"] == 128
        assert payload["json_schema"] == schema
        return reply

    monkeypatch.setattr(model, "request", request)
    assert model.token_count([]) == 3
    assert model.complete([], schema, 128) == {"choice": 2}
    reply["content"] = '{"clips":[{"choice":0}]}'
    with pytest.raises(InvalidOutputError):
        model.complete([], schema, 128)
    reply["stop_type"] = "limit"
    with pytest.raises(InvalidOutputError, match="did not finish"):
        model.complete([], schema, 128)
    with pytest.raises(ContextOverflowError):
        model.complete([], schema, 16384)
