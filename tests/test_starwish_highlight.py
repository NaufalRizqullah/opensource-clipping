"""Offline checks for the Starwish URL-only entry point and the vLLM shortlist."""

from dataclasses import asdict
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest


AGENT = Path(__file__).resolve().parents[1] / "starwish" / "opensource-clipping"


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


@pytest.mark.parametrize("with_track", [True, False])
def test_url_only_renders_chosen_range_and_writes_manifest(with_track, monkeypatch, tmp_path):
    import workspace_job as job
    from caption_timing import Cue
    from highlight import select_highlight

    cues = [Cue(i, i+5, "PAYOFF" if i == 95 else "Speech") for i in range(0, 100, 5)]
    cues[-1] = Cue(95, 104, "PAYOFF")  # The last subtitle outlasts the media stream.
    calls = []

    download = tmp_path / "tool-output" / "call"
    download.mkdir(parents=True)
    (download / "kR8bhkVAgBY.mp4").touch()
    monkeypatch.setattr(job, "TOOL_OUTPUT", download.parent)
    if with_track:
        (download / "captions.json").write_text(json.dumps({"cues": [asdict(c) for c in cues],
                                                          "source": "youtube_auto", "language": "en"}))

    def run(cmd, **kwargs):
        assert cmd[0] == "/opt/osc-qwen/bin/python" and Path(cmd[1]).name == "qwen_worker.py"
        selected = select_highlight(kwargs["input"], MockQwen())
        Path(cmd[-1]).write_text(json.dumps(selected))
        calls.append("select")
        return subprocess.CompletedProcess(cmd, 0)

    def asr(model, path, stage, language):
        assert path.name == "kR8bhkVAgBY.mp4" and path.is_file()
        model.source = "whisper_cuda"
        calls.append("whisper")
        return cues, "en"

    def render(path, stage, start, end, *, source_offset, index, captions):
        assert path.is_file() and source_offset == 0 and index == 1 and end == 100
        assert 20 <= end-start <= 60 and any(c.text == "PAYOFF" for c in captions)
        calls.append("render")
        for name in ["clip.mp4", "thumbnail.jpg", "clip.srt"]:
            (stage / name).touch()
        return dict(start_seconds=start, end_seconds=end, video="clip.mp4", thumbnail="thumbnail.jpg", subtitle="clip.srt")

    monkeypatch.setattr(job.subprocess, "run", run)
    monkeypatch.setattr(job, "probe", lambda path: {"streams": [{"codec_type": "video", "duration": "100"},
                                                                {"codec_type": "audio"}]})
    monkeypatch.setattr(job, "transcribe_audio", asr)
    monkeypatch.setattr(job, "render_interval", render)
    out = tmp_path / "out"
    job.process(tmp_path / "in", out, "kR8bhkVAgBY")
    assert calls == [*([] if with_track else ["whisper"]), "select", "render"]
    record, = json.loads((out / "metadata.json").read_text())["clips"]
    assert record["caption_source"] == ("youtube_auto" if with_track else "whisper_cuda")
    assert record["selection_mode"] == "automatic" and record["title"] and record["reason"]
    assert record["model"] == "Qwen/Qwen3-4B-AWQ"
    assert len(json.loads((out / "transcript.json").read_text())["cues"]) == len(cues)


def test_no_speech_fails_without_selecting_a_default_range(tmp_path):
    from workspace_job import choose_highlight, RenderError

    with pytest.raises(RenderError, match="needs speech"):
        choose_highlight([], tmp_path)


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

    model = Qwen.__new__(Qwen)
    ids = [1, 5, 42]
    def tokenize(messages, **kwargs):
        assert kwargs == dict(tokenize=True, add_generation_prompt=True, enable_thinking=False)
        return ids

    def generate(inputs, params, use_tqdm):
        assert inputs == [{"prompt_token_ids": ids}] and params["max_tokens"] == 128
        output = SimpleNamespace(text='{"clips":[{"choice":0}]}', finish_reason="stop")
        return [SimpleNamespace(outputs=[output])]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=dict))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(GuidedDecodingParams=dict))
    model.engine = SimpleNamespace(generate=generate)
    model.tokenizer = SimpleNamespace(apply_chat_template=tokenize)
    schema = one_clip_schema({"choice": {"type": "integer", "minimum": 1, "maximum": 2}})
    assert model.token_count([]) == 3
    with pytest.raises(InvalidOutputError):
        model.complete([], schema, 128)
    with pytest.raises(ContextOverflowError):
        model.complete([], schema, 16384)
