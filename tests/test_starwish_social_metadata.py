"""Offline checks for Qwen drafts and Studio-compatible output."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"


@pytest.fixture(autouse=True)
def agent_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))


def example():
    return dict(title_inggris="How a song takes shape", description_hook="Where does the melody start?",
                description_context="The pianist explains how she writes a new piece.",
                tiktok_caption="Which note comes first? #extra", tiktok_title_id="Dari nada jadi lagu",
                tiktok_caption_id="Mulai dari nada apa?", hashtags=["Piano", "#Music", "piano"],
                keyword_tags=["melody", "piano", "Piano", "writing", "interview", "lesson"])


def test_studio_fields_remove_duplicates_and_use_only_the_actual_source():
    from social_metadata import generate_social, FINAL_FIELDS

    def complete(messages, schema, budget):
        assert messages[-1] == {"role": "user", "content": "A short conversation."}
        fields = schema["properties"]["clips"]["items"]
        assert fields["additionalProperties"] is False and set(fields["required"]) == set(example())
        assert fields["properties"]["keyword_tags"]["maxItems"] == 8
        return {**example(), "source_url": "https://example.invalid", "rank": 99, "video": "../bad"}

    model = SimpleNamespace(complete=complete)
    draft = generate_social("A short conversation.", model, "D5MnF6tq8ao")
    assert all(draft[key] for key in FINAL_FIELDS)
    assert draft["youtube_tags_final"] == ["melody", "piano", "writing", "interview", "lesson"]
    assert draft["youtube_description_final"].endswith("#Piano #Music\n\nSource: https://www.youtube.com/watch?v=D5MnF6tq8ao")
    assert draft["tiktok_caption_final"] == "Which note comes first?\n#Piano #Music"
    assert draft["tiktok_caption_id_final"].endswith("#Piano #Music")
    assert not {"rank", "video", "social_metadata_warnings"} & draft.keys()
    attached = generate_social("A short conversation.", model)
    assert "source_url" not in attached and "Source:" not in attached["youtube_description_final"]


@pytest.mark.parametrize("issue", [{"title_inggris": " "}, {"description_hook": "https://example.invalid"},
                                   {"tiktok_caption_id": "Ada jawabannya. Penasaran?"},
                                   {"hashtags": ["Duplicate", "duplicate"]}, {"keyword_tags": ["same"] * 6}])
def test_invalid_draft_gets_one_retry_or_a_safe_warning(issue):
    from social_metadata import generate_social

    calls = []

    def complete(*args):
        calls.append(1)
        return {**example(), **issue}

    result = generate_social("Speech", SimpleNamespace(complete=complete))
    assert len(calls) == 2 and set(result) == {"social_metadata_warnings"}
    assert "example.invalid" not in str(result)


def test_overflow_and_silence_do_not_invent_copy_or_block_the_render(tmp_path):
    from clipping.providers.base import ContextOverflowError
    from social_metadata import generate_social
    from workspace_job import add_social_drafts

    def overflow(*args):
        raise ContextOverflowError("not for export")

    assert "social_metadata_warnings" in generate_social("Speech", SimpleNamespace(complete=overflow))
    assert "social_metadata_warnings" in generate_social("", None)
    records = [{}]
    add_social_drafts(records, [""], tmp_path)
    assert set(records[0]) == {"social_metadata_warnings"}


@pytest.mark.parametrize("output", ["invalid", '[{"youtube_title_final": "Ambiguous"}]'])
def test_incomplete_batch_does_not_attach_a_draft_to_the_wrong_video(tmp_path, monkeypatch, output):
    import workspace_job as job

    def worker(command, **kwargs):
        Path(command[2]).write_text(output)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(job.subprocess, "run", worker)
    records = [{"video": "a.mp4"}, {"video": "b.mp4"}]
    job.add_social_drafts(records, ["one", "two"], tmp_path)
    assert [r["video"] for r in records] == ["a.mp4", "b.mp4"]
    assert all("social_metadata_warnings" in r and "youtube_title_final" not in r for r in records)


def test_manual_metadata_uses_only_local_dialogue_in_one_batch(tmp_path, monkeypatch):
    import workspace_job as job
    from caption_timing import Cue

    source = tmp_path / "in"
    source.mkdir()
    (source / "source.mp4").touch()
    cues = [Cue(1, 2, "one"), Cue(7, 8, "outside"), Cue(12, 13, "two")]
    monkeypatch.setattr(job, "prepare_transcript", lambda *args: (cues, "en", "whisper_cpu"))
    calls = []

    def worker(command, **kwargs):
        assert command[3] == "social_metadata"
        calls.append(json.loads(kwargs["input"]))
        Path(command[2]).write_text(json.dumps([{"youtube_title_final": "Second", "video": "wrong.mp4"},
                                               {"social_metadata_warnings": ["Invalid draft."]}]))
        return SimpleNamespace(returncode=0)

    def render(source, stage, start, end, **kwargs):
        name = f"clip{kwargs['index']}.mp4"
        (stage / name).touch()
        return dict(start_seconds=start, end_seconds=end, video=name, thumbnail_title=kwargs["thumbnail_title"])

    monkeypatch.setattr(job.subprocess, "run", worker)
    monkeypatch.setattr(job, "render_interval", render)
    ranges = [{"start": 10, "end": 15, "title": "Saved title"}, {"start": 0, "end": 5}]
    job.process(source, tmp_path / "off", None, ranges)
    assert not calls and not (tmp_path / "off/metadata_preview.json").exists()
    job.process(source, tmp_path / "on", None, ranges, social_metadata=True)
    assert calls == [{"video_id": None, "excerpts": ["two", "one"]}]
    manifest = json.loads((tmp_path / "on/metadata.json").read_text())
    assert manifest["thumbnail_title"] == "Saved title" and manifest["video"] == "clip1.mp4"
    first, second = json.loads((tmp_path / "on/metadata_preview.json").read_text())
    assert first["rank"] == 1 and first["start_time"] == 10 and first["youtube_title_final"] == "Second"
    assert second["rank"] == 2 and second["start_time"] == 0 and second["social_metadata_warnings"]


@pytest.mark.parametrize("params", [{"social_metadata": 1}, {"social_metadata": "true"},
                                    {"social_metadata": None}, {"social_metadata": True, "reuse": True}])
def test_invalid_or_incompatible_flag_never_contacts_workspace(params):
    from harness import requested_video
    with pytest.raises(ValueError):
        requested_video(params)
