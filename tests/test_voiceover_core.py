"""Offline checks for commentary shared by Studio and Starwish."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from clipping import hook_core, trim_core, voiceover_core as core


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"))
    import voiceover
    return voiceover


@pytest.mark.parametrize("language", ["id", "en"])
@pytest.mark.parametrize("style", ["summary", "analysis", "reaction", "lesson"])
def test_commentary_style_matches_studio(agent, style, language):
    pytest.importorskip("google.genai")
    from clipping import voiceover

    instruction = core.style_instruction(style, language)
    prompt = voiceover.get_commentary_prompt("Dialog", style, language, "short")
    assert instruction in prompt

    class Model:
        def complete(self, messages, schema, budget):
            assert instruction in messages[0]["content"]
            assert messages[1]["content"] == "Dialog"
            return {"script": "Intro."}

    request = {"text": "Dialog", "style": style, "language": language}
    assert agent.write_script(request, Model()) == "Intro."


def test_trimmed_dialogue_for_whisper_json3_and_untimed_captions():
    clip = {"keep_segments": [{"start_time": 10, "end_time": 12},
                              {"start_time": 13, "end_time": 16}]}
    spans = trim_core.studio_spans(clip, SimpleNamespace(), 10, 16)
    intervals = [(s["start_time"], s["end_time"]) for s in trim_core.source_segments(10, 16, spans)]
    segments = [
        {"start": 9, "end": 13, "text": "luar halo hapus", "words": [
            {"word": "luar", "start": 9, "end": 10},
            {"word": "halo", "start": 10, "end": 11},
            {"word": "hapus", "start": 12, "end": 13}]},
        {"start": 12, "end": 14, "words": [{"word": " dunia!", "start": 13, "end": 14}]},
        {"start": 14, "end": 15, "text": "Lanjut."},
        {"start": 16, "end": 18, "text": "luar"},
    ]
    assert core.studio_dialogue(segments, intervals) == "halo dunia! Lanjut."
    assert not trim_core.studio_spans(clip, SimpleNamespace(no_segment_trim=True), 10, 16)
    assert core.studio_dialogue(segments, [(10, 16)]) == "halo hapus dunia! Lanjut."
    assert core.studio_dialogue(segments, [(20, 21)]) == ""
    text = core.dialogue_text(["awal", "x" * 5000, "akhir"], limit=4000)
    assert len(text) == 4000 and text.startswith("awal") and text.endswith("akhir")


def test_intro_matches_sample_grid_and_does_not_round_per_phrase():
    assert core.FPS == hook_core.FPS == trim_core.FPS
    assert core.AUDIO_RATE == trim_core.AUDIO_RATE
    spans, frames = core.phrase_timing([1471, 1469], 44100)
    assert spans == [(5880, 7351), (13231, 14700)]
    assert frames == 17
    assert core.samples_for_frames(frames, 44100) == 24990
    assert core.samples_for_frames(frames) == 27200
    assert core.studio_frames(.513, ()) == 31
    assert core.studio_frames(None, [{"end": .5}]) == 30
    assert core.studio_frames(None, []) == 150


@pytest.mark.parametrize("seconds", [0, -1, float("inf"), float("nan")])
def test_invalid_probe_durations_trigger_fallback(seconds):
    with pytest.raises(ValueError, match="duration"):
        core.studio_frames(seconds, [])


@pytest.mark.parametrize("counts", [[], [0], [1470, -1]])
def test_empty_or_invalid_phrases_are_rejected(counts):
    with pytest.raises(ValueError, match="voiceover"):
        core.phrase_timing(counts, 44100)
