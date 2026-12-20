"""Offline narration tests using deterministic audio instead of model downloads."""

from pathlib import Path
import shutil
import subprocess
import wave

import pytest


@pytest.fixture
def vo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"))
    import voiceover
    return voiceover


@pytest.mark.parametrize("bad", [None, False, {}, {"mode": "off", "voice": "F1"},
    {"mode": "auto", "script": "hello"}, {"mode": "auto", "language": "xx"},
    {"mode": "auto", "voice": "../F1"}, {"mode": "auto", "style": "other"},
    {"mode": "manual"}, {"mode": "manual", "script": "   "},
    {"mode": "manual", "script": "x" * 281}, {"mode": "manual", "script": "<speak>text</speak>"}])
def test_invalid_narration_rejected_before_download(vo, bad):
    import harness

    with pytest.raises(ValueError, match="voiceover"):
        harness.requested_video({"voiceover": bad})


def test_qwen_receives_bounded_dialogue_and_returns_only_text(vo, tmp_path):
    class Model:
        def complete(self, messages, schema, budget):
            assert "bahasa Indonesia" in messages[0]["content"]
            assert messages[1]["content"] == "dialogue"
            assert budget > 30
            return {"script": "Satu   topik. Dua orang."}

    result = vo.write_script({"text": "dialogue", "language": "id", "style": "reaction"}, Model())
    assert result == "Satu topik. Dua orang."
    assert vo.spoken_text("Apa itu IGD?", "id") == "<id>Apa itu i ge de?</id>"
    assert vo.spoken_text("What is AI?", "en") == "<en>What is A I?</en>"
    with pytest.raises(ValueError, match="dialogue"):
        vo.resolve_script({"mode": "auto"}, [], tmp_path)


def test_phrase_timing_and_hook_offsets(vo, tmp_path, monkeypatch):
    from caption_timing import Cue, Word
    np = pytest.importorskip("numpy")

    def speech(script, language, voice):
        assert script == "Halo. Apa kabar?" and language == "id" and voice == "F1"
        yield "Halo.", np.full(11025, 0.3)
        yield "Apa kabar?", np.full(44100, 0.5)

    monkeypatch.setattr(vo, "speech_chunks", speech)
    intro = vo.prepare_intro({"mode": "manual", "script": "Halo. Apa kabar?"}, [], tmp_path, "_2")
    with wave.open(str(intro.path), "rb") as audio:
        assert audio.getnframes() == intro.frames * 1470 and audio.getframerate() == 44100
    dialogue = [Cue(0, 1, "Teaser"), Cue(1, 2, "Utama", (Word(1, 2, "Utama"),))]
    cues = vo.insert_cues(dialogue, intro, 1)
    assert [c.text for c in cues] == ["Teaser", "Halo.", "Apa kabar?", "Utama"]
    assert cues[0] == dialogue[0]
    assert cues[1].end - cues[1].start == pytest.approx(0.25)
    assert cues[2].end - cues[2].start == pytest.approx(1)
    assert cues[-1].words[0].start == 1 + intro.duration
    assert all(a.end <= b.start for a, b in zip(cues, cues[1:]))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
@pytest.mark.parametrize("with_hook", [True, False])
def test_narrated_intro_retains_original_dialogue_and_srt(vo, tmp_path, monkeypatch, with_hook):
    import render
    from caption_timing import Cue
    np = pytest.importorskip("numpy")

    src = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=white:s=320x180:r=30:d=2",
                    "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000:duration=2",
                    "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
    def speech(*args):
        yield "Halo!", 0.5 * np.sin(2 * np.pi * 880 * np.arange(22050) / 44100)

    monkeypatch.setattr(vo, "speech_chunks", speech)
    hook = {"start": 0, "end": 0.5} if with_hook else None
    result = render.render_interval(src, tmp_path, 0, 2, render_height=360, hook=hook,
                                    captions=[Cue(0.8, 1.7, "Asli")], subtitle_mode="off",
                                    voiceover={"mode": "manual", "script": "Halo!"})
    entry = result["voiceover_intro"]
    start = 0.5 if with_hook else 0
    assert entry["start_seconds"] == start
    assert result["caption_count"] == 2
    assert result["duration_seconds"] == pytest.approx(2 + start + entry["duration_seconds"], abs=0.04)
    from caption_timing import _stamp
    text = (tmp_path / "clip.srt").read_text()
    assert _stamp(round((start + entry["duration_seconds"] + 0.8) * 1000), 1000) in text
    assert text.index("Halo!") < text.index("Asli")
    audio = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / "clip.mp4"),
                                     "-vn", "-ar", "48000", "-ac", "1", "-f", "f32le", "-"])
    samples = np.frombuffer(audio, "<f4")
    def frequency(t):
        part = samples[round(t*48000):round(t*48000)+9600]
        return np.argmax(abs(np.fft.rfft(part))) * 5

    if with_hook:
        assert frequency(0.1) == 330
    assert frequency(start + 0.25) == 880
    assert frequency(start + entry["duration_seconds"] + 0.2) == 330
    # Duration alone cannot detect a frozen intro running into the dialogue:
    # FFmpeg caps the final output even if the last body frames were lost.
    pixels = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(tmp_path / "clip.mp4"), "-an",
        "-vf", "crop=8:8:iw/2-4:ih/4,scale=1:1,format=gray",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-",
    ])
    first = round(start * 30)
    body = first + entry["duration_frames"]
    assert len(pixels) == body + 60
    assert max(pixels[first:body]) < 140
    assert min(pixels[body:]) > 200
