"""Offline checks for the Starwish caption policy and lazy Whisper loading."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import wave

import pytest


@pytest.fixture(autouse=True)
def agent_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"))


@pytest.mark.parametrize("settings", [
    {"whisper_model": "tiny"}, {"whisper_model": "../model"}, {"whisper_model": None},
    {"whisper_device": "gpu"}, {"whisper_device": False}, {"whisper_device": []},
    {"subtitle_source": "off"}, {"subtitle_source": None}, {"subtitle_source": "youtube"},
])
def test_invalid_options_and_youtube_only_on_mp4_fail_before_io(tmp_path, settings):
    import harness
    import workspace_job

    with pytest.raises(ValueError, match=next(iter(settings))):
        harness.requested_video(settings)
    with pytest.raises(ValueError, match=next(iter(settings))):
        workspace_job.process(tmp_path, tmp_path / "out", None, **settings)


@pytest.mark.parametrize("settings", [{"use_dlp_subs": 1}, {"use_dlp_subs": None},
                                      {"use_dlp_subs": False, "subtitle_source": "auto"}])
def test_studio_switch_is_strict_and_exclusive(settings):
    from harness import requested_video

    with pytest.raises(ValueError, match="use_dlp_subs"):
        requested_video(settings)


@pytest.mark.parametrize("source,available,expected", [
    ("auto", True, "youtube_manual"), ("auto", False, "whisper_cpu"),
    ("youtube", True, "youtube_manual"), ("whisper", True, "whisper_cpu"),
])
def test_caption_source_controls_full_transcript_and_render(tmp_path, monkeypatch, source, available, expected):
    import workspace_job as job
    from caption_timing import Cue

    video_id = "D5MnF6tq8ao"
    folder = tmp_path / "tool" / "video"
    folder.mkdir(parents=True)
    (folder / f"{video_id}.mp4").touch()
    monkeypatch.setattr(job, "TOOL_OUTPUT", folder.parent)
    if available:
        (folder / "captions.json").write_text(json.dumps({
            "source": "youtube_manual", "language": "id",
            "cues": [{"start": 1, "end": 2, "text": "YouTube", "words": []}],
        }))
    calls = []

    def transcribe(model, path, stage, language):
        calls.append((model.model_name, model.device, language))
        model.source = "whisper_cpu"
        model.runtime = dict(whisper_model=model.model_name, whisper_device="cpu", whisper_compute_type="int8")
        return [Cue(1, 2, "Whisper")], "id"

    def render(path, stage, start, end, *, captions, **settings):
        assert captions[0].text == ("Whisper" if expected == "whisper_cpu" else "YouTube")
        (stage / "clip.mp4").touch()
        return {"video": "clip.mp4"}

    monkeypatch.setattr(job, "probe", lambda path: {"streams": [{"codec_type": "audio"}]})
    monkeypatch.setattr(job, "transcribe_audio", transcribe)
    monkeypatch.setattr(job, "render_interval", render)
    out = tmp_path / "out"
    job.process(tmp_path / "in", out, video_id, [{"start": 0, "end": 4}], subtitle_source=source,
                subtitle_language="id", whisper_device="cpu", whisper_model="base", subtitle_mode="off")
    clip = json.loads((out / "metadata.json").read_text())["clips"][0]
    transcript = json.loads((out / "transcript.json").read_text())
    assert clip["subtitle_source"] == transcript["subtitle_source"] == source
    assert clip["caption_source"] == transcript["source"] == expected
    if expected == "whisper_cpu":
        assert calls == [("base", "cpu", "id")]
        assert clip["whisper_model"] == transcript["whisper_model"] == "base"
        assert clip["whisper_compute_type"] == "int8"
    else:
        assert not calls and "whisper_model" not in clip and "whisper_model" not in transcript


@pytest.mark.parametrize("gap", [False, True])
def test_youtube_only_never_starts_whisper_when_captions_missing(tmp_path, monkeypatch, gap):
    import workspace_job as job

    source = tmp_path / "source.mp4"
    source.touch()
    if gap:
        (tmp_path / "captions.json").write_text(json.dumps({
            "source": "youtube_auto", "language": "en",
            "cues": [{"start": 1, "end": 2, "text": "Hello", "words": []}],
        }))
    monkeypatch.setattr(job, "tool_media", lambda *args: source)
    monkeypatch.setattr(job, "transcribe_audio", lambda *args, **kwargs: pytest.fail("Unexpected transcription"))
    with pytest.raises(job.RenderError, match="YouTube captions"):
        job.process(tmp_path / "in", tmp_path / "out", "D5MnF6tq8ao", [{"start": 10, "end": 20}],
                    subtitle_source="youtube")


@pytest.fixture
def wav(tmp_path):
    pytest.importorskip("numpy")
    path = tmp_path / "asr.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * 1600)
    return path


@pytest.mark.parametrize("name,device,precision", [
    ("base", "cpu", "int8"), ("small", "cuda", "float16"), ("large-v3", "cuda", "float16"),
])
def test_alternative_models_are_pinned_verified_and_loaded_once(monkeypatch, wav, name, device, precision):
    import caption_sources as cs

    revision, size, digest = cs._WHISPER_DOWNLOADS[name]
    assert len(revision) == 40 and len(digest) == 64
    dummy = b"synthetic weights"
    monkeypatch.setitem(cs._WHISPER_DOWNLOADS, name, (revision, size, hashlib.sha256(dummy).hexdigest()))
    monkeypatch.setattr(cs.shutil, "disk_usage", lambda path: SimpleNamespace(free=size + 100))
    calls = []

    def download(**options):
        calls.append("download")
        assert options["repo_id"] == f"Systran/faster-whisper-{name}" and options["revision"] == revision
        assert options["token"] is False and Path(options["cache_dir"]).parent == wav.parent
        folder = Path(options["cache_dir"])
        folder.mkdir()
        for filename in options["allow_patterns"]:
            (folder / filename).write_bytes(dummy)
        if name == "large-v3":
            assert (folder / "vocabulary.json").exists() and (folder / "preprocessor_config.json").exists()
        else:
            assert (folder / "vocabulary.txt").exists()
        return str(folder)

    def load(path, **options):
        calls.append("load")
        assert Path(path).parent == wav.parent and options["local_files_only"]
        assert options["device"] == device and options["compute_type"] == precision
        return SimpleNamespace(model=SimpleNamespace(device=device, compute_type=precision),
                               transcribe=lambda *a, **kw: ([], SimpleNamespace(language="en")))

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 1))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=load))
    worker = cs.WhisperTranscriber(name, device)
    assert not calls
    worker.transcribe(wav)
    worker.transcribe(wav)
    assert calls == ["download", "load"]
    assert worker.runtime == dict(whisper_model=name, whisper_device=device, whisper_compute_type=precision)
    worker.model = None  # Release VRAM for Qwen, then transcribe another gap.
    worker.transcribe(wav)
    assert calls == ["download", "load", "load"]


def test_requested_cuda_requires_a_gpu_before_model_download(monkeypatch, wav):
    import caption_sources as cs

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=None))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 0))
    monkeypatch.setattr(cs, "_model_path", lambda *args: pytest.fail("Unexpected model download"))
    with pytest.raises(ValueError, match="whisper_device=cuda"):
        cs.WhisperTranscriber("large-v3", "cuda").transcribe(wav)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
@pytest.mark.parametrize("platform", [None, "gdrive", "tiktok", "instagram"])
def test_mp4_whisper_renders_through_last_spoken_word(tmp_path, monkeypatch, platform):
    pytest.importorskip("numpy")
    import workspace_job as job

    root, out = tmp_path / "in", tmp_path / "out"
    root.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=navy:s=160x90:r=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "3",
                    "-c:v", "mpeg4", "-c:a", "aac", str(root / "source.mp4")], check=True)

    def transcribe(samples, **kwargs):
        assert len(samples) >= 48000 and kwargs["language"] == "id"
        words = [SimpleNamespace(word="Satu", start=1, end=2), SimpleNamespace(word=" dua", start=2, end=3)]
        return [SimpleNamespace(text="Satu dua", words=words, start=1, end=3)], SimpleNamespace(language="id")

    def load(path, **options):
        assert path == "/opt/whisper-medium" and options["device"] == "cpu" and options["compute_type"] == "int8"
        return SimpleNamespace(model=SimpleNamespace(device="cpu", compute_type="int8"), transcribe=transcribe)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=load))
    if platform:
        from media_parts import split_file
        transfer = tmp_path / "tools" / "call"
        transfer.mkdir(parents=True)
        split_file(root / "source.mp4", transfer, platform)
        (root / "source.mp4").unlink()
        monkeypatch.setattr(job, "TOOL_OUTPUT", transfer.parent)
    job.run_job(root, out, dict(video_id=None, source_platform=platform, ranges=[{"start": 0, "end": 3}], whisper_device="cpu",
                                subtitle_source="whisper", subtitle_language="id", subtitle_mode="plain",
                                words_per_sub=1, render_height=360))
    clip = json.loads((out / "metadata.json").read_text())["clips"][0]
    assert clip["source_platform"] == (platform or "mp4")
    assert json.loads((out / "transcript.json").read_text())["source_platform"] == clip["source_platform"]
    assert clip["caption_source"] == "whisper_cpu" and clip["caption_count"] == 2
    assert "00:00:02,000 --> 00:00:03,000\ndua" in (out / "clip.srt").read_text()
    streams = job.probe(out / "clip.mp4")["streams"]
    assert {s["codec_type"]: float(s["duration"]) for s in streams} == pytest.approx(
        {"audio": 3, "video": 3}, abs=0.02)


@pytest.mark.parametrize("problem,match", [("disk", "disk"), ("network", "download"),
                                           ("missing", "Incomplete"), ("corrupt", "SHA-256")])
def test_model_errors_stop_before_inference(tmp_path, monkeypatch, problem, match):
    import caption_sources as cs

    def download(**options):
        if problem == "network":
            raise OSError("Private signed URL")
        if problem == "corrupt":
            for filename in options["allow_patterns"]:
                (tmp_path / filename).write_bytes(b"corrupt")
        return str(tmp_path)

    free = 0 if problem == "disk" else 10**10
    monkeypatch.setattr(cs.shutil, "disk_usage", lambda path: SimpleNamespace(free=free))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    with pytest.raises(ValueError, match=match) as exc:
        cs._model_path("small", tmp_path)
    assert "signed URL" not in str(exc.value)
