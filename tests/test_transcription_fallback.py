"""Subtitle -> Whisper fallback contracts, including recovery after a Whisper failure."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import clipping
from clipping.config import build_config


ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.youtube.com/watch?v=test123"


def _load_engine(monkeypatch, fake_ydl):
    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=fake_ydl))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=object))
    source = ROOT / "clipping/engine.py"
    spec = importlib.util.spec_from_file_location("_fallback_engine", source)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine


def test_subtitle_download_falls_back_to_available_language(monkeypatch, tmp_path):
    destination = tmp_path / "video_asli.mp4"
    langs = []

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, *args, **kwargs):
            return {
                "language": "ja",
                "subtitles": {"ja": [{"ext": "json3"}]},
                "automatic_captions": {"ja": [{"ext": "json3"}]},
            }

        def download(self, urls):
            if self.opts.get("skip_download"):
                lang = self.opts["subtitleslangs"][0]
                langs.append(lang)
                if lang == "ja":
                    destination.with_suffix(".ja.json3").write_text("subs", encoding="utf-8")
            else:
                destination.write_text("video", encoding="utf-8")

    engine = _load_engine(monkeypatch, FakeYDL)
    files = engine.download_youtube_subtitles(URL, str(destination))
    # Probe metadata only after en/id were unavailable, then download Japanese.
    assert langs == ["en", "id", "ja"]
    assert files == [str(destination.with_suffix(".ja.json3"))]
    assert destination.with_suffix(".ja.json3").read_text(encoding="utf-8") == "subs"


def test_download_video_uses_language_fallback_before_media(monkeypatch, tmp_path):
    destination = tmp_path / "video_asli.mp4"
    events = []

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, *args, **kwargs):
            return {"language": "ja", "automatic_captions": {"ja": [{"ext": "json3"}]}}

        def download(self, urls):
            if self.opts.get("skip_download"):
                lang = self.opts["subtitleslangs"][0]
                events.append(f"subs:{lang}")
                if lang == "ja":
                    destination.with_suffix(".ja.json3").write_text("subs", encoding="utf-8")
            else:
                events.append("video")
                destination.write_text("video", encoding="utf-8")

    engine = _load_engine(monkeypatch, FakeYDL)
    engine.download_video(URL, str(destination), use_dlp_subs=True, use_replay_heatmap=False)
    assert events == ["subs:en", "subs:id", "subs:ja", "video"]
    assert destination.with_suffix(".ja.json3").is_file()


def _runner(tmp_path, monkeypatch, engine, *extra_args):
    monkeypatch.chdir(tmp_path)
    cfg = build_config(["--url", URL, *extra_args])
    cfg.api_key_gemini = "test"
    for name in ("diarization", "metadata", "studio", "hook_manager", "voiceover"):
        monkeypatch.setattr(clipping, name, SimpleNamespace(), raising=False)
    monkeypatch.setattr(clipping, "engine", engine, raising=False)
    source = ROOT / "clipping/runner.py"
    spec = importlib.util.spec_from_file_location("clipping._test_fallback_runner", source)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner, cfg


def test_whisper_failure_recovers_with_youtube_subtitles_even_without_heatmap(tmp_path, monkeypatch):
    calls = SimpleNamespace(transcribe=0, subtitle_download=0, parsed=[], analyzed=[])

    def download_video(url, destination, *args, **kwargs):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(b"video")
        return []  # No replay heatmap available.

    def download_youtube_subtitles(url, destination, cookies=None):
        calls.subtitle_download += 1
        path = Path(destination).with_suffix(".ja.json3")
        path.write_text("subs", encoding="utf-8")
        return [str(path)]

    def parse_subtitles(path, max_words_per_subtitle=5):
        calls.parsed.append(path)
        return "caption from youtube", ["segment"]

    def transcribe(*args, **kwargs):
        calls.transcribe += 1
        raise RuntimeError("synthetic CUDA failure")

    def analyze(transcript, cfg):
        calls.analyzed.append((transcript, cfg.replay_peaks))
        raise RuntimeError("stop at inference")

    engine = SimpleNamespace(
        download_video=download_video,
        download_youtube_subtitles=download_youtube_subtitles,
        parse_youtube_json3_subs=parse_subtitles,
        transcribe_video=transcribe,
        analyze_with_ai=analyze,
    )
    runner, cfg = _runner(tmp_path, monkeypatch, engine, "--layout", "gaming-split")

    with pytest.raises(RuntimeError, match="stop at inference"):
        runner.run_pipeline(cfg)

    assert calls.transcribe == 1
    assert calls.subtitle_download == 1
    assert calls.parsed == [str(Path(cfg.file_video_asli).with_suffix(".ja.json3"))]
    assert calls.analyzed == [("caption from youtube", [])]


def test_whisper_failure_retries_on_cpu_when_subtitles_unavailable(tmp_path, monkeypatch):
    calls = SimpleNamespace(transcribe=[], analyzed=[])

    def download_video(url, destination, *args, **kwargs):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(b"video")
        return []

    def download_youtube_subtitles(url, destination, cookies=None):
        return []

    def parse_subtitles(path, max_words_per_subtitle=5):
        return "", []

    def transcribe(path, **kwargs):
        calls.transcribe.append(kwargs)
        if len(calls.transcribe) == 1:
            raise RuntimeError("synthetic CUDA failure")
        return "caption from whisper", ["segment"]

    def analyze(transcript, cfg):
        calls.analyzed.append(transcript)
        raise RuntimeError("stop at inference")

    engine = SimpleNamespace(
        download_video=download_video,
        download_youtube_subtitles=download_youtube_subtitles,
        parse_youtube_json3_subs=parse_subtitles,
        transcribe_video=transcribe,
        analyze_with_ai=analyze,
    )
    runner, cfg = _runner(tmp_path, monkeypatch, engine)

    with pytest.raises(RuntimeError, match="stop at inference"):
        runner.run_pipeline(cfg)

    assert len(calls.transcribe) == 2
    retry = calls.transcribe[1]
    assert retry["device"] == "cpu"
    assert retry["compute_type"] == "int8"
    assert retry["whisper_model_instance"] is None
    assert calls.analyzed == ["caption from whisper"]


def test_all_transcription_paths_failing_reports_original_error(tmp_path, monkeypatch, capsys):
    calls = SimpleNamespace(transcribe=[], analyzed=[])

    def download_video(url, destination, *args, **kwargs):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        Path(destination).write_bytes(b"video")
        return []

    def download_youtube_subtitles(url, destination, cookies=None):
        return []

    def parse_subtitles(path, max_words_per_subtitle=5):
        return "", []

    def transcribe(path, **kwargs):
        calls.transcribe.append(kwargs)
        raise RuntimeError(f"synthetic failure #{len(calls.transcribe)}")

    def analyze(*args, **kwargs):
        calls.analyzed.append(True)
        return []

    engine = SimpleNamespace(
        download_video=download_video,
        download_youtube_subtitles=download_youtube_subtitles,
        parse_youtube_json3_subs=parse_subtitles,
        transcribe_video=transcribe,
        analyze_with_ai=analyze,
    )
    runner, cfg = _runner(tmp_path, monkeypatch, engine)

    with pytest.raises(RuntimeError, match=r"synthetic failure #1"):
        runner.run_pipeline(cfg)

    assert len(calls.transcribe) == 2
    assert not calls.analyzed
    output = capsys.readouterr().out
    assert "synthetic failure #1" in output
    assert "synthetic failure #2" in output
