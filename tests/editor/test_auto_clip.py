"""Offline selection, storage boundaries and transport checks for Auto Clip."""
import shutil
import subprocess
import wave
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from web.api.editor import auto, highlights
from web.links.server import public_address, restrict_network


def test_selector_preserves_distinct_adjacent_time_ranges(monkeypatch):
    import numpy as np
    def vectors(texts, _):
        return np.array([[1., 0.] if "kopi" in t else [0., 1.] for t in texts])

    monkeypatch.setattr(highlights, "embeddings", vectors)
    words = [dict(start=i*1000, end=(i+1)*1000, text=text) for i, text in
             enumerate("tentang bulan dan bintang minum tiga gelas kopi".split())]
    result = highlights.select(words, 8000, 2, 4, "kopi", None)
    assert [(a,b) for a,b,_ in result] == [(4000,8000),(0,4000)]
    assert highlights.select([], 1000, 8, 60, "", None) == [(0,1000,"")]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
@pytest.mark.parametrize("delay", [0, 160])
def test_transcription_follows_decoded_audio_time(monkeypatch, tmp_path, delay):
    # Simulate a social video whose first audio sample follows its first frame.
    source = tmp_path / "source.mkv"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=1:r=30",
        "-itsoffset", str(delay/1000), "-f", "lavfi", "-i",
        "sine=frequency=440:sample_rate=16000:duration=1",
        "-c:v", "ffv1", "-c:a", "pcm_s16le", str(source)
    ], check=True)

    def recognize(path, **kwargs):
        with wave.open(path, "rb") as wav:
            assert wav.getframerate() == 16000 and wav.getnchannels() == 1
            assert wav.getnframes() == 16000
            samples = wav.readframes(16000)
        onset = next(i for i, byte in enumerate(samples) if byte) // 2
        assert abs(onset - 16*delay) <= 1
        return [], SimpleNamespace(language="en")

    monkeypatch.setattr(highlights, "speech_model", lambda: SimpleNamespace(transcribe=recognize))
    highlights.transcribe(source, {"duration":1000,"audio":"pcm_s16le"}, tmp_path,
                          auto.Options(), lambda _:None)


def test_subtitle_import_is_local_and_keeps_groups():
    options = auto.Options(srt="1\n00:00:00,000 --> 00:00:01,000\nHalo semua\n\n"
                              "2\n00:00:02,000 --> 00:00:03,000\nSelamat datang")
    groups, origin = highlights.transcribe(None, {"duration":4000}, None, options, None)
    assert origin == "srt" and len(groups)==2
    assert groups[1]["words"][0]["start"] == 2.0
    assert groups[0]["words"][1]["estimated"]


@pytest.mark.parametrize("url", ["file:///etc/test", "http://example.org/a", "https://user:key@example.org",
                                 "https://localhost:5173/api/jobs", "https://example.org:9000"])
def test_bad_source_rejected_before_enqueue(url):
    with pytest.raises(HTTPException):
        auto.resolve(auto.Options(url=url),"localhost:5173")


def test_unsupported_or_ambiguous_source_rejected(monkeypatch):
    with pytest.raises(ValidationError):
        auto.Options(seconds=0)
    with pytest.raises(ValidationError):
        auto.Options(count=999)
    with pytest.raises(HTTPException):
        auto.resolve(auto.Options(url="https://example.org",upload_id="a"*32),"localhost")
    monkeypatch.delenv("OSC_LINK_IMPORT",raising=False)
    with pytest.raises(HTTPException):
        auto.resolve(auto.Options(url="https://example.org"),"localhost")


@pytest.mark.parametrize("ip", ["127.0.0.1","::1","::ffff:127.0.0.1","169.254.169.254","10.1.1.1","224.1.1.1"])
def test_link_worker_refuses_non_public_destinations(ip):
    assert not public_address(ip)
    with pytest.raises(PermissionError):
        restrict_network("socket.connect", (None, (ip,443)))


def test_worker_does_not_persist_url_tokens(monkeypatch):
    job = {}
    monkeypatch.setenv("OSC_LINK_IMPORT","1")
    monkeypatch.setattr(auto.jobs,"create_job",lambda **kw: job.update(kw) or "test")
    monkeypatch.setattr(auto.worker,"schedule",lambda *_:None)
    auto.start(auto.Options(url="https://example.org/video?token=private"), "localhost")
    assert "private" not in str(job)
    assert job["config"]["auto"]
