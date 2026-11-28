"""Read a public YouTube caption track or transcribe local audio in the CPU workspace."""

import html
import json
import math
import re
import wave
from urllib.parse import parse_qs, urlsplit

from caption_timing import Cue, Word


def _number(value):
    if isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


_YOUTUBE_MARKERS = re.compile(r"\[[\w\s'’.,♪♫♬♩-]*\]|(?:^[ \t]*|>>[ \t]*)-[ \t]+|>>|[♪♫♬♩]", re.MULTILINE)


def _clean_youtube_parts(parts):
    # An annotation can span several JSON3 fragments. Replace it with spaces
    # of the same length so each fragment keeps its own timing boundary.
    joined = "".join(text for text, _ in parts)
    cleaned = _YOUTUBE_MARKERS.sub(lambda m: " " * len(m[0]), joined)
    offset = 0
    result = []
    for text, time_ms in parts:
        stop = offset + len(text)
        result.append((re.sub(r"\s+", " ", cleaned[offset:stop]), time_ms))
        offset = stop
    return result


def _timed_words(parts, start, end):
    # A manual caption often has one JSON3 segment for its whole sentence.
    # Word highlighting needs individual offsets from the source.
    if len(parts) < 2 or any(len(text.split()) > 1 for text, _ in parts):
        return ()
    starts = []
    for index, (_, offset) in enumerate(parts):
        if offset is None and index == 0:
            offset = 0
        if offset is None or offset < 0:
            return ()
        timestamp = start + offset / 1000
        if timestamp >= end or (starts and timestamp <= starts[-1]):
            return ()
        starts.append(timestamp)
    return tuple(Word(a, b, text) for a, b, (text, _) in zip(starts, [*starts[1:], end], parts)
                 if text.strip())


def parse_json3(payload):
    """Return nonempty cues on the original source timeline, in seconds."""
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        return []
    events = {}
    for event in payload["events"]:
        if not isinstance(event, dict) or not isinstance(event.get("segs"), list):
            continue
        start_ms = _number(event.get("tStartMs"))
        if start_ms is None or start_ms < 0:
            continue
        parts = []
        for seg in event["segs"]:
            if not isinstance(seg, dict) or not isinstance(seg.get("utf8"), str):
                continue
            text = html.unescape(seg["utf8"]).replace("\u200b", "")
            text = re.sub(r"</?(?:i|b|u|font)(?:\s[^>]*)?>", "", text, flags=re.IGNORECASE)
            if text.strip():
                parts.append((text, _number(seg.get("tOffsetMs"))))
            elif text and parts:
                previous, offset = parts[-1]
                parts[-1] = (previous + text, offset)
        if parts:
            # A later update at exactly the same time is the displayed version.
            events[start_ms / 1000] = (_number(event.get("dDurationMs")), parts)

    starts = sorted(events)
    cues = []
    for index, start in enumerate(starts):
        duration_ms, parts = events[start]
        next_start = starts[index + 1] if index + 1 < len(starts) else math.inf
        # Rolling captions may outlive their successor. End at that transition.
        end = min(start + duration_ms / 1000, next_start) if duration_ms is not None else next_start
        if not math.isfinite(end) or end <= start:
            continue
        parts = _clean_youtube_parts(parts)
        text = " ".join("".join(fragment for fragment, _ in parts).split())
        if text:
            cues.append(Cue(start, end, text, _timed_words(parts, start, end)))
    return cues


def _tracks(info, preferred_language):
    auto = info.get("automatic_captions") or {}
    original = info.get("language") or next((k[:-5] for k in auto if k.endswith("-orig")), None)
    languages = [lang.lower() for lang in (preferred_language, original, "en") if lang]
    candidates = []
    for source, tracks in (("youtube_manual", info.get("subtitles") or {}), ("youtube_auto", auto)):
        for key, formats in tracks.items():
            language = key.removesuffix("-orig")
            if key == "live_chat":
                continue
            lang = language.lower()
            rank = min((i * 2 + int(lang != tag) for i, tag in enumerate(languages)
                        if lang.split("-")[0] == tag.split("-")[0]), default=2 * len(languages))
            for fmt in formats:
                url = fmt.get("url")
                if fmt.get("ext") == "json3" and url and "tlang" not in parse_qs(urlsplit(url).query):
                    candidates.append((rank, source != "youtube_manual", language, source, url))
    # Preserve the extractor's client/format preference within a language.
    return sorted(candidates, key=lambda item: item[:2])


def get_youtube_track(video_id, stage, preferred_language=None):
    """Get one usable full-video track. Empty/unavailable tracks allow ASR fallback."""
    from yt_dlp import YoutubeDL
    from yt_dlp.networking.exceptions import RequestError
    from yt_dlp.utils import DownloadError, ExtractorError

    if not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube video ID.")
    options = {
        "quiet": True, "no_warnings": True, "noplaylist": True, "cachedir": False,
        "skip_download": True, "ignore_no_formats_error": True, "socket_timeout": 15,
        "extractor_retries": 1, "paths": {"temp": str(stage)},
        "js_runtimes": {"node": {}}, "extractor_args": {"youtube": {"skip": ["translated_subs"]}},
    }
    seen = set()
    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info("https://www.youtube.com/watch?v=" + video_id, download=False)
            for _, _, language, source, url in _tracks(info or {}, preferred_language):
                if url in seen:
                    continue
                seen.add(url)
                try:
                    with ydl.urlopen(url) as response:
                        cues = parse_json3(json.load(response))
                except (ValueError, OSError, RequestError):
                    continue
                if cues:
                    return cues, language, source
    except (DownloadError, ExtractorError, OSError, RequestError):
        pass
    return [], None, "none"


class WhisperTranscriber:
    def __init__(self):
        self.model = None
        self.source = "none"

    def transcribe(self, path, language=None):
        """Transcribe the mono 16 kHz PCM16 WAV produced by transcribe_audio."""
        import numpy as np
        from faster_whisper import WhisperModel

        language = language.lower().split("-")[0] if language else None
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getcomptype()) != (1, 16000, 2, "NONE"):
                raise ValueError("Whisper expects mono 16 kHz PCM16 WAV audio.")
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)
        if not samples.size:
            return [], language
        samples /= 32768.0
        if self.model is None:
            from ctranslate2 import get_cuda_device_count

            precision = "float16" if get_cuda_device_count() else "int8"
            self.model = WhisperModel("/opt/whisper-medium", device="auto", compute_type=precision,
                                      cpu_threads=2, local_files_only=True)
            backend = self.model.model
            self.source = f"whisper_{backend.device}"
            print(f"Whisper medium: {backend.device}, {backend.compute_type}", flush=True)
        segments, info = self.model.transcribe(samples, language=language, task="transcribe",
                                               word_timestamps=True, vad_filter=True, beam_size=3)
        cues = []
        for segment in segments:
            text = segment.text.strip()
            if not text or segment.end <= segment.start:
                continue
            words = tuple(Word(w.start, w.end, w.word) for w in segment.words or ()
                          if w.word.strip() and w.end > w.start)
            cues.append(Cue(segment.start, segment.end, text, words))
        return cues, info.language
