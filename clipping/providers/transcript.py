"""Provider-independent transcript normalization.

The transcript is untrusted data, never instructions. Normalization keeps the
original timestamps and gaps; it only removes captions that are confidently the
same rolling caption repeated by a caption generator. Meaningful repeated speech
stays in place.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import html
import math
import re


_STAMP_LINE = re.compile(
    r"^\[(?P<start>-?\d+(?:\.\d+)?)\s*-\s*(?P<end>-?\d+(?:\.\d+)?)\]\s?(?P<text>.*)$"
)
_SUBTITLE_TIME = re.compile(
    r"(?P<sh>\d{1,2}):(?P<sm>\d{2}):(?P<ss>\d{2})[,.](?P<sms>\d{1,3})"
    r"\s*-->\s*"
    r"(?P<eh>\d{1,2}):(?P<em>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{1,3})"
)
_TAGS = re.compile(r"</?[a-zA-Z][^>]*>")
_MARKERS = re.compile(r"\[[\w\s'’.,♪♫♬♩-]*\]|(?:^[ \t]*|>>[ \t]*)-[ \t]+|>>|[♪♫♬♩]")
_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class TranscriptEntry:
    start: float
    end: float
    text: str

    def as_line(self) -> str:
        # General format rounds away sub-seconds on long streams.
        def seconds(t):
            return format(t, ".9f").rstrip("0").rstrip(".")
        return f"[{seconds(self.start)} - {seconds(self.end)}] {self.text}".rstrip()


def _seconds(hours, minutes, seconds, millis) -> float:
    return (int(hours) * 3600 + int(minutes) * 60 + int(seconds)
            + int(str(millis).ljust(3, "0")) / 1000)


def _valid(entry: TranscriptEntry) -> bool:
    return (bool(entry.text.strip())
            and math.isfinite(entry.start) and math.isfinite(entry.end)
            and entry.start >= 0 and entry.end >= entry.start)


def clean_caption(text: str) -> str:
    """Decode entities and remove subtitle markup without joining words."""
    text = html.unescape(str(text or "")).replace("\u200b", "")
    text = _TAGS.sub("", text)
    text = _MARKERS.sub(lambda match: " " * len(match.group(0)), text)
    return " ".join(text.split())


def parse_timestamped(text: str) -> list[TranscriptEntry]:
    """Parse the project's compact ``[start - end] caption`` transcript."""
    entries = []
    for line in str(text or "").splitlines():
        match = _STAMP_LINE.match(line.strip())
        if match is None:
            continue
        entries.append(TranscriptEntry(
            float(match["start"]), float(match["end"]), clean_caption(match["text"]),
        ))
    return [entry for entry in entries if _valid(entry)]


def parse_json3(payload) -> list[TranscriptEntry]:
    """Parse YouTube JSON3 caption events, including append events."""
    if isinstance(payload, str):
        import json
        payload = json.loads(payload)
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        return []
    entries: list[TranscriptEntry] = []
    for event in payload["events"]:
        if not isinstance(event, dict):
            continue
        segments = event.get("segs")
        if not isinstance(segments, list):
            continue
        text = clean_caption("".join(
            str(segment.get("utf8", "")) for segment in segments if isinstance(segment, dict)
        ))
        if not text:
            continue
        start = event.get("tStartMs", 0)
        duration = event.get("dDurationMs", 0)
        try:
            start = float(start) / 1000
            end = start + max(float(duration), 0) / 1000
        except (TypeError, ValueError):
            continue
        if event.get("aAppend") and entries:
            previous = entries[-1]
            entries[-1] = TranscriptEntry(previous.start, max(previous.end, end),
                                          (previous.text + " " + text).strip())
            continue
        entries.append(TranscriptEntry(start, end, text))
    return [entry for entry in entries if _valid(entry)]


def parse_subtitle(text: str) -> list[TranscriptEntry]:
    """Parse SRT/WebVTT blocks into timestamped entries."""
    entries = []
    block: list[str] = []

    def flush():
        if not block:
            return
        for index, line in enumerate(block):
            match = _SUBTITLE_TIME.search(line)
            if match is None:
                continue
            caption = clean_caption(" ".join(block[index + 1:]))
            if caption:
                entries.append(TranscriptEntry(
                    _seconds(match["sh"], match["sm"], match["ss"], match["sms"]),
                    _seconds(match["eh"], match["em"], match["es"], match["ems"]),
                    caption,
                ))
            break
        block.clear()

    for line in str(text or "").replace("\ufeff", "").splitlines():
        if not line.strip():
            flush()
        else:
            block.append(line)
    flush()
    return [entry for entry in entries if _valid(entry)]


def parse_any(value) -> list[TranscriptEntry]:
    """Parse a timestamped transcript, JSON3 payload or subtitle text."""
    if isinstance(value, (list, tuple)):
        return normalize_entries([
            entry if isinstance(entry, TranscriptEntry)
            else TranscriptEntry(float(entry["start"]), float(entry["end"]), str(entry["text"]))
            for entry in value
        ])
    if isinstance(value, dict):
        return normalize_entries(parse_json3(value))
    text = str(value or "")
    timestamped = parse_timestamped(text)
    if timestamped:
        return normalize_entries(timestamped)
    if text.lstrip().startswith("{") or '"events"' in text:
        try:
            parsed = parse_json3(text)
        except ValueError:
            parsed = []
        if parsed:
            return normalize_entries(parsed)
    return normalize_entries(parse_subtitle(text))


def _overlap_words(previous: list[str], current: list[str]) -> int:
    """Length of the longest suffix of ``previous`` that prefixes ``current``."""
    for size in range(min(len(previous), len(current)), 0, -1):
        if previous[-size:] == current[:size]:
            return size
    return 0


def _rolling_merge(previous: TranscriptEntry, entry: TranscriptEntry):
    """Return the merged caption only when this is confidently rolling text."""
    if not previous.text or not entry.text:
        return None
    if entry.start >= previous.end and entry.start != previous.start:
        return None
    if entry.text == previous.text:
        return TranscriptEntry(previous.start, max(previous.end, entry.end), previous.text)
    old, new = previous.text.split(), entry.text.split()
    if not old or not new:
        return None
    if new[:len(old)] == old:
        # Cumulative rolling caption: the newer event repeats all older words.
        return TranscriptEntry(previous.start, max(previous.end, entry.end), entry.text)
    overlap = _overlap_words(old, new)
    if overlap and overlap >= max(2, math.ceil(len(old) * 0.8)) and len(new) > overlap:
        merged = " ".join(old + new[overlap:])
        return TranscriptEntry(previous.start, max(previous.end, entry.end), merged)
    return None


def dedupe_rolling(entries: list[TranscriptEntry]) -> list[TranscriptEntry]:
    """Drop only confidently duplicated rolling captions."""
    result: list[TranscriptEntry] = []
    for entry in entries:
        if result:
            merged = _rolling_merge(result[-1], entry)
            if merged is not None:
                result[-1] = merged
                continue
        result.append(entry)
    return result


def merge_fragments(entries: list[TranscriptEntry]) -> list[TranscriptEntry]:
    """Join adjacent caption fragments without moving any timestamp."""
    result: list[TranscriptEntry] = []
    for entry in entries:
        if result:
            previous = result[-1]
            gap = entry.start - previous.end
            sentence_end = previous.text.rstrip().endswith((".", "!", "?"))
            if (not sentence_end and -0.02 <= gap <= 0.12
                    and entry.end - previous.start <= 10
                    and len(previous.text) + len(entry.text) <= 400):
                result[-1] = TranscriptEntry(previous.start, max(previous.end, entry.end),
                                             (previous.text + " " + entry.text).strip())
                continue
        result.append(entry)
    return result


def normalize_entries(entries: list[TranscriptEntry]) -> list[TranscriptEntry]:
    """Sort stable entries, drop empties and collapse rolling duplicates."""
    cleaned = [entry for entry in entries if _valid(entry)]
    cleaned.sort(key=lambda entry: (entry.start, entry.end))
    return merge_fragments(dedupe_rolling(cleaned))


def render_transcript(entries: list[TranscriptEntry]) -> str:
    return "\n".join(entry.as_line() for entry in entries)


def normalize_transcript(value) -> str:
    """Return a compact ``[start - end]`` transcript from any supported input."""
    return render_transcript(parse_any(value))


def transcript_hash(value) -> str:
    """Stable hash for cache keys; never stores caption text in diagnostics."""
    digest = hashlib.sha256()
    for entry in parse_any(value):
        digest.update(f"{entry.start:.3f}|{entry.end:.3f}|{entry.text}\n".encode("utf-8"))
    return digest.hexdigest()


def transcript_duration(value) -> float:
    if isinstance(value, list) and all(isinstance(entry, TranscriptEntry) for entry in value):
        entries = value
    else:
        entries = parse_any(value)
    return max((entry.end for entry in entries), default=0.0)
