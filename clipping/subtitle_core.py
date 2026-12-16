"""Subtitle rules shared by Studio, the YouTube tool and the render workspace.

Only standard-library imports belong here. Public timestamps are in seconds
on the original source timeline.
"""

import html
import math
import re
from typing import NamedTuple


_TAGS = re.compile(r"</?[a-zA-Z][^>]*>")
_MARKERS = re.compile(r"\[[\w\s'’.,♪♫♬♩-]*\]|(?:^[ \t]*|>>[ \t]*)-[ \t]+|>>|[♪♫♬♩]", re.MULTILINE)


def clean_text(text):
    """Normalize printable text without inserting spaces between adjacent tokens."""
    return " ".join("".join(c for c in text if c.isprintable() or c.isspace() or c in "\u200c\u200d").split())


def youtube_text(text):
    """Decode a JSON3 fragment before deciding whether it carries speech."""
    return _TAGS.sub("", html.unescape(text).replace("\u200b", ""))


def clean_youtube_parts(parts):
    """Remove markers even across fragments, preserving their timing boundaries."""
    joined = "".join(text for text, _ in parts)
    cleaned = _MARKERS.sub(lambda m: " " * len(m[0]), joined)
    position = 0
    result = []
    for text, offset in parts:
        stop = position + len(text)
        result.append((re.sub(r"\s+", " ", cleaned[position:stop]), offset))
        position = stop
    return result


class Json3Word(NamedTuple):
    start: float
    end: float
    text: str


class Json3Cue(NamedTuple):
    start: float
    end: float
    text: str
    words: tuple[Json3Word, ...]


def _milliseconds(value):
    if type(value) not in (int, float):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _json3_parts(segments):
    """Keep spelling and spaces from YouTube, including tokens without separators."""
    parts = []
    for segment in segments:
        if not isinstance(segment, dict) or not isinstance(segment.get("utf8"), str):
            continue
        text = youtube_text(segment["utf8"])
        if text.strip():
            # YouTube often omits the first offset when it equals the cue onset.
            offset = _milliseconds(segment.get("tOffsetMs", 0 if not parts else None))
            parts.append((text, offset))
        elif text and parts:
            previous, offset = parts[-1]
            parts[-1] = (previous + text, offset)
    return parts


def _json3_words(parts, start_ms, end_ms, *, estimate_missing):
    """Use the next offset as the end, even for a removed annotation.

    Starwish requires reliable individual offsets. Studio also splits untimed
    words evenly between adjacent known boundaries, never beyond this cue.
    """
    if not estimate_missing and len(parts) < 2:
        return ()
    intervals = []
    for text, offset in parts:
        tokens = text.split()
        if not estimate_missing and tokens:
            if len(tokens) > 1:
                return ()
            # Preserve the source's spaces around punctuation and adjacent words.
            tokens = [text]
        onset = start_ms + offset if offset is not None else None
        if (onset is None or not start_ms <= onset < end_ms
                or (intervals and onset <= intervals[-1][0])):
            if not estimate_missing:
                return ()
            if intervals:
                intervals[-1][1].extend(tokens)
                continue
            onset = start_ms
        intervals.append((onset, tokens))

    words = []
    for index, (left, tokens) in enumerate(intervals):
        if not tokens:
            continue
        right = intervals[index + 1][0] if index + 1 < len(intervals) else end_ms
        step = (right - left) / len(tokens)
        for i, token in enumerate(tokens):
            stop = right if i + 1 == len(tokens) else left + (i + 1) * step
            words.append(Json3Word((left + i * step) / 1000, stop / 1000, token))
    return tuple(words)


def iter_json3_cues(payload, *, estimate_missing=False):
    """Read a JSON3 track in display order, keeping the last update at each onset."""
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        return
    events = {}
    for event in payload["events"]:
        if not isinstance(event, dict) or not isinstance(event.get("segs"), list):
            continue
        start = _milliseconds(event.get("tStartMs", 0 if estimate_missing else None))
        if start is None or start < 0:
            continue
        parts = _json3_parts(event["segs"])
        if parts:
            events[start] = (_milliseconds(event.get("dDurationMs")), parts)

    starts = sorted(events)
    for index, start in enumerate(starts):
        duration, parts = events[start]
        next_start = starts[index + 1] if index + 1 < len(starts) else math.inf
        # A rolling update (including a music marker) ends the previous line.
        if estimate_missing and (duration is None or duration <= 0):
            # Studio historically gives the final fragment one second without a duration.
            last = max((offset for _, offset in parts if offset is not None), default=0)
            duration = max(0, last) + 1000
        end = min(start + duration, next_start) if duration is not None else next_start
        if not math.isfinite(end) or end <= start:
            continue
        parts = clean_youtube_parts(parts)
        text = clean_text("".join(fragment for fragment, _ in parts))
        if text:
            words = _json3_words(parts, start, end, estimate_missing=estimate_missing)
            yield Json3Cue(start / 1000, end / 1000, text, words)


def word_groups(words, limit):
    """Group one sequence without changing its tokens, order or timestamps."""
    # The Studio CLI historically treats non-positive limits as a single group.
    size = limit if limit > 0 else max(1, len(words))
    for index in range(0, len(words), size):
        yield words[index:index + size]


def grouped_segments(words, limit):
    """Build Studio's segment dictionaries for both JSON3 and Whisper."""
    for group in word_groups(words, limit):
        yield {"start": group[0]["start"], "end": group[-1]["end"], "words": group}


def karaoke_windows(times, start, end, *, hold_until_next=False):
    """Return one clipped, non-overlapping interval per word, retaining indices.

    A zero-length window is inactive. Studio's classic renderer holds the
    previous word until the next onset. Timed captions leave pauses unlit.
    """
    cursor = start
    for index, (left, right) in enumerate(times):
        begin = min(end, max(cursor, left))
        if index + 1 < len(times):
            following = times[index + 1][0]
            right = following if hold_until_next else min(right, following)
        stop = max(begin, min(end, right))
        yield begin, stop
        if stop > begin:
            cursor = stop


def karaoke_events(times, start, end, *, hold_until_next=False):
    """Yield visible intervals as (start, end, active index or None for pauses)."""
    cursor = start
    windows = karaoke_windows(times, start, end, hold_until_next=hold_until_next)
    for index, (begin, stop) in enumerate(windows):
        if stop <= begin:
            continue
        if cursor < begin:
            yield cursor, begin, None
        yield begin, stop, index
        cursor = stop
    if cursor < end:
        yield cursor, end, None
