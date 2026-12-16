"""Shared edit decisions for 30 fps clips. Frame intervals are half-open."""

from dataclasses import replace
from itertools import product
import math


FPS = 30
AUDIO_RATE = 48000
_EPS = 1e-6  # Metadata timestamps are saved to six decimal places.


def frame_count(length):
    """Include a partial last frame without rounding up floating-point noise."""
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Invalid trim duration.")
    return max(1, math.ceil(length * FPS - 1e-8))


def kept_spans(start, end, cuts):
    """Invert ordered internal frame gaps. Never remove either clip edge."""
    spans = []
    for left, right in cuts:
        if type(left) is not int or type(right) is not int or not start < left < right < end:
            raise ValueError("Pause boundaries must be ordered internal frames.")
        spans.append((start, left))
        start = right
    spans.append((start, end))
    return spans


def pause_candidates(events, length, cues):
    """Keep only internal quiet gaps, with two frames of breathing room per side."""
    candidates = []
    begin = None
    for kind, stamp in events:
        if kind == "start":
            begin = float(stamp)
            continue
        stop = float(stamp)
        if begin is not None and 0 < begin < stop < length - 1 / FPS:
            # Round inward and leave a little room for breaths and consonants on both sides.
            left, right = math.ceil(begin * FPS) + 2, math.floor(stop * FPS) - 2
            nearby = [c for c in cues if c.end > begin - 4 and c.start < stop + 4]
            if (right > left and nearby
                    and not any(left <= w.start * FPS < right for c in nearby for w in c.words)):
                before = [c for c in nearby if c.start < stop][-2:]
                after = [c for c in nearby if c.start >= stop][:2]
                context = [{"frames": [round(c.start * FPS), round(c.end * FPS)], "text": c.text[:200]}
                           for c in before + after]
                candidates.append({"gap": [left, right], "dialogue": context})
        begin = None
    return candidates


def trim_options(candidates, frames):
    """Present at most eight safe combinations at a time, keeping model output bounded."""
    for i in range(0, len(candidates), 3):
        group = candidates[i:i + 3]
        begin = candidates[i - 1]["gap"][1] if i else 0
        end = candidates[i + 3]["gap"][0] if i + 3 < len(candidates) else frames
        options = [[item["gap"] for item, cut in zip(group, flags) if cut]
                   for flags in product((False, True), repeat=len(group))]
        plans = [{"id": n, "keep_segments": kept_spans(begin, end, cuts)} for n, cuts in enumerate(options)]
        yield group, options, plans


def source_segments(start, end, spans):
    """Export retained frame spans as absolute source seconds, preserving the last partial frame."""
    return [{"start_time": round(start + a / FPS, 6), "end_time": round(min(end, start + b / FPS), 6)}
            for a, b in spans]


def segment_frames(segments, start, end, *, internal_only=False):
    """Validate absolute keep_segments and recover their clip-relative frames.

    Studio may trim the outer edges. Starwish only removes internal pauses,
    so saved Starwish decisions must cover both original endpoints.
    """
    if not isinstance(segments, (list, tuple)) or not segments:
        raise ValueError("Expected nonempty keep_segments.")
    count = frame_count(end - start)
    spans = []
    previous = start
    for segment in segments:
        try:
            left, right = segment["start_time"], segment["end_time"]
            if isinstance(left, bool) or isinstance(right, bool):
                raise ValueError
            if internal_only and (type(left) not in (float, int) or type(right) not in (float, int)):
                raise ValueError
            left, right = float(left), float(right)
        except (KeyError, ValueError, TypeError, OverflowError):
            raise ValueError("Invalid keep_segments timestamps.") from None
        if not (previous - _EPS <= left < right <= end + _EPS):
            raise ValueError("Unordered or out-of-range keep_segments.")
        a = round((left - start) * FPS)
        b = count if abs(right - end) <= _EPS else round((right - start) * FPS)
        if b <= a or (spans and a < spans[-1][1]):
            raise ValueError("Each retained segment needs at least one full output frame.")
        if internal_only and ((not spans and abs(left - start) > _EPS) or (spans and a == spans[-1][1])):
            raise ValueError("Invalid saved pause boundaries.")
        spans.append((a, b))
        previous = right
    if internal_only and abs(previous - end) > _EPS:
        raise ValueError("Invalid saved keep_segments endpoint.")
    return spans


def studio_spans(clip, cfg, start, end):
    """Use the same retained frames for commentary and Studio's main render."""
    segments = clip.get("keep_segments")
    if not segments or len(segments) <= 1 or getattr(cfg, "no_segment_trim", False):
        return []
    return segment_frames(segments, start, end)


def removed_spans(spans, frames):
    """Return all gaps, including any trimmed edges of a Studio selection."""
    cuts = []
    cursor = 0
    for left, right in spans:
        if cursor < left:
            cuts.append((cursor, left))
        cursor = right
    if cursor < frames:
        cuts.append((cursor, frames))
    return cuts


def removed_seconds(cuts):
    return sum(right - left for left, right in cuts) / FPS


def segment_dialogue(segments, start, end):
    """Keep only spoken words that intersect a Studio crop, in absolute time."""
    for segment in segments:
        if segment["start"] >= end or segment["end"] <= start:
            continue
        words = [w for w in segment["words"] if w["start"] < end and w["end"] > start]
        if words:
            yield {**segment, "words": words}


def collapse_time(timestamp, gaps):
    """Map onto the edited clock. Gaps and timestamp use the same unit."""
    return timestamp - sum(max(0, min(timestamp, end) - start) for start, end in gaps)


def source_time(seconds, cuts):
    """Seek on the original clip. A join belongs to the first frame after the gap."""
    frame = seconds * FPS
    for left, right in cuts:
        if frame < left - 1e-8:
            break
        frame += right - left
    return frame / FPS


def retime_cues(cues, cuts, *, before_video_trim=False):
    """Retime clip-relative captions and their word boundaries together."""
    gaps = [(a / FPS, b / FPS) for a, b in cuts]
    result = []
    for cue in cues:
        start, end = collapse_time(cue.start, gaps), collapse_time(cue.end, gaps)
        if end <= start + 1e-9:
            continue
        words = []
        for word in cue.words:
            a, b = collapse_time(word.start, gaps), collapse_time(word.end, gaps)
            if b > a + 1e-9:
                words.append(word if before_video_trim else replace(word, start=a, end=b))
        text = cue.text
        if len(words) != len(cue.words):
            if not words:
                continue
            text = "".join(w.text for w in words).strip()
        if before_video_trim:
            start, end = cue.start, cue.end
        result.append(replace(cue, start=start, end=end, text=text, words=tuple(words)))
    return result


def trim_filters(cuts):
    """Select identical frame numbers in the video and 48 kHz audio streams."""
    if not cuts:
        return "null", f"aresample={AUDIO_RATE}"
    keep = "not(" + "+".join(f"between(n,{a},{b-1})" for a, b in cuts) + ")"
    return (f"select='{keep}',settb=1/{FPS},setpts=N",
            f"aresample={AUDIO_RATE}:async=1:first_pts=0,asetnsamples=n={AUDIO_RATE // FPS}:p=0,"
            f"aselect='{keep}',asetpts=N/SR/TB")
