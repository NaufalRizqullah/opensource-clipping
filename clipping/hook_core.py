"""Shared Hook V2 decisions and frame clock. No model or media dependencies."""

import math
import re
from typing import NamedTuple


FPS = 30
MIN_FRAMES = 3 * FPS
MAX_FRAMES = 6 * FPS
MAX_SPEECH_GAP_FRAMES = 22
DEFAULT_HOOK_V2_ITEMS = 3
MAX_HOOK_V2_ITEMS = 6
DEFAULT_FLASH_SECONDS = 0.12
FLASH_COLOR = "white"
GLITCH_COLOR = "black"
_GLITCH_FILTERS = ("noise=alls=100:allf=t+u", "rgbashift=rh=20:bv=20")


def validate_hook_v2_items(value):
    if type(value) is not int or not 2 <= value <= MAX_HOOK_V2_ITEMS:
        raise ValueError(f"hook_v2_items must be an integer from 2 to {MAX_HOOK_V2_ITEMS}.")
    return value


def candidates(cues, length):
    """Collect disjoint 3-6 second excerpts, joining adjacent speech across short cues."""
    result = []
    group = []
    previous_end = 0

    for cue in cues:
        # Keep normal caption lines intact. Split a long line only at word boundaries.
        pieces = (cue,) if (cue.end - cue.start) * FPS <= MAX_FRAMES else cue.words
        for piece in pieces:
            left = math.ceil(max(0, piece.start) * FPS - 1e-8)
            right = math.floor(min(length, piece.end) * FPS + 1e-8)
            if right <= left or left < previous_end or not piece.text.strip():
                continue
            if group and (left - group[-1][1] > MAX_SPEECH_GAP_FRAMES or right - group[0][0] > MAX_FRAMES):
                group.clear()
            group.append((left, right, piece.text.strip()))
            if MIN_FRAMES <= right - group[0][0] <= MAX_FRAMES:
                result.append({"start": group[0][0] / FPS, "end": right / FPS,
                               "text": " ".join(part[2] for part in group)})
                previous_end = right
                group.clear()
    # Bound prompt size on long manual clips while covering the whole clip.
    if len(result) > 48:
        return [result[round(i * (len(result) - 1) / 47)] for i in range(48)]
    return result


def transition_frames(duration=DEFAULT_FLASH_SECONDS, fps=FPS):
    """Use whole frames for both the picture and the transition sound."""
    if not math.isfinite(duration) or duration <= 0 or fps <= 0:
        raise ValueError("A transition requires a positive duration and frame rate.")
    return max(1, math.floor(duration * fps + 0.5))


WHITE_FLASH_FRAMES = transition_frames()


def select_excerpts(items, *, distinct=False):
    """Keep model playback order. Only ranked transcript picks require a speech gap."""
    selected, tokens = [], []
    for item in items:
        start, end = item["start"], item["end"]
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError("Invalid Hook V2 interval.")
        if distinct:
            words = set(re.findall(r"\w+", item["text"].casefold()))
            for other, previous in zip(selected, tokens):
                gap = max(start - other["end"], other["start"] - end)
                if round(gap * FPS) < FPS or len(words & previous) >= 0.75 * len(words | previous):
                    break
            else:
                tokens.append(words)
                selected.append(item)
        else:
            selected.append(item)
    return selected


def selected_ids(options, ids, limit):
    """Resolve model IDs against the original candidates, never model-supplied times."""
    validate_hook_v2_items(limit)
    if (not isinstance(ids, list) or len(ids) > limit
            or any(type(i) is not int or not 0 <= i < len(options) for i in ids)):
        raise ValueError("The model returned invalid micro-hook IDs.")
    ordered = (dict(options[i], id=i) for i in ids)
    return [item["id"] for item in select_excerpts(ordered, distinct=True)]


def studio_excerpts(items, hook_start, hook_end, requested=DEFAULT_HOOK_V2_ITEMS):
    """Studio uses absolute timestamps and splits its fallback only for an empty answer."""
    if items:
        return select_excerpts({"start": float(item["start_time"]), "end": float(item["end_time"])}
                               for item in items)
    if type(requested) is not int or requested < 1:
        raise ValueError("Studio needs at least one fallback excerpt.")
    step = max(0.5, (hook_end - hook_start) / requested)
    parts = []
    for index in range(requested):
        left = hook_start + index * step
        right = min(left + step, hook_end)
        if right <= left:
            break
        parts.append({"start": left, "end": right})
    return parts


class PlaybackSpan(NamedTuple):
    offset: float
    start: float
    end: float
    duration: float
    flash_frames: int = 0

    @property
    def content_end(self):
        """Do not read speech past the cut or into a transition after rounding."""
        return min(self.end, self.start + self.duration)

    @property
    def offset_frames(self):
        return round(self.offset * FPS)

    @property
    def frames(self):
        return round(self.duration * FPS)

    @property
    def flash_start(self):
        return self.offset_frames + self.frames

    @property
    def next_frame(self):
        return self.flash_start + self.flash_frames


def intro_spans(parts, *, flash_frames, source_start=0, source_end=math.inf):
    """Plan transitions after every excerpt, including the last, on a single clock."""
    if type(flash_frames) is not int or flash_frames < 0:
        raise ValueError("Invalid transition frame count.")
    spans = []
    frames = 0
    for part in parts:
        start, end = part["start"], part["end"]
        if not (math.isfinite(end) and source_start <= start < end <= source_end + 1e-9):
            raise ValueError("Hook is outside the selected clip.")
        # Subtracting absolute timestamps can put a half frame just below the tie.
        count = math.floor((end - start) * FPS + 0.5 + 1e-8)
        if count < 1:
            raise ValueError("The hook must last at least one frame.")
        span = PlaybackSpan(frames / FPS, start, end, count / FPS, flash_frames)
        spans.append(span)
        frames = span.next_frame
    return spans


def hook_timeline(parts, main_length, *, flash_frames=0):
    """Starwish uses clip-relative source times and appends the untrimmed main span."""
    spans = intro_spans(parts, flash_frames=flash_frames, source_end=main_length)
    first = spans[-1].next_frame if spans else 0
    spans.append(PlaybackSpan(first / FPS, 0.0, main_length, main_length))
    return spans


def glitch_filter(enable=None):
    """Use the same VHS effect for a standalone transition or specific flash frames."""
    return ",".join(f"{effect}:{enable}" if enable else effect for effect in _GLITCH_FILTERS)


def flash_overlay(timeline, *, glitch=False):
    """Paint complete flash intervals over the final picture, including captions."""
    windows = [f"between(n,{s.flash_start},{s.next_frame - 1})" for s in timeline if s.flash_frames]
    enable = f"enable='{'+'.join(windows)}'"
    if glitch:
        return f"drawbox=color={GLITCH_COLOR}:t=fill:{enable}," + glitch_filter(enable)
    return f"drawbox=color={FLASH_COLOR}:t=fill:{enable}"


def transition_audio(frames, *, fps=FPS, sweep=False):
    """FFmpeg audio source covering exactly the transition frames."""
    seconds = frames / fps
    if not sweep:
        return f"anullsrc=r=48000:cl=stereo:d={seconds:.6f}"
    return ("aevalsrc=0.14*sin(2*PI*(520*t+3400*t*t))*exp(-22*t):s=48000:"
            f"d={seconds:.6f},afade=t=in:d=0.008,afade=t=out:st=0.09:d=0.04")
