"""B-roll timing shared by Studio and isolated renderers. No media dependencies."""

import math
from typing import NamedTuple


FPS = 30
DEFAULT_DURATION = 4
_EPS = 1e-8


class Placement(NamedTuple):
    """Half-open frame interval. Shifting the origin never changes footage duration."""

    first: int
    stop: int

    @classmethod
    def from_seconds(cls, start, end, origin=0):
        if not (math.isfinite(start) and math.isfinite(end) and start < end):
            raise ValueError("Invalid B-roll interval.")
        return cls(round((start - origin) * FPS), round((end - origin) * FPS))

    @property
    def frames(self):
        return self.stop - self.first

    def shifted(self, frames):
        return Placement(self.first + frames, self.stop + frames)

    def timestamps(self):
        return {"start_seconds": self.first / FPS, "end_seconds": self.stop / FPS}

    def elapsed(self, seconds):
        """Preserve native camera frame times even for 25 or 29.97 fps sources."""
        frame = seconds * FPS
        if self.first <= frame + _EPS < self.stop:
            return max(0.0, (frame - self.first) / FPS)
        return None


def validate_duration(seconds):
    """Attachment policy. Studio's source-timed stock footage has arbitrary lengths."""
    if type(seconds) is not int or not 3 <= seconds <= 5:
        raise ValueError("broll.duration must be 3, 4 or 5 seconds.")
    return seconds


def place(body_seconds, duration=DEFAULT_DURATION, *, first=None, footage_seconds=None):
    """Plan a complete insert on the edited body, before any hooks or narration."""
    duration = validate_duration(duration)
    lengths = (body_seconds,) if footage_seconds is None else (body_seconds, footage_seconds)
    for length in lengths:
        if not math.isfinite(length) or length + _EPS < duration:
            raise ValueError("The B-roll video and edited main clip must both cover broll.duration.")
    last = round(body_seconds * FPS) - duration * FPS
    if first is None:
        # Round once, as rounding the body first can move the insert one frame.
        first = round((body_seconds - duration) * FPS / 2)
    if type(first) is not int or not 0 <= first <= last:
        raise ValueError("Selected B-roll starts outside the edited main clip.")
    return Placement(first, first + duration * FPS)


def dialogue_windows(cues, body_seconds, duration, clip_cues):
    """Sample up to 48 distinct positions, including dialogue near the end."""
    duration = validate_duration(duration)
    last = math.floor((body_seconds - duration) * FPS + _EPS)
    if last < 0:
        return []
    starts = sorted({min(last, max(0, round(c.start * FPS))) for c in cues if c.text.strip()})
    if len(starts) > 48:
        starts = [starts[round(i * (len(starts) - 1) / 47)] for i in range(48)]
    options = []
    for first in starts:
        span = place(body_seconds, duration, first=first)
        window = clip_cues(cues, span.first / FPS, span.stop / FPS)
        quote = " ".join(c.text for c in window).strip()
        if quote:
            options.append({"frame": first, "dialogue": quote[:240]})
    return options


def restore(saved, body_seconds, hook_frames, voice_frames):
    """Recover a body-relative insert from the previous output's absolute timestamps."""
    if type(voice_frames) is not int or voice_frames < 0:
        raise ValueError("Invalid saved B-roll intro.")
    start, end = saved["start_seconds"], saved["end_seconds"]
    if type(start) not in (float, int) or type(end) not in (float, int):
        raise ValueError("Invalid saved B-roll timestamps.")
    span = Placement.from_seconds(start, end).shifted(-hook_frames - voice_frames)
    seconds = round(end - start)
    if abs(end - start - seconds) > 1e-6 or span.frames != seconds * FPS:
        raise ValueError("Invalid saved B-roll duration.")
    return place(body_seconds, seconds, first=span.first)
