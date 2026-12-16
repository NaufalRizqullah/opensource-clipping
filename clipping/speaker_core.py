"""Speaker activity shared by Studio and Starwish, independent of the audio model."""

from bisect import bisect_right
from math import ceil, isfinite


FPS = 30


def frame_index(seconds):
    """First render frame on or after a speech boundary."""
    return ceil(seconds * FPS - 1e-7)


class SpeakerTimeline:
    """Index changes once for both the face detection pass and the render pass."""

    def __init__(self, intervals, *, inclusive_end=False):
        changes = {}
        for index, (start, end, label) in enumerate(intervals):
            if not isfinite(start) or not isfinite(end) or end < start:
                continue
            if start == end and not inclusive_end:
                continue
            # Phase 0 happens at the boundary. Phase 1 is applied just after it
            # so Studio can keep its inclusive end without an arbitrary epsilon.
            changes.setdefault((start, 0), []).append((index, label))
            changes.setdefault((end, int(inclusive_end)), []).append((index, None))

        self._keys = sorted(changes)
        self._states = [()]
        active = {}
        for key in self._keys:
            # Remove an interval, not the speaker. Another interval for that
            # speaker may still be active. Preserve input order for Studio.
            for index, label in changes[key]:
                if label is None:
                    active.pop(index, None)
                else:
                    active[index] = label
            self._states.append(tuple(dict.fromkeys(active[i] for i in sorted(active))))

    @property
    def boundaries(self):
        return tuple(dict.fromkeys(time for time, _ in self._keys))

    def at(self, seconds):
        """Return distinct labels in source order, including simultaneous speakers."""
        return self._states[bisect_right(self._keys, (seconds, 0))]

    def solo_at(self, seconds):
        speakers = self.at(seconds)
        return speakers[0] if len(speakers) == 1 else None


def studio_timeline(turns):
    """Studio queries absolute source seconds and includes both endpoints."""
    intervals = ((t["start"], t["end"], t["speaker"]) for t in turns or ())
    return SpeakerTimeline(intervals, inclusive_end=True)


def clip_timeline(turns, start, end, *, with_side=False):
    """Restrict source turns to a clip, then align to its half-open frame intervals."""
    def intervals():
        for turn in turns:
            if turn["start"] >= end or turn["end"] <= start:
                continue
            left = frame_index(max(start, turn["start"]) - start)
            right = frame_index(min(end, turn["end"]) - start)
            label = (turn["speaker"], turn["side"]) if with_side else turn["speaker"]
            yield left / FPS, right / FPS, label

    return SpeakerTimeline(intervals())
