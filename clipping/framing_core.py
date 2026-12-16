"""Camera motion shared by the Studio and Starwish crop renderers.

Use consistent units per axis. Studio uses pixels and Starwish uses fractions
of the source dimensions. Face detection and shot selection stay upstream.
"""

from bisect import bisect_right
from math import copysign
from statistics import median


DEFAULT_DEADZONE = 0.15
DEFAULT_SMOOTHING = 0.30


def follow_axis(current, target, radius, smoothing):
    """Move a fraction of the distance outside the stationary zone."""
    delta = target - current
    excess = max(0.0, abs(delta) - radius)
    return current + copysign(excess, delta) * smoothing


def follow_center(current, target, *, deadzone, smoothing, reset=False, snap_distance=None):
    """A cut resets both axes. A large horizontal jump can snap just the pan."""
    if reset:
        return target
    x, y = current
    tx, ty = target
    if snap_distance is not None and abs(tx - x) > snap_distance:
        x = tx
    else:
        x = follow_axis(x, tx, deadzone[0], smoothing)
    return x, follow_axis(y, ty, deadzone[1], smoothing)


def lerp(start, end, fraction):
    return start + (end - start) * fraction


def interpolate(start, end, fraction):
    """Interpolate corresponding coordinates within a single shot."""
    return tuple(lerp(a, b, fraction) for a, b in zip(start, end))


def smooth_track(samples, *, radius, smoothing, snap_distance, cuts=None, settle=True):
    """Smooth a time-ordered Studio face track without modifying detections.

    A supplied cut list (even an empty one) selects visual tracking. Start
    each shot at its first detection instead of guessing cuts from distance.
    """
    if not samples:
        return []
    initial = samples[:5] if settle and cuts is None else samples[:1]
    center = tuple(median(sample[key] for sample in initial) for key in ("cx", "cy"))
    previous_shot = None
    track = []
    for sample in samples:
        time = sample["time"]
        shot = bisect_right(cuts, time) if cuts is not None else None
        center = follow_center(
            center, (sample["cx"], sample["cy"]), deadzone=(radius, 0.0), smoothing=smoothing,
            reset=shot != previous_shot, snap_distance=snap_distance if cuts is None else None,
        )
        previous_shot = shot
        track.append({"time": time, "cx": center[0], "cy": center[1]})
    return track
