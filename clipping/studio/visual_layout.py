"""Studio's visual-only dynamic split layout rule, independent of the renderer."""

from bisect import bisect_left, bisect_right


def surrounding_samples(samples, time, key, cuts=()):
    """Bracket time with samples from the same shot; hold at its ends."""
    shot = bisect_right(cuts, time)
    lo = bisect_left(samples, cuts[shot - 1], key=key) if shot else 0
    hi = bisect_left(samples, cuts[shot], lo=lo, key=key) if shot < len(cuts) else len(samples)
    if lo == hi:
        return None, None
    i = bisect_right(samples, time, lo, hi, key=key)
    return samples[max(lo, i - 1)], samples[min(i, hi - 1)]


def choose_face_layout(current, count, stable_count, scene_cut, hold_elapsed):
    """Return the next layout and whether a fast switch resets the vote history."""
    if current == "split" and scene_cut and count == 1:
        return "full", True
    if current == "full" and count >= 2 and (scene_cut or stable_count >= 2):
        return "split", True
    if hold_elapsed:
        if stable_count == 1:
            return "full", False
        if stable_count >= 2:
            return "split", False
    return current, False
