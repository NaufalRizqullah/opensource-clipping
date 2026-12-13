"""Podcast framing on the 30 fps render clock, optionally guided by speaker turns."""

from itertools import chain
from math import ceil, copysign
from operator import attrgetter
from typing import NamedTuple

from framing import DEFAULT_TRACK_DEADZONE, MODEL_PATH, SAMPLE_RATE, detector_frames, face_candidates, validate_track_deadzone
from visual_layout import choose_face_layout, surrounding_samples
from video_quality import VideoQuality


class Layout(NamedTuple):
    time: float
    split: bool
    top: tuple
    bottom: tuple
    cut: bool = False
    dim: str = ""


CENTER = (0.5, 0.5)


def distinct_faces(candidates):
    """Suppress repeated views of the same face from overlapping detector tiles."""
    cutoff = max(0.75, max((f.score for f in candidates), default=0) - 0.14)
    groups = []
    for face in sorted(candidates, key=lambda f: f.score, reverse=True):
        if face.score < 0.70:
            break
        for group in groups:
            best = group[0]
            if (abs(face.center - best.center) < 0.5 * max(face.width, best.width)
                    and abs(face.y - best.y) < 0.5 * max(face.height, best.height)):
                group.append(face)
                break
        else:
            groups.append([face])
    # A smaller face in profile can score below the strongest face. Keep it
    # when a second detector view independently locates it in the same place.
    faces = [best for best, *other_views in groups if best.score >= cutoff or (best.score >= 0.75 and other_views)]
    return sorted(faces, key=lambda f: f.area, reverse=True)


def _follow(old, face, snap, deadzone):
    target = (face.center, face.y)
    if snap:
        return target
    # As in Studio, follow only the distance outside the safe zone.
    return tuple(a + 0.45 * copysign(max(0, abs(b - a) - radius), b - a)
                 for a, b, radius in zip(old, target, deadzone))


def plan_layout(observations, *, track_deadzone=DEFAULT_TRACK_DEADZONE, aspect=16/9):
    crop_width = min(1.0, (9/16) / aspect)
    radius = validate_track_deadzone(track_deadzone) * crop_width
    deadzone = (radius, radius * aspect)
    points = []
    history = []
    current = "full"
    last_switch = last_seen = last_pair = -2
    top = bottom = CENTER
    last_pair_faces = ()
    for t, faces, cut in observations:
        if cut:
            history.clear()
            last_pair = -2
        count = min(2, len(faces))
        if count == 2:
            last_pair = t
        elif count == 1 and current == "split" and t - last_pair < 0.85:
            # A participant can briefly turn in profile within the same shot.
            # Keep their panel only if the remaining face matches the old pair.
            if any(abs(faces[0].center - f.center) < 0.10 and abs(faces[0].y - f.y) < 0.10 for f in last_pair_faces):
                count = 2
        history.append(count)
        history = history[-3:]
        stable = max(history, key=history.count)
        layout, reset = choose_face_layout(current, count, stable, cut, cut or t - last_switch >= 0.5)
        if faces:
            last_seen = t
        elif cut or t - last_seen >= 1:
            layout = "full"
            top = bottom = CENTER
        snap = cut or layout != current or not points
        if layout == "split" and len(faces) >= 2:
            left, right = sorted(faces[:2], key=lambda f: (f.center, f.y))
            last_pair_faces = (left, right)
            top, bottom = _follow(top, left, snap, deadzone), _follow(bottom, right, snap, deadzone)
        elif layout == "full" and faces:
            top = _follow(top, faces[0], snap, deadzone)
        if layout != current:
            last_switch = t
        if reset:
            history.clear()
        current = layout
        points.append(Layout(t, layout == "split", top, bottom, bool(cut)))
    return points or [Layout(0, False, CENTER, CENTER)]


def sample_layout(source, seek, length, video_index, ffmpeg, input_options, model_path=MODEL_PATH, *,
                  track_deadzone=DEFAULT_TRACK_DEADZONE):
    frames = detector_frames(source, seek, length, video_index, ffmpeg, input_options, model_path, 30)
    first = next(frames, None)
    if first is None:
        return plan_layout((), track_deadzone=track_deadzone)
    h, w = first[0].shape[:2]

    def observations():
        previous_gray = None
        next_sample = 0
        for frame, (rgb, detect) in enumerate(chain((first,), frames)):
            # Inspect changes on the output frame clock. An edit between two
            # routine detector samples must not leave a stale panel on screen.
            gray = rgb[::4, ::4].mean(axis=2)
            cut = previous_gray is None or gray.shape != previous_gray.shape or abs(gray - previous_gray).mean() > 18
            previous_gray = gray
            if cut or frame >= next_sample:
                next_sample = frame + round(30 / SAMPLE_RATE)
                yield frame / 30, distinct_faces(face_candidates(rgb, detect, all_scales=True)), cut

    return plan_layout(observations(), track_deadzone=track_deadzone, aspect=w/h)


def _motion_span(points, time):
    left, right = surrounding_samples(points, time, attrgetter("time"))
    return (left, left) if right.cut or right.split != left.split else (left, right)


def layout_at(points, time):
    left, right = _motion_span(points, time)
    if right is left:
        return left
    fraction = (time - left.time) / (right.time - left.time)

    def between(a, b):
        return tuple(x + fraction * (y - x) for x, y in zip(a, b))

    return Layout(time, left.split, between(left.top, right.top), between(left.bottom, right.bottom), dim=left.dim)


def focus_layout(points, start, end, focus):
    """Apply supplied speech turns to the two visible faces before timeline edits."""
    def frame_time(t):
        return ceil((t - start) * 30 - 1e-7) / 30

    turns = [(frame_time(max(start, t["start"])), frame_time(min(end, t["end"])), t["speaker"], t["side"])
             for t in focus["turns"] if t["start"] < end and t["end"] > start]
    if not turns:
        return points
    # Insert speech boundaries between detector samples. The same points drive
    # full clips, hook excerpts, thumbnails and any subsequent silence trims.
    samples = {p.time: p for p in points}
    for a, b, _, _ in turns:
        for t in (a, b):
            if 0 < t < end - start and t not in samples:
                samples[t] = layout_at(points, t)._replace(time=t, cut=False)
    result = []
    previous = None
    for t, p in sorted(samples.items()):
        active = {(speaker, side) for a, b, speaker, side in turns if a <= t < b}
        side = next(iter(active))[1] if p.split and len(active) == 1 else None
        if side not in ("left", "right"):
            side = None
        if focus["mode"] == "switch":
            # Do not interpolate across speakers, even within the same shot.
            p = p._replace(split=p.split and not side, top=p.bottom if side == "right" else p.top,
                           cut=p.cut or previous != side)
        elif side:
            p = p._replace(dim="bottom" if side == "left" else "top")
        result.append(p)
        previous = side
    return result


def _crop_axis(size, extent, anchor, a, b, duration, origin):
    # FFmpeg evaluates the expression on every output frame. Sending one
    # expression per detector interval also covers a hook starting mid-pan.
    center = f"{a:.9f}"
    if a != b:
        center += f"+({(b-a)/duration:.9f})*(t-({origin:.9f}))"
    return f"'{size}*({center})-{extent}*{anchor}'"


def write_layout_commands(points, dest, timeline):
    dimming = any(p.dim for p in points)
    with dest.open("w", encoding="ascii", newline="\n") as stream:
        for span in timeline:
            offset, start, duration = span.offset, span.start, span.duration
            times = [start, *(p.time for p in points if start < p.time < start + duration)]
            for source_time in times:
                p, q = _motion_span(points, source_time)
                t = offset + source_time - start
                # Round timestamps down: a 30 fps PTS of 1/30 must activate the
                # command on that frame even after conversion to microseconds.
                t = int(t * 1e6) / 1e6
                commands = [f"streamselect@layout map {int(p.split)}"]
                if dimming:
                    for panel in ("top", "bottom"):
                        commands.append(f"drawbox@dim_{panel} enable {int(p.dim == panel)}")
                origin = offset + p.time - start
                motion_duration = q.time - p.time
                for name, a, b in (("solo", p.top, q.top), ("top", p.top, q.top), ("bottom", p.bottom, q.bottom)):
                    x = _crop_axis("iw", "ow", 0.5, a[0], b[0], motion_duration, origin)
                    y = _crop_axis("ih", "oh", 0.4, a[1], b[1], motion_duration, origin)
                    commands.extend([f"crop@{name} x {x}", f"crop@{name} y {y}"])
                stream.write(f"{t:.6f} " + ", ".join(commands) + ";\n")


def layout_filter(width, height, sar, initial, commands=None, *, quality=VideoQuality(), dimming=False):
    """One input and one output, so captions, hook and audio keep their existing paths."""
    def crop(name, h, center, zoom):
        x, y = center
        size = (f"w='max(2,trunc(min(iw,ih*{width}/{h}/{sar})*{zoom}/2)*2)':"
                f"h='max(2,trunc(min(ih,iw*{sar}*{h}/{width})*{zoom}/2)*2)'")
        panel = (f"crop@{name}={size}:x='iw*{x:.7f}-ow/2':y='ih*{y:.7f}-oh*0.40',"
                 f"{quality.scale_filter(width, h)}")
        if name != "solo" and (dimming or initial.dim):
            panel += f",drawbox@dim_{name}=color=black@0.45:t=fill:enable={int(initial.dim == name)}"
        return panel

    top_h = 2 * (height // 4)
    bottom_h = height - top_h
    solo = crop("solo", height, initial.top, 1)
    top = crop("top", top_h, initial.top, 0.78)
    bottom = crop("bottom", bottom_h, initial.bottom, 0.78)
    prefix = "setpts=PTS-STARTPTS,fps=30"
    if commands:
        prefix += f",sendcmd=f={commands}"
    elif not initial.split:
        return f"{prefix},{solo}"
    return (f"{prefix},split=3[solo_in][top_in][bottom_in];[solo_in]{solo}[portrait];"
            f"[top_in]{top}[upper];[bottom_in]{bottom}[lower];[upper][lower]vstack,"
            f"drawbox=x=0:y={top_h - 1}:w=iw:h=2:color=gray:t=fill[panels];"
            f"[portrait][panels]streamselect@layout=inputs=2:map={int(initial.split)}")
