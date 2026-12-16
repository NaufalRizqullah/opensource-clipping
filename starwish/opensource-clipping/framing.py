"""Horizontal face-following crop for portrait clips. The default renderer needs no detector."""

import math
from pathlib import Path
import subprocess
import tempfile
from typing import NamedTuple

from studio_core import framing_module


SAMPLE_RATE = 4
DEFAULT_TRACK_DEADZONE = 0.08
MODEL_PATH = Path("/opt/osc-framing/blaze_face_short_range_v1.tflite")


def validate_track_deadzone(value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("track_deadzone must be a number between 0 and 1.")
    return value


def validate_face_tracking(enabled, ratio, option="face_tracking"):
    if type(enabled) is not bool:
        raise ValueError(f"{option} must be a boolean.")
    if enabled and ratio != "9:16":
        raise ValueError(f"{option} currently supports 9:16 output.")
    return enabled


def validate_speaker_focus(value, ratio):
    """Speaker turns use the original source clock, before hooks or cuts."""
    if not isinstance(value, dict) or value.keys() - {"mode", "turns", "auto"}:
        raise ValueError("speaker_focus requires a mode and optional turns.")
    if value == {"mode": "off"}:
        return value
    if value.get("mode") not in ("switch", "dim"):
        raise ValueError("Use speaker_focus mode switch or dim, or off alone.")
    if ratio != "9:16":
        raise ValueError("speaker_focus requires 9:16 output.")
    if "auto" in value:
        if value["auto"] is not True or "turns" in value:
            raise ValueError("Choose speaker_focus auto=true or explicit turns, never both.")
        return value
    turns = value.get("turns")
    if not isinstance(turns, list) or not 1 <= len(turns) <= 256:
        raise ValueError("speaker_focus requires 1 to 256 turns.")
    for turn in turns:
        if not isinstance(turn, dict) or turn.keys() != {"speaker", "start", "end", "side"}:
            raise ValueError("Each speaker_focus turn requires speaker, start, end and side.")
        label = turn["speaker"]
        if not isinstance(label, str) or not 1 <= len(label) <= 64 or not label.strip():
            raise ValueError("Use a short nonempty speaker label in speaker_focus.")
        if turn["side"] not in ("left", "right", "unknown"):
            raise ValueError("Use left, right or unknown for speaker_focus side.")
        start, end = turn["start"], turn["end"]
        if (any(type(t) not in (int, float) or not 0 <= t < math.inf for t in (start, end))
                or end <= start):
            raise ValueError("speaker_focus requires finite source seconds with 0 <= start < end.")
    return value


class _Face(NamedTuple):
    center: float
    y: float
    width: float
    height: float
    score: float

    @property
    def area(self):
        return self.width * self.height


def _tile_offsets(span, size, limit):
    if span == size:
        return [0]
    count = min(limit, 1 + math.ceil((span - size) / (0.8 * size)))
    return [round((span - size) * i / (count - 1)) for i in range(count)]


def face_candidates(rgb, detect, *, all_scales=False):
    h, w = rgb.shape[:2]
    faces = []

    def collect(view, left, top):
        for detection in detect(view):
            box = detection.bounding_box
            center = (left + box.origin_x + box.width / 2) / w
            y = (top + box.origin_y + box.height / 2) / h
            faces.append(_Face(min(1.0, max(0.0, center)), min(1.0, max(0.0, y)),
                               box.width / w, box.height / h, detection.categories[0].score))

    collect(rgb, 0, 0)
    if w > h:
        # Retry weak wide shots at closer scales. Background screens can pass
        # the detector's minimum threshold while the real faces are still small.
        for size, columns in ((h, 3), (max(1, round(h * 0.625)), 4)):
            if not all_scales and any(face.score >= 0.80 for face in faces):
                break
            for top in _tile_offsets(h, size, 2):
                for left in _tile_offsets(w, size, columns):
                    collect(rgb[top:top + size, left:left + size].copy(), left, top)
    return faces


def _face_center(rgb, detect, previous=None):
    faces = face_candidates(rgb, detect)

    best_score = max((face.score for face in faces), default=0.0)
    credible = [face for face in faces if face.score >= max(0.65, best_score - 0.10)]
    if not credible:
        return None
    largest = max(credible, key=lambda face: face.area)
    if previous is not None:
        # In a two-person shot, small changes in box size should not swap the
        # subject on every sample. A clearly larger subject can still take over.
        same_subject = [face for face in credible if face.area >= 0.70 * largest.area
                        and abs(face.center - previous) <= 0.10]
        if same_subject:
            return min(same_subject, key=lambda face: abs(face.center - previous)).center
    return largest.center


def detector_frames(source, seek, length, video_index, ffmpeg, input_options, model_path, fps):
    # Import only when requested. The harness and ordinary gameplay renders both
    # use the standard-library portion of this module.
    import mediapipe as mp
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)), min_detection_confidence=0.5)
    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
        def detect(rgb):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            return detector.detect(image).detections

        for rgb in rgb_frames(source, seek, length, video_index, ffmpeg, input_options, fps):
            yield rgb, detect


def rgb_frames(source, seek, length, video_index, ffmpeg, input_options, fps, *, size=320, stride=1):
    """Stream square-pixel frames on the same clock for face and lip measurements."""
    import numpy as np

    scale = f"scale=w='max(1,round(min({size},{size}*dar)))':h='max(1,round(min({size},{size}/dar)))',setsar=1"
    select = f"select='not(mod(n,{stride}))'," if stride > 1 else ""
    cmd = [*ffmpeg, "-ss", f"{seek:.6f}", "-t", f"{length:.6f}", *input_options, "-i", str(source),
           "-map", f"0:{video_index}", "-vf", f"setpts=PTS-STARTPTS,fps={fps}:start_time=0,{select}{scale}",
           "-fps_mode", "passthrough", "-c:v", "ppm", "-pix_fmt", "rgb24", "-f", "image2pipe", "pipe:1"]
    with tempfile.TemporaryFile() as err:
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err) as proc:
            try:
                while magic := proc.stdout.readline():
                    if magic.strip() != b"P6":
                        raise ValueError("Invalid face sampling frame.")
                    w, h = map(int, proc.stdout.readline().split())
                    if not (0 < w <= size and 0 < h <= size and proc.stdout.readline().strip() == b"255"):
                        raise ValueError("Invalid face sampling dimensions.")
                    rgb = np.frombuffer(proc.stdout.read(w * h * 3), dtype=np.uint8).reshape(h, w, 3)
                    yield rgb
                if proc.wait():
                    err.seek(max(0, err.tell() - 1024))
                    raise ValueError("Face sampling failed: " + err.read().decode("utf-8", errors="replace"))
            finally:
                if proc.poll() is None:
                    proc.kill()


def sample_positions(source, seek, length, video_index, ffmpeg, input_options, model_path=MODEL_PATH):
    centers = []
    aspect = 1.0
    for rgb, detect in detector_frames(source, seek, length, video_index, ffmpeg, input_options, model_path, SAMPLE_RATE):
        previous = next((x for x in reversed(centers[-SAMPLE_RATE:]) if x is not None), None)
        centers.append(_face_center(rgb, detect, previous))
        aspect = rgb.shape[1] / rgb.shape[0]
    return centers, aspect


def smooth_positions(centers, crop_fraction):
    if not any(x is not None for x in centers):
        return []
    motion = framing_module()
    position = centers[0] if centers[0] is not None else 0.5
    half_crop = crop_fraction / 2
    missing = 0
    path = []
    for target in centers:
        if target is None:
            missing += 1
            # Hold for a moment during blinks and brief occlusions.
            target = position if missing <= SAMPLE_RATE else 0.5
            deadzone = 0
        else:
            missing = 0
            deadzone = motion.DEFAULT_DEADZONE * crop_fraction
        position = motion.follow_axis(position, target, deadzone, motion.DEFAULT_SMOOTHING)
        position = max(half_crop, min(1 - half_crop, position))
        path.append(position)
    return path


def position_at(path, seconds):
    sample = min(max(0, seconds * SAMPLE_RATE), len(path) - 1)
    i = int(sample)
    return framing_module().lerp(path[i], path[min(i + 1, len(path) - 1)], sample - i)


def write_crop_commands(path, target, timeline):
    # sendcmd changes the crop expression at 4 Hz. FFmpeg interpolates the
    # center at the actual frame time. The hook and body share the source path.
    with target.open("w", encoding="ascii", newline="\n") as dest:
        for span in timeline:
            offset, start, end = span.offset, span.start, span.start + span.duration
            times = [start]
            times.extend(i / SAMPLE_RATE for i in range(int(start * SAMPLE_RATE) + 1,
                         min(len(path), math.ceil(end * SAMPLE_RATE))) if i / SAMPLE_RATE < end)
            times.append(end)
            for left, right in zip(times, times[1:]):
                x = position_at(path, left)
                rate = (position_at(path, right) - x) / (right - left)
                begin = offset + left - start
                expr = f"iw*({x:.9f}+({rate:.9f})*(t-{begin:.9f}))-ow/2"
                dest.write(f"{begin:.9f} crop@follow x '{expr}';\n")
