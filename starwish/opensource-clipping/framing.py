"""Horizontal face-following crop for portrait clips. The default renderer needs no detector."""

import math
from pathlib import Path
import subprocess
import tempfile
from typing import NamedTuple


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
    import numpy as np

    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)), min_detection_confidence=0.5)
    scale = "scale=w='max(1,round(min(320,320*dar)))':h='max(1,round(min(320,320/dar)))',setsar=1"
    cmd = [*ffmpeg, "-ss", f"{seek:.6f}", "-t", f"{length:.6f}", *input_options, "-i", str(source),
           "-map", f"0:{video_index}", "-vf", f"setpts=PTS-STARTPTS,fps={fps}:start_time=0,{scale}",
           "-c:v", "ppm", "-pix_fmt", "rgb24", "-f", "image2pipe", "pipe:1"]
    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector, tempfile.TemporaryFile() as err:
        def detect(rgb):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            return detector.detect(image).detections

        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err) as proc:
            try:
                while magic := proc.stdout.readline():
                    if magic.strip() != b"P6":
                        raise ValueError("Invalid face sampling frame.")
                    w, h = map(int, proc.stdout.readline().split())
                    if not (0 < w <= 320 and 0 < h <= 320 and proc.stdout.readline().strip() == b"255"):
                        raise ValueError("Invalid face sampling dimensions.")
                    rgb = np.frombuffer(proc.stdout.read(w * h * 3), dtype=np.uint8).reshape(h, w, 3)
                    yield rgb, detect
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
            deadzone = 0.15 * crop_fraction
        delta = target - position
        position += math.copysign(max(0.0, abs(delta) - deadzone) * 0.30, delta)
        position = max(half_crop, min(1 - half_crop, position))
        path.append(position)
    return path


def position_at(path, seconds):
    sample = min(max(0, seconds * SAMPLE_RATE), len(path) - 1)
    i = int(sample)
    return path[i] + (path[min(i + 1, len(path) - 1)] - path[i]) * (sample - i)


def write_crop_commands(path, target, length, hook=None, intro_duration=0):
    # sendcmd changes the crop expression at 4 Hz. FFmpeg interpolates the
    # center at the actual frame time. The hook and body share the source path.
    segments = [(0.0, 0.0, length)]
    if hook is not None:
        segments = [(0.0, hook["start"], intro_duration), (intro_duration, 0.0, length)]
    with target.open("w", encoding="ascii", newline="\n") as dest:
        for offset, start, duration in segments:
            end = start + duration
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
