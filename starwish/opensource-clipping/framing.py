"""Horizontal face-following crop for portrait clips. The default renderer needs no detector."""

import math
from pathlib import Path
import subprocess
import tempfile


SAMPLE_RATE = 4
MODEL_PATH = Path("/opt/osc-framing/blaze_face_short_range_v1.tflite")


def validate_face_tracking(enabled, ratio):
    if type(enabled) is not bool:
        raise ValueError("face_tracking must be a boolean.")
    if enabled and ratio != "9:16":
        raise ValueError("face_tracking currently supports 9:16 output.")
    return enabled


def _face_center(rgb, detect):
    h, w = rgb.shape[:2]
    boxes = [(b, 0) for b in detect(rgb)]
    if not boxes and w > h:
        # BlazeFace is a short-range model. Try overlapping square views when
        # a wide interview shot reduces the face to a small part of the frame.
        last = w - h
        windows = min(3, 1 + math.ceil(last / (0.8 * h)))
        for i in range(windows):
            left = round(last * i / (windows - 1))
            boxes.extend((b, left) for b in detect(rgb[:, left:left + h].copy()))
    if not boxes:
        return None
    box, left = max(boxes, key=lambda pair: pair[0].width * pair[0].height)
    return min(1.0, max(0.0, (left + box.origin_x + box.width / 2) / w))


def sample_positions(source, seek, length, video_index, ffmpeg, input_options, model_path=MODEL_PATH):
    # Import only when requested. The harness and ordinary gameplay renders both
    # use the standard-library portion of this module.
    import mediapipe as mp
    import numpy as np

    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)), min_detection_confidence=0.5)
    scale = "scale=w='max(1,round(min(320,320*dar)))':h='max(1,round(min(320,320/dar)))',setsar=1"
    cmd = [*ffmpeg, "-ss", f"{seek:.6f}", "-t", f"{length:.6f}", *input_options, "-i", str(source),
           "-map", f"0:{video_index}", "-vf", f"fps={SAMPLE_RATE}:start_time=0,{scale}",
           "-c:v", "ppm", "-pix_fmt", "rgb24", "-f", "image2pipe", "pipe:1"]
    centers = []
    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector, tempfile.TemporaryFile() as err:
        def detect(rgb):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            return [face.bounding_box for face in detector.detect(image).detections]

        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err) as proc:
            try:
                while magic := proc.stdout.readline():
                    if magic.strip() != b"P6":
                        raise ValueError("Invalid face sampling frame.")
                    w, h = map(int, proc.stdout.readline().split())
                    if not (0 < w <= 320 and 0 < h <= 320 and proc.stdout.readline().strip() == b"255"):
                        raise ValueError("Invalid face sampling dimensions.")
                    rgb = np.frombuffer(proc.stdout.read(w * h * 3), dtype=np.uint8).reshape(h, w, 3)
                    centers.append(_face_center(rgb, detect))
                if proc.wait():
                    err.seek(max(0, err.tell() - 1024))
                    raise ValueError("Face sampling failed: " + err.read().decode("utf-8", errors="replace"))
            finally:
                if proc.poll() is None:
                    proc.kill()
    return centers, (w / h if centers else 1.0)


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
