import html
import importlib.util
import json
import math
import os
import random
import re
import shutil
import string
import subprocess
import textwrap
import time
import urllib.parse
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import requests
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageDraw, ImageFont
from yt_dlp import YoutubeDL

from clipping import gaming_split

FIREFOX_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:148.0) Gecko/20100101 Firefox/148.0"

def _load_studio_internal_module(file_name: str, module_alias: str):
    module_path = os.path.join(os.path.dirname(__file__), file_name)
    spec = importlib.util.spec_from_file_location(module_alias, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_helpers = _load_studio_internal_module("helpers.py", "clipping_studio_helpers")
_ffmpeg_utils = _load_studio_internal_module("ffmpeg_utils.py", "clipping_studio_ffmpeg_utils")
format_seconds = _helpers.format_seconds
escape_ffmpeg_filter_value = _helpers.escape_ffmpeg_filter_value
detect_video_encoder = _ffmpeg_utils.detect_video_encoder
get_ts_encode_args = _ffmpeg_utils.get_ts_encode_args
get_mp4_encode_args = _ffmpeg_utils.get_mp4_encode_args
open_ffmpeg_video_writer = _ffmpeg_utils.open_ffmpeg_video_writer
build_ffmpeg_progress_cmd = _ffmpeg_utils.build_ffmpeg_progress_cmd
run_ffmpeg_with_progress = _ffmpeg_utils.run_ffmpeg_with_progress


_FACE_DETECTOR = None

def get_face_detector(cfg):
    """
    Create or reuse a MediaPipe face detector after a successful inference check.

    Args:
        cfg: Runtime config that includes model path and model URL.

    Returns:
        mp_vision.FaceDetector: Initialized MediaPipe face detector singleton.

    Side Effects:
        Downloads the Mediapipe face detection model from the internet if it doesn't exist locally.
        Checks model/graph compatibility on a synthetic image before caching it.

    Raises:
        urllib.error.URLError: If the model download fails.
        Exception: If Mediapipe initialization or the inference check fails.
    """
    global _FACE_DETECTOR

    if _FACE_DETECTOR is None:
        if not os.path.exists(cfg.file_mediapipe_model):
            urllib.request.urlretrieve(
                cfg.url_mediapipe_model, cfg.file_mediapipe_model
            )

        base_options = mp_python.BaseOptions(model_asset_path=cfg.file_mediapipe_model)
        detector = mp_vision.FaceDetector.create_from_options(
            mp_vision.FaceDetectorOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                min_detection_confidence=0.5,
            )
        )
        try:
            # Construction can succeed with an incompatible model; MediaPipe
            # validates the output tensor shape only on the first inference.
            detector.detect(mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.zeros((128, 128, 3), dtype=np.uint8),
            ))
        except Exception as exc:
            try:
                detector.close()
            except Exception:
                # A failed graph can also raise on close. Keep the first cause.
                pass
            raise RuntimeError(
                "MediaPipe face detector failed its inference check; verify "
                "the model matches this MediaPipe Tasks version."
            ) from exc
        _FACE_DETECTOR = detector

    return _FACE_DETECTOR


def load_yolo(cfg):
    from ultralytics import YOLO

    if not os.path.exists(cfg.file_yolo_model):
        print(f"   📥 Mendownload YOLOv8 Face Model ({cfg.yolo_size})...")
        urllib.request.urlretrieve(cfg.url_yolo_model, cfg.file_yolo_model)
    return YOLO(cfg.file_yolo_model)


def face_boxes(frame, detector, backend):
    """All detections as x, y, width, height in the supplied frame."""
    if backend == "yolo":
        results = detector(frame, verbose=False)
        if results:
            for x1, y1, x2, y2 in results[0].boxes.xyxy.cpu().numpy():
                yield x1, y1, x2 - x1, y2 - y1
    else:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for detection in detector.detect(image).detections:
            box = detection.bounding_box
            yield box.origin_x, box.origin_y, box.width, box.height


def _gray(frame):
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _edge_profile(frames, horizontal, start=None, stop=None):
    """Median gradient across frames: per column when horizontal, else per row."""
    profiles = []
    for frame in frames:
        # A signed type keeps np.diff from wrapping around on dark-to-bright steps.
        gray = _gray(frame).astype(np.int16)
        band = gray[start:stop, :] if horizontal else gray[:, start:stop]
        # Average along the border, so each entry is one column (horizontal)
        # or one row (vertical) position.
        step = np.abs(np.diff(band, axis=1 if horizontal else 0))
        profiles.append(step.mean(axis=0 if horizontal else 1))
    return np.median(np.stack(profiles), axis=0)


def _overlay_edges(frames, center, cross, size, half_span, start, length):
    """Find the strongest persistent lines around the face, including flush overlays."""
    low = max(0, round(cross - half_span))
    high = round(cross + half_span)
    limit = frames[0].shape[1]
    first = max(0, round(center - 3 * size))
    stop = min(limit, round(center + 3 * size))
    if stop - first < 4 or high <= low:
        return start, start + length

    scores = []
    for frame in frames:
        strip = frame[low:high, first:stop]
        # Video compression softens the step over several pixels. Use a wider
        # baseline to find it and a one-pixel baseline to pin down its location.
        # Capping the contrast lets a long border beat a short bright detail.
        near = cv2.absdiff(strip[:, 1:], strip[:, :-1])
        wide = cv2.absdiff(strip[:, 3:], strip[:, :-3])
        if near.ndim == 3:
            near, wide = near.max(axis=2), wide.max(axis=2)
        contrast_cap = 45
        score = np.minimum(near, contrast_cap).mean(axis=0)
        score[1:-1] = 0.3 * score[1:-1] + 0.7 * np.minimum(wide, contrast_cap).mean(axis=0)
        score /= contrast_cap
        scores.append(score)
    support = np.median(scores, axis=0)
    positions = np.arange(first + 1, stop)

    def strongest(side):
        eligible = (positions - center) * side > 0.62 * size
        peaks = np.flatnonzero(eligible & (support >= 0.65))
        if not len(peaks):
            return None
        return int(positions[peaks[np.argmax(support[peaks])]])

    left, right = strongest(-1), strongest(1)
    # A flush webcam has no contrast at the frame edge. When the initial
    # estimate was clamped, its midpoint is biased away from that edge.
    # A strong opposite border inside the estimate can still trim it.
    anchor = start + length / 2
    if left is None and right is not None and (
        abs(2 * anchor - right) <= 0.4 * size or (start == 0 and right <= length)
    ):
        left = 0
    if right is None and left is not None and (
        abs(2 * anchor - left - limit) <= 0.4 * size or (start + length == limit and left >= start)
    ):
        right = limit
    if left is None or right is None:
        return start, start + length
    return left, right


MIN_EDGE = 5.0
# Largest share of the frame a webcam inset may cover.
MAX_PANEL_SHARE = 0.4


def _nearest_edge(score, candidates, center, size):
    """Prefer the border closest to the face among the ones that stand out."""
    if not len(candidates):
        return None
    # A face sits well inside its webcam, so distance only breaks near ties.
    weight = score[candidates] / (1 + (np.abs(candidates - center) / (3 * size)) ** 2)
    best = int(candidates[np.argmax(weight)])
    if score[best] < max(MIN_EDGE, 0.2 * score[candidates].max()):
        return None
    return best


def _panel_roi(roi, frames):
    """Grow a face estimate to the webcam rectangle using its persistent borders.

    The border between the overlay and the game is one straight line across the
    whole overlay, so it survives a median over frames while moving game content
    does not. A line that also continues outside the overlay belongs to the game
    UI and is discounted. The near side of a corner overlay has no line at all,
    which is why a weak side stays flush with the frame.
    """
    height, width = frames[0].shape[:2]
    x, y, w, h = roi
    cx, cy, size = x + w / 2, y + h * 0.43, max(2.0, h / 2.2)
    columns = _edge_profile(frames, True)
    positions = np.arange(len(columns))
    inner_right = cx < width / 2
    away = (positions - cx) if inner_right else (cx - positions)
    eligible = away > 0.62 * size
    if not eligible.any():
        return None
    edge = int(positions[eligible][np.argmax(columns[eligible])])
    if columns[edge] < MIN_EDGE:
        return None
    left, right = (0, edge + 1) if inner_right else (edge + 1, width)
    if right - left < 2 or width - (right - left) < 2:
        return None

    lines = _edge_profile(frames, False, left, right)
    # Compare with the game on the opposite side for both left and right overlays.
    outside = (_edge_profile(frames, False, right, width) if inner_right
               else _edge_profile(frames, False, 0, left))
    score = np.maximum(lines - 0.6 * outside, 0)
    # A soft border may be spread across two pixels. Only consider rows near
    # the face, so a distant HUD line cannot suppress a valid webcam edge.
    score = np.maximum(score, 0.75 * (score + np.r_[0, score[:-1]]))
    positions = np.arange(len(score))
    nearby = positions[np.abs(positions - cy) <= 3.5 * size]
    top_edge = _nearest_edge(score, nearby[nearby < cy - 0.62 * size], cy, size)
    bottom_edge = _nearest_edge(score, nearby[nearby > cy + 0.62 * size], cy, size)
    # A diff at index n separates pixels n and n+1. Keep both sides of
    # softened transitions, and snap compression noise at a flush edge.
    top = 0 if top_edge is None or top_edge < 2 else top_edge
    bottom = height if bottom_edge is None or bottom_edge >= height - 3 else bottom_edge + 1

    if right - left < 1 or bottom - top < 1:
        return None
    if not 0.5 <= (right - left) / (bottom - top) <= 3.0:
        return None
    if right - left < 1.5 * size or bottom - top < 1.5 * size:
        return None
    # A webcam is an inset. A rectangle covering most of the frame is a game
    # window or a full-screen scene, not the streamer.
    if (right - left) * (bottom - top) > MAX_PANEL_SHARE * width * height:
        return None
    return gaming_split.Rect(left, top, right - left, bottom - top)


def refine_facecam(roi, frames):
    """Measure the overlay across a broad band, then grow to the whole webcam."""
    if roi is None or len(frames) < 2:
        return roi
    x, y, w, h = roi
    cx, cy, size = x + w / 2, y + h * 0.43, h / 2.2
    left, right = _overlay_edges(frames, cx, cy, size, 0.90 * size, x, w)
    top, bottom = _overlay_edges([f.swapaxes(0, 1) for f in frames], cy, cx, size, 1.25 * size, y, h)
    trimmed = roi
    height, width = frames[0].shape[:2]
    if bottom > top and 0.75 <= (right - left) / (bottom - top) <= 2.5:
        trimmed = gaming_split.Rect(left, top, right - left, bottom - top)
        if trimmed.width * trimmed.height > MAX_PANEL_SHARE * width * height:
            trimmed = roi
    panel = _panel_roi(roi, frames)
    # A face covers only part of a large webcam. Keep the precise trim unless
    # the detected panel is clearly bigger and still surrounds the face.
    if panel is not None:
        # A clamped estimate can already have the correct horizontal edge.
        # Recover the missing forehead even if the area grows by less than 50%.
        same_corner = ((panel.x == trimmed.x == 0
                        or panel.x + panel.width == trimmed.x + trimmed.width == width)
                       and (panel.y == trimmed.y == 0
                            or panel.y + panel.height == trimmed.y + trimmed.height == height))
        extends_height = (same_corner and 0.8 * trimmed.width <= panel.width <= 1.05 * trimmed.width
                          and trimmed.height + 2 < panel.height <= 1.35 * trimmed.height)
        if extends_height or panel.width * panel.height >= 1.5 * trimmed.width * trimmed.height:
            return panel
    return trimmed


def locate_facecam(cfg, source, start, end, *, debug_samples=None):
    """Estimate from one highlight. The renderer owns the per-source lock."""
    detector = load_yolo(cfg) if cfg.face_detector == "yolo" else get_face_detector(cfg)
    cap = cv2.VideoCapture(cfg.file_video_asli)
    count = min(12, max(5, math.ceil(end - start)))
    samples, boundaries = [], []
    try:
        windows = list(gaming_split.side_windows(*source))
        for i in range(count):
            t = start + (end - start) * (i + 0.5) / count
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            boxes = []
            # Some containers report a successful read with an empty frame.
            if ok and frame is not None and frame.size:
                # Grayscale keeps several boundary frames cheap even at 4K.
                if i % max(1, count // 5) == 0 and len(boundaries) < 5:
                    boundaries.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                for window in windows:
                    for x, y, w, h in face_boxes(window.pixels(frame), detector, cfg.face_detector):
                        boxes.append((window.x + x, window.y + y, w, h))
            samples.append(boxes)
            if debug_samples is not None:
                # Keep only the boxes from the real detector pass, in source time.
                debug_samples.append((t, boxes))
    finally:
        cap.release()
    return refine_facecam(gaming_split.stable_facecam(samples, source), boundaries)


def estimate_speaker_count_from_video(video_path: str, cfg) -> int:
    """
    Sample frames from the video to estimate the max number of visible faces.
    Used for automatically setting min_speakers for pyannote.

    Args:
        video_path (str): The absolute path to the video file.
        cfg: Runtime configuration that may specify 'face_detector' (e.g. 'yolo' or 'mediapipe').

    Returns:
        int: The estimated maximum number of speakers (faces) present in any sampled frame. Defaults to 2 if unsure.

    Side Effects:
        Downloads YOLO face detection model if it's set in config and doesn't exist.
        Prints scanning progress logs to stdout.

    Raises:
        Exception: General exceptions may occur during YOLO initialization, falling back to Mediapipe.
    """
    import cv2

    print("🔍 Auto-detecting speaker count via visual scanning...", flush=True)

    yolo_model = None
    detector = None

    if cfg.face_detector == "yolo":
        from ultralytics import YOLO
        import logging

        logging.getLogger("ultralytics").setLevel(logging.ERROR)
        try:
            model_name = f"yolov{cfg.yolo_size}-face.pt"
            yolo_model = YOLO(model_name)
        except Exception as e:
            print(f"⚠️ YOLO face detect gagal: {e}. Fallback ke Mediapipe.")
            cfg.face_detector = "mediapipe"

    if cfg.face_detector != "yolo":
        detector = get_face_detector(cfg)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 2

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = total_frames / fps if fps > 0 else 0

    if duration == 0:
        cap.release()
        return 2

    sample_count = 20
    step = duration / sample_count
    max_faces = 0

    for i in range(sample_count):
        t = i * step
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if not ret:
            continue

        faces_in_frame = 0

        if cfg.face_detector == "yolo" and yolo_model:
            results = yolo_model(frame, verbose=False)
            if results and len(results[0].boxes) > 0:
                faces_in_frame = len(results[0].boxes)
        else:
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            results = detector.detect(mp_image)
            if results.detections:
                faces_in_frame = len(results.detections)

        if faces_in_frame > max_faces:
            max_faces = faces_in_frame

    cap.release()
    print(f"   ✅ Ditemukan maksimum {max_faces} wajah dalam satu frame.", flush=True)
    return max(1, max_faces)


