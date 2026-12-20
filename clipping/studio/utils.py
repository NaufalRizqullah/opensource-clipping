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
from operator import itemgetter

import cv2
import mediapipe as mp
import numpy as np
import requests
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageDraw, ImageFont
from yt_dlp import YoutubeDL

from clipping import framing_core, render_layout_core
from clipping.render_context import video_scale_algo

FIREFOX_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:148.0) Gecko/20100101 Firefox/148.0"

def _load_studio_internal_module(file_name: str, module_alias: str):
    """
    Load an internal studio module dynamically by file path.

    Args:
        file_name (str): The filename of the module to load.
        module_alias (str): The alias to assign to the loaded module.

    Returns:
        module: The dynamically loaded Python module.

    Side Effects:
        Loads and executes the module code.

    Raises:
        ImportError: If the module specification cannot be found or loaded.
    """
    module_path = os.path.join(os.path.dirname(__file__), file_name)
    spec = importlib.util.spec_from_file_location(module_alias, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Gagal memuat modul internal: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_helpers = _load_studio_internal_module("helpers.py", "clipping_studio_helpers")
_visual_layout = _load_studio_internal_module("visual_layout.py", "clipping_visual_layout")
_sample_time = itemgetter("time")
_ffmpeg_utils = _load_studio_internal_module("ffmpeg_utils.py", "clipping_studio_ffmpeg_utils")
format_seconds = _helpers.format_seconds
escape_ffmpeg_filter_value = _helpers.escape_ffmpeg_filter_value
detect_video_encoder = _ffmpeg_utils.detect_video_encoder
get_ts_encode_args = _ffmpeg_utils.get_ts_encode_args
get_mp4_encode_args = _ffmpeg_utils.get_mp4_encode_args
open_ffmpeg_video_writer = _ffmpeg_utils.open_ffmpeg_video_writer
build_ffmpeg_progress_cmd = _ffmpeg_utils.build_ffmpeg_progress_cmd
run_ffmpeg_with_progress = _ffmpeg_utils.run_ffmpeg_with_progress


def track_position(samples, time, fallback, cuts=()):
    """Interpolate the crop center and optional zoom within the current shot."""
    left, right = _visual_layout.surrounding_samples(samples, time, _sample_time, cuts)
    if left is None:
        return fallback
    keys = ("cx", "cy", "zoom") if "zoom" in left else ("cx", "cy")
    start = tuple(left[key] for key in keys)
    if left is right:
        return start
    fraction = (time - left["time"]) / (right["time"] - left["time"])
    return framing_core.interpolate(start, (right[key] for key in keys), fraction)


def face_boxes_at(samples, time, cuts=()):
    """Avoid blending unrelated boxes when the shot or number of faces changes."""
    left, right = _visual_layout.surrounding_samples(samples, time, _sample_time, cuts)
    if left is None:
        return []
    boxes, following = left["face_boxes"], right["face_boxes"]
    if left is right:
        return boxes
    fraction = (time - left["time"]) / (right["time"] - left["time"])
    if len(boxes) != len(following):
        return boxes if fraction < 0.5 else following
    return [framing_core.interpolate(a, b, fraction) for a, b in zip(boxes, following)]


def _get_cv2_interpolation(cfg=None):
    """
    Resolve OpenCV interpolation mode from runtime config.

    Args:
        cfg: Runtime config that may contain `video_scale_algo`.

    Returns:
        OpenCV interpolation constant.
    """
    algo = str(
        getattr(cfg, "video_scale_algo", None)
        or video_scale_algo.get()
        or os.environ.get("OSC_VIDEO_SCALE_ALGO", "lanczos")
    ).lower()
    mapping = {
        "lanczos": cv2.INTER_LANCZOS4,
        "bicubic": cv2.INTER_CUBIC,
        "bilinear": cv2.INTER_LINEAR,
        "area": cv2.INTER_AREA,
    }
    return mapping.get(algo, cv2.INTER_LANCZOS4)


def _resize_frame(frame, size, cfg=None):
    """
    Resize frame using configured interpolation algorithm.

    Args:
        frame: Input image/frame array.
        size: Target `(width, height)`.
        cfg: Runtime config that may define `video_scale_algo`.

    Returns:
        Resized frame.
    """
    return cv2.resize(frame, size, interpolation=_get_cv2_interpolation(cfg))



# ── Aspect Ratio Helpers ────────────────────────────────────────────────
RATIO_MAP = render_layout_core.ASPECT_RATIOS
VERTICAL_RATIOS = render_layout_core.VERTICAL_RATIOS
_is_vertical_ratio = render_layout_core.is_vertical


def _get_render_dims(cfg, rasio, source_h=1080):
    """Keep Studio's source-height mode and legacy 16:9 fallback for split."""
    default = render_layout_core.DEFAULT_RENDER_HEIGHT
    mode = str(getattr(cfg, "render_output_height", default)).lower()
    if mode == "source":
        edge = source_h
    else:
        try:
            edge = int(mode)
        except ValueError:
            edge = default
    ratio = rasio if rasio in RATIO_MAP else "16:9"
    return render_layout_core.dimensions(ratio, edge, ties_up=True)


