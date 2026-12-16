"""Create Studio covers from already-framed video before adding subtitles."""

import math
from pathlib import Path
import urllib.request

import cv2
from PIL import Image

from clipping import thumbnail_core


def _read_frame(video_path, seconds):
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if math.isfinite(fps) and fps > 0 and math.isfinite(count) and count >= 1:
            if seconds is None:
                _, frame = thumbnail_core.pick_frame([int(count)], fps=fps)
            else:
                frame = min(int(count) - 1, round(seconds * fps))
            if frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, frame = cap.read()
        if not ok:
            # Some containers report a frame count past the last decodable picture.
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Tidak ada frame yang dapat dibaca untuk thumbnail.")
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def buat_thumbnail(video_path, output_image_path, teks, cfg, seconds=None):
    """Use the selected segment's local time or choose a frame for a standalone video."""
    image = _read_frame(video_path, seconds)
    if teks and teks.strip():
        path = Path(cfg.file_font_thumbnail)
        if not path.is_file():
            # Studio may have downloaded the same face while preparing subtitles.
            cached = Path(cfg.font_dir) / path.name if getattr(cfg, "font_dir", None) else path
            if cached.is_file():
                path = cached
            else:
                urllib.request.urlretrieve(cfg.url_font_thumbnail, str(path))
        image = thumbnail_core.draw_title(image, teks, thumbnail_core.load_face(path.resolve()))
    image.save(output_image_path, quality=92)
