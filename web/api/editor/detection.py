"""Optional explicit, bounded CPU scan. The only model is inside the offline image."""
import os
from pathlib import Path
import subprocess
from functools import lru_cache
from statistics import median

from clipping import framing_core, gaming_split
from . import media, render, timeline
from .framing import oriented

MODEL = "haarcascade_frontalface_default.xml"
MODEL_SHA256 = "0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0"


@lru_cache(maxsize=1)
def _classifier():
    try:
        import cv2
        cv2.setNumThreads(1)
        path = Path(cv2.data.haarcascades) / MODEL
        if path.stat().st_size != 930127 or render.fingerprint(path) != MODEL_SHA256:
            return None
        model = cv2.CascadeClassifier(str(path))
        return None if model.empty() else model
    except Exception:
        return None


def available():
    return os.getenv("OSC_EDITOR_DETECTOR") == "opencv" and _classifier() is not None


def choose(samples, source, gaming):
    if gaming:
        return gaming_split.stable_facecam(samples, source)
    # Only lock a solo subject. Ambiguous groups keep the manual fallback.
    faces = [(t, boxes[0]) for t, boxes in enumerate(samples) if len(boxes) == 1]
    if len(faces) < max(3, len(samples)*.6):
        return None
    points = [dict(time=t, cx=x+w/2, cy=y+h/2) for t, (x,y,w,h) in faces]
    track = framing_core.smooth_track(points, radius=source[0]*.04,
                                      smoothing=framing_core.DEFAULT_SMOOTHING,
                                      snap_distance=source[0]*.25)
    cx, cy = (median(p[k] for p in track) for k in ("cx", "cy"))
    return min((r for _, r in faces), key=lambda r: abs(r[0]+r[2]/2-cx)+abs(r[1]+r[3]/2-cy))


def detect(clip, work, report, cut, gaming):
    if not available():
        raise ValueError("Detektor lokal tidak tersedia. Gunakan crop tengah atau manual.")
    import numpy as np
    path, meta = media.require_source(clip)
    if cut.stop > timeline.describe(clip)["frames"]:
        raise ValueError("Rentang deteksi di luar sumber.")
    width, height = oriented(meta)
    factor = min(1, 1280/max(width, height))
    w, h = max(1, round(width*factor)), max(1, round(height*factor))
    samples = []
    frames = min(9, cut.stop-cut.first)
    for i in range(frames):
        report(i*10)
        frame = cut.first + int((i+.5)*(cut.stop-cut.first)/frames)
        try:
            raw = subprocess.check_output(["ffmpeg","-nostdin","-v","error",*render.INPUT,
                    "-ss",str(frame/30),"-i",str(path),"-frames:v","1","-vf",f"scale={w}:{h}",
                    "-f","rawvideo","-pix_fmt","gray","-"], timeout=15)
        except subprocess.SubprocessError as exc:
            raise ValueError("Frame deteksi tidak tersedia. Pilih area manual.") from exc
        boxes = []
        if len(raw) == w*h:
            gray = np.frombuffer(raw, dtype=np.uint8).reshape((h,w))
            for x,y,bw,bh in _classifier().detectMultiScale(gray, 1.1, 5):
                left, top = round(x*width/w), round(y*height/h)
                boxes.append((left, top, min(width-left,round(bw*width/w)), min(height-top,round(bh*height/h))))
        samples.append(boxes)
    roi = choose(samples, (width,height), gaming)
    return {"detected": ":".join(map(str, roi)) if roi else None}
