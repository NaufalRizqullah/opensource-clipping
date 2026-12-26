"""Source-pixel geometry and stable facecam selection for vertical gameplay."""

from math import ceil
from statistics import median
from typing import NamedTuple


class Rect(NamedTuple):
    x: int
    y: int
    width: int
    height: int

    def center_crop(self, width, height):
        """Largest centered rectangle matching the requested aspect ratio."""
        w = min(self.width, max(1, round(self.height * width / height)))
        h = min(self.height, max(1, round(self.width * height / width)))
        return Rect(self.x + (self.width - w) // 2, self.y + (self.height - h) // 2, w, h)

    def pixels(self, frame):
        return frame[self.y:self.y + self.height, self.x:self.x + self.width]


def check_bounds(roi, source):
    x, y, w, h = roi
    width, height = source
    if min(x, y) < 0 or min(w, h) < 2 or x + w > width or y + h > height:
        raise ValueError(f"--facecam-roi di luar video sumber {width}x{height}.")


class Layout(NamedTuple):
    camera: Rect | None
    game: Rect
    top: int
    camera_target: Rect | None = None


def plan(source, output, roi, top_ratio, game_crop, *, fit_camera=False, auto_height=False):
    """Size the panels once per clip. Camera selection and panel height are independent."""
    frame = Rect(0, 0, *source)
    width, height = output
    if roi is None:
        # No reliable webcam. Don't zoom into a random game character.
        return Layout(None, frame.center_crop(width, height), 0)
    check_bounds(roi, source)
    camera = Rect(*roi)
    # The nearest even height keeps the split aligned with the chroma grid.
    natural = 2 * round(width * camera.height / (2 * camera.width))
    # A very tall manual selection may not leave any room for gameplay.
    match_camera = auto_height and 2 <= natural <= height - 2
    top = natural if match_camera else max(2, min(height - 2, 2 * round(height * top_ratio / 2)))
    panel = Rect(0, 0, width, top)
    if match_camera:
        target = panel
    elif fit_camera:
        target = panel.center_crop(camera.width, camera.height)
        # A one-pixel rounding gap doesn't need a blurred backdrop.
        if width - target.width <= 1 and top - target.height <= 1:
            target = panel
    else:
        camera = camera.center_crop(width, top)
        target = panel
    gameplay = frame.center_crop(*map(int, game_crop.split(":")))
    return Layout(camera, gameplay.center_crop(width, height - top), top, target)


def side_windows(width, height):
    """Overlapping close-ups let short-range detectors see a small overlay."""
    w = min(width, round(height * 0.60))
    h = round(height * 0.55)
    for x in (0, width - w):
        for y in (0, (height - h) // 2, height - h):
            yield Rect(x, y, w, h)


def stable_facecam(samples, source):
    """Find a small, persistent side face. Each frame gets at most one vote.

    Freeze the median position for the entire clip, including hooks and trims.
    Reject competing overlays and faces that only appear in a short cutaway.

    A streamer leans and moves inside the webcam, so the same overlay can shift
    by a fair share of its own size between samples. Cluster with that movement
    in mind instead of requiring the face to stay nearly still.
    """
    width, height = source
    frames = []
    for boxes in samples:
        faces = []
        for x, y, w, h in boxes:
            cx, cy = x + w / 2, y + h / 2
            if min(cx, width - cx) > width * 0.26 or not 0.025 <= h / height <= 0.26:
                continue
            faces.append((cx, cy, max(w, h)))
        frames.append(faces)

    def nearby(a, b):
        return (abs(a[0] - b[0]) <= 0.09 * width and abs(a[1] - b[1]) <= 0.13 * height
                and 0.55 <= a[2] / b[2] <= 1.8)

    candidates = []
    required = max(3, ceil(len(frames) * 0.5))
    for frame in frames:
        for anchor in frame:
            matches = []
            for faces in frames:
                close = [face for face in faces if nearby(face, anchor)]
                if close:
                    matches.append(min(close, key=lambda f: abs(f[0] - anchor[0]) + abs(f[1] - anchor[1])))
            if len(matches) >= required:
                candidates.append((len(matches), tuple(map(median, zip(*matches)))))
    if not candidates:
        return None
    votes, best = max(candidates)
    # Two equally persistent overlays mean the detector cannot tell which one
    # is the streamer. A single weaker face inside the same overlay is fine.
    if any(count >= votes * 0.9 and not nearby(face, best) for count, face in candidates):
        return None

    cx, cy, size = best
    # Include the streamer's shoulders and some headroom even near frame edges.
    w, h = min(width, round(size * 3.2)), min(height, round(size * 2.2))
    x = max(0, min(width - w, round(cx - w / 2)))
    y = max(0, min(height - h, round(cy - h * 0.43)))
    return Rect(x, y, w, h)
