"""Thumbnail frame selection and title layout shared by Studio and Starwish."""

from functools import lru_cache
import math
from typing import NamedTuple


FPS = 30


def pick_frame(counts, *, fps=FPS, titled=True):
    """Return the retained segment and its local frame, excluding all intros."""
    if not counts or any(type(n) is not int or n < 1 for n in counts):
        raise ValueError("A thumbnail requires at least one frame per segment.")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid thumbnail frame rate.")
    frame = min(round(5 * fps), sum(counts) // 2) if titled else 0
    for index, count in enumerate(counts):
        if frame < count:
            return index, frame
        frame -= count


def title_face(style, presets):
    """Resolve a named accent from Studio config, never a job-supplied font path."""
    if style == "CLASSIC":
        return "DejaVu Sans", False
    face = presets[style]["khusus"]
    return face["nama"], bool(face["bold"])


@lru_cache(maxsize=16)
def load_face(path):
    # The harness and extraction tools run without image libraries.
    from PIL import ImageFont

    return ImageFont.truetype(str(path), 256)


class TitleLayout(NamedTuple):
    lines: tuple
    size: int
    outline: int
    margin: int


def _wrap(words, limit, measure):
    """Greedy word wrap, splitting an oversized token only when it cannot fit alone."""
    lines = []
    line = ""
    for word in words:
        candidate = f"{line} {word}" if line else word
        if measure(candidate) <= limit:
            line = candidate
            continue
        if line:
            lines.append(line)
        if measure(word) <= limit:
            line = word
            continue
        line = ""
        for char in word:
            if line and measure(line + char) > limit:
                lines.append(line)
                line = ""
            line += char
    if line:
        lines.append(line)
    return lines


def title_layout(title, width, height, face):
    """Measure in line-height units so Pillow and libass share the same breaks."""
    words = title.split()
    edge = min(width, height)
    margin = round(width * 0.06)
    outline = max(1, round(edge / 180))
    safe_width = max(1, width - 2 * (margin + outline))
    safe_height = max(1, height * .75 - 2 * outline)
    metrics = sum(face.getmetrics()) if face is not None else 1

    @lru_cache(maxsize=512)
    def measure(text):
        if face is None:
            # The ASS exporter can also run outside a workspace with installed fonts.
            return len(text) * .64
        left, _, right, _ = face.getbbox(text)
        return (right - left) / metrics

    size = max(1, round(edge * .125))
    lines = _wrap(words, safe_width / size, measure)
    if len(lines) * size > safe_height:
        # Shrinking the text may also remove rows. Find the largest size that fits.
        low, high = 1, size - 1
        while low < high:
            middle = (low + high + 1) // 2
            trial = _wrap(words, safe_width / middle, measure)
            if len(trial) * middle <= safe_height:
                low = middle
            else:
                high = middle - 1
        size = low
        lines = _wrap(words, safe_width / size, measure)

    # Balance short final lines without adding a row or splitting another word.
    limit = safe_width / size
    if len(lines) > 1 and all(measure(word) <= limit for word in words):
        low, high = max(map(measure, words)), limit
        for _ in range(7):
            middle = (low + high) / 2
            trial = _wrap(words, middle, measure)
            if len(trial) > len(lines):
                low = middle
            else:
                high, lines = middle, trial
    return TitleLayout(tuple(lines), size, outline, margin)


def draw_title(image, title, face):
    """Draw Studio's centered, outlined title on a half-darkened RGB image."""
    from PIL import Image, ImageDraw

    width, height = image.size
    layout = title_layout(title, width, height, face)
    if not layout.lines:
        return image
    font = face.font_variant(size=max(1, round(face.size * layout.size / sum(face.getmetrics()))))
    result = Image.blend(image, Image.new("RGB", image.size), .5)
    draw = ImageDraw.Draw(result)
    top = (height - len(layout.lines) * layout.size) / 2
    for i, line in enumerate(layout.lines):
        left, upper, right, lower = font.getbbox(line)
        x = (width - right - left) / 2
        y = top + i * layout.size + (layout.size - upper - lower) / 2
        draw.text((round(x), round(y)), line, font=font, fill="white",
                  stroke_width=layout.outline, stroke_fill="black")
    return result
