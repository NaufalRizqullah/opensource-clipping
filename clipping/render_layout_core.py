"""Frame dimensions and ASS layout shared by Studio and Starwish."""

from typing import NamedTuple


DEFAULT_RENDER_HEIGHT = 1080
ASPECT_RATIOS = {
    "9:16": (9, 16),
    "16:9": (16, 9),
    "1:1": (1, 1),
    "4:5": (4, 5),
    "3:4": (3, 4),
}
# Square output uses the same face crop and subtitle settings as portrait.
VERTICAL_RATIOS = {name for name, (w, h) in ASPECT_RATIOS.items() if w <= h}


def is_vertical(ratio):
    return ratio in VERTICAL_RATIOS


def dimensions(ratio, short_edge, *, ties_up=False):
    """Return even H.264 dimensions after the caller resolves the source size.

    Exactly odd pixel counts are halfway between two valid sizes. Studio
    historically rounds these up. Starwish uses Python's nearest-even rounding.
    """
    w, h = ASPECT_RATIOS[ratio]
    unit = min(w, h)

    def even(part):
        pixels = short_edge * part / unit
        if ties_up:
            whole = int(pixels)
            return whole + whole % 2
        return 2 * round(pixels / 2)

    return even(w), even(h)


class CaptionLayout(NamedTuple):
    size: int
    align: int
    margin_v: int
    margin_lr: int


def caption_layout(ratio, height, *, font_size, align, margin):
    """Scale configured ASS values on the renderer's own PlayRes canvas."""
    vertical = is_vertical(ratio)
    scale = height / (1920 if vertical else 1080)
    return CaptionLayout(int(font_size * scale), align, int(margin * scale),
                         int((60 if vertical else 40) * scale))


def emphasis_scales(maximum):
    """Percentage sizes for regular words and the three emphasis levels."""
    return 100, 110, int((maximum + 100) / 2), maximum
