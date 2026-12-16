"""Word emphasis, line wrapping and ASS animation shared by Studio and Starwish.

The renderers supply their own measured widths and speech timestamps. This
module can also run in the isolated agent without fonts or media libraries.
"""

from typing import NamedTuple


BOUNCE_PEAK = 1.15
PEAK_MS = 80
SETTLE_MS = 150
WHITE = "FFFFFF"
YELLOW = "00FFFF"


class Emphasis(NamedTuple):
    face: dict
    scale: int
    animation: str | None
    is_keyword: bool

    def font_tag(self):
        name = str(self.face["nama"]).replace("{", "").replace("}", "").strip()
        bold = 1 if int(self.face.get("bold", 0)) else 0
        return rf"\fn{name}\b{bold}"


def emphasis(item, faces, scales):
    """Resolve a plan entry against the preset. Unlisted words use the base face."""
    if not item:
        return Emphasis(faces["utama"], scales[0], None, False)
    face = faces["khusus" if item.get("style", "khusus") == "khusus" else "utama"]
    level = item.get("scale_level", 2)
    scale = scales[int(level)] if level in (2, 3) else scales[1]
    return Emphasis(face, scale, item.get("animasi", "bounce_pop"), True)


class WordBox(NamedTuple):
    index: int
    text: str
    emphasis: Emphasis
    width: float
    height: float
    gap: float


class Line(NamedTuple):
    words: list[tuple[WordBox, float]]
    width: float
    height: float

    @property
    def first_index(self):
        first, _ = self.words[0]
        return first.index


def wrap_words(boxes, limit):
    """Place words before revealing any of them. A new row drops the leading gap."""
    words = []
    width = height = 0
    for box in boxes:
        if words and width + box.gap + box.width > limit:
            yield Line(words, width, height)
            words = []
            width = height = 0
        offset = width + box.gap if words else 0
        words.append((box, offset))
        width = offset + box.width
        height = max(height, box.height)
    if words:
        yield Line(words, width, height)


def position(x, y):
    return rf"\pos({x},{y})"


def scale_tag(scale):
    return rf"\fscx{scale}\fscy{scale}"


def plain_tags(style, x, y, *, rise, delay_ms=None, available_ms=SETTLE_MS):
    """Return position and transforms for a word in plain mode.

    Studio starts all words at the line onset and reveals each after a delay.
    Starwish starts each event at the word onset and shortens the animation
    near the end of a cue. Keep each renderer's original scale rounding.
    """
    delayed = delay_ms is not None
    start = delay_ms if delayed else 0
    duration = min(SETTLE_MS, available_ms)
    settle = start + duration
    pos = position(x, y)
    target = scale_tag(style.scale)
    hide = r"\alpha&HFF&" if delayed else ""
    show = rf"\t({start},{start},\alpha&H00&)" if delayed else ""
    if style.animation == "stagger_up" and duration > 0:
        pos = rf"\move({x},{y + rise},{x},{y},{start},{settle})"
    elif style.animation == "bounce_pop" and duration >= 2:
        quantize = int if delayed else round
        small = scale_tag(quantize(style.scale * 0.70))
        large = scale_tag(quantize(style.scale * BOUNCE_PEAK))
        peak = start + round(duration * PEAK_MS / SETTLE_MS)
        return pos, (rf"{hide}{small}{show}\t({start},{peak},{large})"
                     rf"\t({peak},{settle},{target})")
    return pos, hide + target + show


def karaoke_tags(scale, start_ms, end_ms):
    """Animate only the active colour within a single Studio line event."""
    return (rf"{scale_tag(scale)}\t({start_ms},{start_ms},\c&H{YELLOW}&)"
            rf"\t({end_ms},{end_ms},\c&H{WHITE}&)")


def karaoke_spans(start, end, active):
    """Split a timed word into static ASS events for the Starwish renderer."""
    left, right = active
    for a, b, color in ((start, left, WHITE), (left, right, YELLOW), (right, end, WHITE)):
        if b > a:
            yield a, b, color
