"""Clip subtitle cues to a source interval and write subtitles on its local timeline."""

from dataclasses import dataclass, replace
from html import escape
from math import isfinite
from pathlib import Path
import textwrap


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str
    words: tuple[Word, ...] = ()


def _clean(text):
    return " ".join("".join(c for c in text if c.isprintable() or c.isspace() or c in "\u200c\u200d").split())


def shift_cue(cue, offset):
    words = tuple(replace(w, start=w.start + offset, end=w.end + offset) for w in cue.words)
    return replace(cue, start=cue.start + offset, end=cue.end + offset, words=words)


def prepend_hook_cues(cues, timeline):
    intro = []
    for span in timeline[:-1]:
        local = clip_cues(cues, span.start, min(span.end, span.start + span.duration))
        intro.extend(shift_cue(cue, span.offset) for cue in local)
    return [*intro, *(shift_cue(cue, timeline[-1].offset) for cue in cues)]


def _local_words(cue, start, end, seen):
    original = _clean(cue.text)
    cursor = 0
    words = []
    for word in cue.words:
        text = _clean(word.text)
        if not text or not isfinite(word.start) or not isfinite(word.end):
            continue
        # Respect the source language's spaces, including punctuation and scripts
        # which concatenate adjacent tokens. Some providers strip token whitespace.
        pos = original.find(text, cursor)
        if pos >= 0:
            spaced = pos > 0 and original[pos - 1].isspace()
            cursor = pos + len(text)
        else:
            spaced = word.text[:1].isspace()
        left = max(start, cue.start, word.start)
        right = min(end, cue.end, word.end)
        key = (round(word.start * 1000), text)
        if right > left and key not in seen:
            seen.add(key)
            words.append(Word(left - start, right - start, (" " if spaced else "") + text))
    return words


def clip_cues(cues, start, end):
    """Return intersecting captions and real word timings, rebased to clip zero."""
    if not isfinite(start) or not isfinite(end) or not 0 <= start < end:
        raise ValueError("Invalid caption interval.")
    result = []
    seen_words = set()
    for cue in sorted(cues, key=lambda c: c.start):
        if not isfinite(cue.start) or not isfinite(cue.end):
            continue
        left, right = max(start, cue.start), min(end, cue.end)
        if left >= right:
            continue
        if cue.words:
            words = _local_words(cue, start, end, seen_words)
            for i in range(0, len(words), 5):
                first = words[i]
                group = (Word(first.start, first.end, first.text.lstrip()), *words[i + 1:i + 5])
                result.append(Cue(group[0].start, max(w.end for w in group),
                                  "".join(w.text for w in group).strip(), group))
        else:
            text = _clean(cue.text)
            if not text:
                continue
            left -= start
            right -= start
            if result and not result[-1].words and left < result[-1].end:
                last = result[-1]
                if text == last.text:
                    result.pop()
                    left, right = last.start, max(right, last.end)
                elif text.startswith(last.text + " "):
                    result.pop()
                    if left > last.start:
                        result.append(Cue(last.start, left, last.text))
            result.append(Cue(left, right, text))
    return sorted(result, key=lambda c: c.start)


ASPECT_RATIOS = {"9:16": (9, 16), "16:9": (16, 9), "1:1": (1, 1), "4:5": (4, 5), "3:4": (3, 4)}
RENDER_HEIGHTS = (360, 480, 720, 1080)
DEFAULT_RENDER_HEIGHT = 1080
# libass scales this reference canvas, including line wrapping, margins and outlines, to the video.
ASS_REFERENCE_HEIGHT = 720


def render_dimensions(ratio, render_height=DEFAULT_RENDER_HEIGHT):
    if not isinstance(ratio, str) or ratio not in ASPECT_RATIOS:
        raise ValueError("ratio must be one of " + ", ".join(ASPECT_RATIOS) + ".")
    if type(render_height) is not int or render_height not in RENDER_HEIGHTS:
        raise ValueError("render_height must be one of " + ", ".join(map(str, RENDER_HEIGHTS)) + ".")
    width, height = ASPECT_RATIOS[ratio]
    # Round to even dimensions for H.264/yuv420p, e.g. 854 x 480 for 16:9.
    scale = render_height / min(width, height)
    return 2 * round(width * scale / 2), 2 * round(height * scale / 2)


def validate_font_style(value):
    if value not in ("CLASSIC", "HORMOZI", "CINEMATIC"):
        raise ValueError("font_style must be CLASSIC, HORMOZI or CINEMATIC.")
    return value


def validate_subtitle_mode(value):
    if value not in ("karaoke", "plain", "off"):
        raise ValueError("subtitle_mode must be karaoke, plain or off.")
    return value


def _ass_header(width, height, font, size, *, bold=0, outline=3, shadow=1, align=2, margin_v,
                margin_lr=42, wrap=0, outline_color="&H00191919"):
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: {wrap}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{size},&H00FFFFFF,&H00FFFFFF,{outline_color},&H80000000,{bold},0,0,0,100,100,0,0,1,{outline},{shadow},{align},{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _caption_header(font_style, ratio):
    width, height = render_dimensions(ratio, ASS_REFERENCE_HEIGHT)
    if validate_font_style(font_style) == "CLASSIC":
        return _ass_header(width, height, "DejaVu Sans", 45, bold=-1, margin_v=round(104 * height / 1280))

    # The harness and the YouTube tool also import this module, but only the
    # render workspace needs the same config that Web Studio imports.
    from clipping import config

    if ratio == "16:9":
        scale = height / 1080
        size, align, bottom, side = config.ASS_FONT_169, config.ASS_ALIGN_169, config.ASS_MARGIN_169, 40
    else:
        scale = height / 1920
        size, align, bottom, side = config.ASS_FONT_916, config.ASS_ALIGN_916, config.ASS_MARGIN_916, 60
    return _ass_header(width, height, config.DAFTAR_FONT[font_style]["utama"]["nama"],
                       int(size * scale), align=align, margin_v=int(bottom * scale), margin_lr=int(side * scale),
                       wrap=1, outline_color="&H00000000", outline=3, shadow=2.5)


def _stamp(ticks, resolution):
    seconds, fraction = divmod(ticks, resolution)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if resolution == 1000:
        return f"{hours:02}:{minutes:02}:{seconds:02},{fraction:03}"
    return f"{hours}:{minutes:02}:{seconds:02}.{fraction:02}"


def _ass_text(text):
    # Literal caption characters must never become ASS overrides or line breaks.
    return text.translate(str.maketrans({"\\": "＼", "{": "｛", "}": "｝"}))


def _ass_events(cue, karaoke):
    """Split at real word boundaries so the highlight also turns off during pauses."""
    if not karaoke or not cue.words:
        yield cue.start, cue.end, _ass_text(_clean(cue.text))
        return
    words = cue.words
    plain = [_ass_text(w.text) for w in words]
    cursor = cue.start
    for i, word in enumerate(words):
        begin = max(cursor, cue.start, word.start)
        stop = min(cue.end, word.end, words[i + 1].start if i + 1 < len(words) else cue.end)
        if stop <= begin:
            continue
        if cursor < begin:
            yield cursor, begin, "".join(plain).strip()
        highlighted = plain.copy()
        highlighted[i] = r"{\1c&H00FFFF&}" + plain[i] + r"{\r}"
        yield begin, stop, "".join(highlighted).strip()
        cursor = stop
    if cursor < cue.end:
        yield cursor, cue.end, "".join(plain).strip()


def write_captions(cues, srt_path, ass_path, font_style="CLASSIC", ratio="9:16", subtitle_mode="karaoke", *, burn_cues=None):
    """Return the counts of written SRT entries and entries with word timings."""
    validate_subtitle_mode(subtitle_mode)
    header = None if subtitle_mode == "off" else _caption_header(font_style, ratio)
    srt = []
    word_timed_cues = 0
    if header is not None and burn_cues is None:
        cues = burn_cues = tuple(cues)
    for cue in cues:
        begin, stop = round(cue.start * 1000), round(cue.end * 1000)
        if stop <= begin:
            continue
        text = escape(_clean(cue.text), quote=False).replace("{\\", "｛＼")
        srt.append(f"{len(srt) + 1}\n{_stamp(begin, 1000)} --> {_stamp(stop, 1000)}\n{text}\n\n")
        word_timed_cues += bool(cue.words)
    Path(srt_path).write_text("".join(srt), encoding="utf-8")
    counts = len(srt), word_timed_cues
    if header is None:
        return counts
    dialogues = []
    for cue in burn_cues:
        if round(cue.end * 1000) <= round(cue.start * 1000):
            continue
        for left, right, line in _ass_events(cue, karaoke=subtitle_mode == "karaoke"):
            begin_cs, end_cs = round(left * 100), round(right * 100)
            if end_cs > begin_cs:
                dialogues.append(f"Dialogue: 0,{_stamp(begin_cs, 100)},{_stamp(end_cs, 100)},Default,,0,0,0,,{line}\n")
    Path(ass_path).write_text(header + "".join(dialogues), encoding="utf-8")
    return counts


def write_thumbnail_title(path, title, font_style, ratio="9:16"):
    width, height = render_dimensions(ratio, ASS_REFERENCE_HEIGHT)
    font = "DejaVu Sans"
    if validate_font_style(font_style) != "CLASSIC":
        from clipping.config import DAFTAR_FONT

        font = DAFTAR_FONT[font_style]["khusus"]["nama"]
    # Escape the title before adding our own ASS line breaks.
    lines = textwrap.wrap(_ass_text(_clean(title)), width=14 * width // 720)
    size = min(82, 990 * height // (1280 * max(1, len(lines))))
    header = _ass_header(width, height, font, size, outline=4, align=5, margin_v=0)
    text = r"\N".join(lines)
    path.write_text(header + f"Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,{text}\n", encoding="utf-8")
