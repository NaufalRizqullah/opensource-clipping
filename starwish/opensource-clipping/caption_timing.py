"""Clip subtitle cues to a source interval and write subtitles on its local timeline."""

from dataclasses import dataclass
from html import escape
from math import isfinite
from pathlib import Path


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


_ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,45,&H00FFFFFF,&H00FFFFFF,&H00191919,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,42,42,104,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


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


def _ass_events(cue):
    """Split at real word boundaries so the highlight also turns off during pauses."""
    if not cue.words:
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


def write_captions(cues, srt_path, ass_path):
    """Write a plain SRT sidecar and an ASS subtitle track for the portrait renderer."""
    srt = []
    dialogues = []
    for cue in cues:
        begin, stop = round(cue.start * 1000), round(cue.end * 1000)
        if stop <= begin:
            continue
        text = escape(_clean(cue.text), quote=False).replace("{\\", "｛＼")
        srt.append(f"{len(srt) + 1}\n{_stamp(begin, 1000)} --> {_stamp(stop, 1000)}\n{text}\n\n")
        for left, right, line in _ass_events(cue):
            begin_cs, end_cs = round(left * 100), round(right * 100)
            if end_cs > begin_cs:
                dialogues.append(f"Dialogue: 0,{_stamp(begin_cs, 100)},{_stamp(end_cs, 100)},Default,,0,0,0,,{line}\n")
    Path(srt_path).write_text("".join(srt), encoding="utf-8")
    Path(ass_path).write_text(_ASS_HEADER + "".join(dialogues), encoding="utf-8")
