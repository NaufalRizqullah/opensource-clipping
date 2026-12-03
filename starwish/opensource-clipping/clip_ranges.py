"""Normalize requested source timestamps before sending them to the media tools."""

import math
import re

from caption_timing import validate_font_style


_CLOCK = re.compile(r"(?:(?P<hours>[0-9]+):)?(?P<minutes>[0-9]+):(?P<seconds>[0-5][0-9](?:\.[0-9]+)?)")


def _seconds(value):
    if isinstance(value, str):
        clock = _CLOCK.fullmatch(value)
        if not clock:
            raise ValueError("Use seconds as a number, or a timestamp such as 06:00 or 01:06:00.5.")
        hours, minutes, seconds = clock.groups()
        if hours is not None and (len(minutes) != 2 or int(minutes) >= 60):
            raise ValueError("Minutes in an HH:MM:SS timestamp must be between 00 and 59.")
        seconds = float(hours or 0) * 3600 + float(minutes) * 60 + float(seconds)
    elif type(value) in (int, float):
        try:
            seconds = float(value)
        except OverflowError as exc:
            raise ValueError("Timestamp exceeds the supported numeric range.") from exc
    else:
        raise ValueError("Each timestamp must be a number or a clock string.")
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Timestamps must be finite and nonnegative.")
    return seconds


def validate_clip_count(value):
    if type(value) is not int or not 1 <= value <= 3:
        raise ValueError("clips must be an integer from 1 to 3.")
    return value


def normalize_hook(value):
    if not isinstance(value, dict) or value.keys() != {"start", "end"}:
        raise ValueError("hook requires start and end relative to the selected clip.")
    start, end = _seconds(value["start"]), _seconds(value["end"])
    if end - start < 1 / 30 - 1e-9:
        raise ValueError("The hook must last at least one video frame (1/30 second).")
    return {"start": start, "end": end}


def normalize_ranges(value):
    if not isinstance(value, list) or not 1 <= len(value) <= 3:
        raise ValueError("Provide between one and three ranges.")
    result = []
    for index, item in enumerate(value, start=1):
        if (not isinstance(item, dict) or not {"start", "end"} <= item.keys()
                or item.keys() - {"start", "end", "title", "font_style"}):
            raise ValueError(f"Range {index} requires start and end, with optional title and font_style.")
        start, end = _seconds(item["start"]), _seconds(item["end"])
        if end <= start:
            raise ValueError(f"Range {index} must end after its start.")
        interval = {"start": start, "end": end}
        if "title" in item:
            title = item["title"]
            if not isinstance(title, str) or not title.strip() or len(title) > 160 or not title.isprintable():
                raise ValueError(f"Range {index} title must contain 1 to 160 printable characters.")
            interval["title"] = title.strip()
        if "font_style" in item:
            interval["font_style"] = validate_font_style(item["font_style"])
        result.append(interval)
    return result
