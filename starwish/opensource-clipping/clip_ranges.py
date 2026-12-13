"""Normalize requested source timestamps before sending them to the media tools."""

import math
import re
from typing import NamedTuple

from caption_timing import validate_font_style
from kinetic import TEXT_SETTINGS
from video_effects import EFFECT_SETTINGS
from video_quality import QUALITY_SETTINGS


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


# These settings can change without changing the saved dialogue timeline.
REUSE_SETTINGS = {"font_style", "subtitle_mode", "ratio", "render_height", "watermark",
                  "bgm_mode", "bgm_track", "bgm_volume_percent", "bgm_normalize",
                  "dynamic_split", "face_tracking", "track_deadzone", "speaker_focus", "voiceover",
                  *TEXT_SETTINGS, *EFFECT_SETTINGS, *QUALITY_SETTINGS}


def validate_reuse(params):
    if type(params.get("reuse", False)) is not bool:
        raise ValueError("reuse must be a boolean.")
    if params.get("reuse") and "bgm_mood" in params:
        raise ValueError("Reuse keeps the saved music. Omit bgm_mood or choose a replacement bgm_track.")
    if params.get("reuse") and params.keys() - REUSE_SETTINGS - {"reuse"}:
        raise ValueError("Reuse takes the original MP4, saved edits and transcript. Only override render settings.")


def normalize_hook(value):
    if not isinstance(value, dict) or value.keys() != {"start", "end"}:
        raise ValueError("hook requires start and end relative to the selected clip.")
    start, end = _seconds(value["start"]), _seconds(value["end"])
    if end - start < 1 / 30 - 1e-9:
        raise ValueError("The hook must last at least one video frame (1/30 second).")
    return {"start": start, "end": end}


def validate_hook_v2(value, hook=None):
    if type(value) is not bool:
        raise ValueError("hook_v2 must be a boolean.")
    if value and hook is not None:
        raise ValueError("Choose either hook or hook_v2.")
    return value


def normalize_broll(value):
    if not isinstance(value, dict) or "file" not in value or value.keys() - {"file", "duration", "placement", "description"}:
        raise ValueError("Invalid broll settings. Supply an attached MP4 filename.")
    name = value["file"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9 _.\-]*\.[mM][pP]4", name):
        raise ValueError("broll.file must be an MP4 attachment basename.")
    seconds = value.get("duration", 4)
    if type(seconds) is not int or not 3 <= seconds <= 5:
        raise ValueError("broll.duration must be 3, 4 or 5 seconds.")
    result = {"file": name, "duration": seconds}
    placement = value.get("placement", "center")
    if placement not in ("center", "qwen"):
        raise ValueError("broll.placement must be center or qwen.")
    if "placement" in value:
        result["placement"] = placement
    if placement == "qwen" or "description" in value:
        description = value.get("description")
        if not isinstance(description, str) or not 1 <= len(description.strip()) <= 240:
            raise ValueError("Supply a broll.description of 1–240 characters for Qwen placement.")
        result["description"] = description.strip()
    return result


# Studio's default 0.12 s transition occupies four whole frames at 30 fps.
WHITE_FLASH_FRAMES = 4


class PlaybackSpan(NamedTuple):
    offset: float
    start: float
    end: float
    duration: float
    flash_frames: int = 0


def hook_timeline(parts, main_length, *, flash_frames=0):
    """Map each intro onto 30 fps output time, followed by the entire main clip."""
    spans = []
    frames = 0
    for part in parts:
        start, end = part["start"], part["end"]
        if not 0 <= start < end <= main_length + 1e-9:
            raise ValueError("Hook is outside the selected clip.")
        count = math.floor((end - start) * 30 + 0.5)
        if count < 1:
            raise ValueError("The hook must last at least one frame.")
        spans.append(PlaybackSpan(frames / 30, start, end, count / 30, flash_frames))
        frames += count + flash_frames
    spans.append(PlaybackSpan(frames / 30, 0.0, main_length, main_length))
    return spans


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
