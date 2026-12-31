"""One clip-relative word clock and ASS representation for preview and export."""
from __future__ import annotations

import hashlib
import html
from functools import lru_cache
import os
import re
import string
import textwrap
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipping.config import DAFTAR_FONT
from clipping import render_layout_core, typography_core
from clipping.subtitle_core import karaoke_windows, word_groups
from .framing import Framing


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Word(Strict):
    id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[A-Za-z0-9_-]{1,96}$")
    text: str = Field(min_length=1, max_length=160)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    group: str = Field(default="main", max_length=96)
    estimated: bool = False

    @model_validator(mode="after")
    def valid(self):
        if self.end <= self.start or not self.text.strip() or "\0" in self.text:
            raise ValueError("Isi kata dan waktu harus valid.")
        return self


class Style(Strict):
    preset: Literal["DEFAULT", "STORYTELLER", "HORMOZI", "CINEMATIC"] = "HORMOZI"
    enabled: bool = True
    karaoke: bool = True
    words_per_group: int = Field(default=5, ge=1, le=15)
    size: int = Field(default=100, ge=40, le=200)
    outline: int = Field(default=3, ge=0, le=10)
    color: str = Field(default="#FFFFFF", pattern=r"^#[a-fA-F0-9]{6}$")
    highlight: str = Field(default="#FFDD37", pattern=r"^#[a-fA-F0-9]{6}$")
    position: Literal["layout", "custom"] = "layout"
    x: int = Field(default=50, ge=0, le=100)
    y: int = Field(default=75, ge=0, le=100)


class Cut(Strict):
    """Half-open 30 fps source range. Order and identity belong to this occurrence."""
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    first: int = Field(ge=0, lt=2592000)
    stop: int = Field(gt=0, le=2592000)

    @model_validator(mode="after")
    def valid(self):
        if self.first >= self.stop:
            raise ValueError("Setiap bagian harus memuat setidaknya satu frame.")
        return self


class Headline(Strict):
    text: str = Field(min_length=1, max_length=120)
    duration: int = Field(default=3000, ge=100, le=30000)
    color: str = Field(default="#FFFFFF", pattern=r"^#[a-fA-F0-9]{6}$")
    position: Literal["top", "middle", "bottom"] = "top"
    size: int = Field(default=100, ge=60, le=160)
    preset: Literal["DEFAULT", "STORYTELLER", "HORMOZI", "CINEMATIC"] = "HORMOZI"


class Opening(Strict):
    mode: Literal["original", "none", "v1", "v2"] = "original"
    clips: list[Cut] = Field(default_factory=list, max_length=6)
    transition: Literal["none", "flash", "glitch"] = "none"
    frames: int = Field(default=4, ge=1, le=30)

    @model_validator(mode="after")
    def valid(self):
        from clipping import hook_core
        if self.mode == "v2":
            hook_core.validate_hook_v2_items(len(self.clips))
        elif self.mode == "v1":
            if len(self.clips) != 1 or not 30 <= self.clips[0].stop-self.clips[0].first <= 300:
                raise ValueError("Hook V1 memerlukan satu cuplikan berdurasi 1–10 detik.")
        elif self.clips or self.transition != "none":
            raise ValueError("Pilih V1 atau V2 untuk menyusun cuplikan.")
        if len({c.id for c in self.clips}) != len(self.clips):
            raise ValueError("ID cuplikan harus unik.")
        return self


class Insert(Cut):
    asset: str = Field(pattern=r"^[0-9a-f]{32}$")
    anchor: Literal["source", "body", "program"] = "body"
    offset: int = Field(default=0, ge=0, lt=2592000)
    muted: bool = True


class Level(Strict):
    volume: int = Field(default=100, ge=0, le=200)
    muted: bool = False
    fade_in: int = Field(default=0, ge=0, le=60000)
    fade_out: int = Field(default=0, ge=0, le=60000)


class Composition(Strict):
    opening: Opening = Field(default_factory=Opening)
    intro: int = Field(default=0, ge=0, le=2592000)
    overlays: list[Insert] | None = Field(default=None, max_length=16)
    source: Level = Field(default_factory=Level)
    music: str = Field(default="original", pattern=r"^(original|off|[0-9a-f]{32})$")
    song: Level = Field(default_factory=lambda: Level(volume=25))
    mode: Literal["background", "ducking"] = "ducking"
    music_offset: int = Field(default=0, ge=0, lt=86400000)
    voice: str = Field(default="original", pattern=r"^(original|off|[0-9a-f]{32})$")
    narration: Level = Field(default_factory=Level)
    script: str = Field(default="", max_length=2000)


class Draft(Strict):
    style: Style = Field(default_factory=Style)
    words: list[Word] = Field(default_factory=list, max_length=6000)
    cuts: list[Cut] | None = Field(default=None, min_length=1, max_length=128)
    framing: Framing | None = None
    headline: Headline | None = None
    composition: Composition | None = None

    def validate_time(self, duration: int):
        last, seen = 0, set()
        for w in self.words:
            if w.id in seen or w.start < last or w.end > duration:
                raise ValueError("Waktu kata tumpang tindih, di luar video, atau ID ganda.")
            seen.add(w.id)
            last = w.end
        return self


def fonts_dir():
    return Path(os.environ.get("OSC_ASSETS_DIR", Path(__file__).resolve().parents[2])) / "fonts"


@lru_cache(maxsize=32)
def _digest(path, size, mtime, inode):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def font_hashes():
    folder = fonts_dir()
    manifest = folder.parent / "fonts.sha256"
    expected = {}
    if manifest.exists() or os.getenv("OSC_EDITOR_RELEASE"):
        try:
            for line in manifest.read_text(encoding="ascii").splitlines():
                digest, name = line.split()
                expected[name] = digest
            if not expected:
                return {}
        except (OSError, ValueError):
            return {}
    hashes = {}
    for faces in DAFTAR_FONT.values():
        for item in faces.values():
            name = item["file"]
            path = folder / name
            if path.is_symlink() or not path.is_file():
                continue
            try:
                stat = path.stat()
                actual = _digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ino)
            except OSError:
                continue
            if not expected or expected.get(name) == actual:
                hashes[name] = actual
    return hashes


def fonts():
    hashes = font_hashes()
    return {key: [item["file"] for item in faces.values()] for key, faces in DAFTAR_FONT.items()
            if all(item["file"] in hashes for item in faces.values())}


def parse_srt(source: str, start: int, stop: int) -> list[Word]:
    """SRT follows the source clock. Preserve cue boundaries even after a trim."""
    if not source.strip():
        return []
    pattern = r"(\d{1,3}):([0-5]\d):([0-5]\d)[,.](\d{3})"

    def ms(parts):
        h, m, s, f = map(int, parts)
        return ((h * 60 + m) * 60 + s) * 1000 + f

    result = []
    for index, block in enumerate(re.split(r"\n[ \t]*\n+", source.replace("\r", "").lstrip("\ufeff").strip())):
        lines = block.strip().splitlines()
        if lines[0].isdigit():
            lines = lines[1:]
        clock = re.fullmatch(pattern + r"\s*-->\s*" + pattern, lines[0].strip()) if lines else None
        if not clock or len(lines) < 2:
            raise ValueError(f"Format SRT salah pada bagian {index+1}.")
        a, b = ms(clock.groups()[:4]), ms(clock.groups()[4:])
        text = html.unescape(re.sub(r"</?(?:i|u|b|font)(?: [^>]*)?>", "", "\n".join(lines[1:])))
        tokens = []
        for line in text.splitlines():
            if tokens:
                tokens[-1] += "\n"
            tokens.extend(line.split())
        if not tokens or b - a < len(tokens):
            raise ValueError("Periksa durasi dan isi SRT.")
        for i, text in enumerate(tokens):
            left = max(start, a + (b - a) * i // len(tokens))
            right = min(stop, a + (b - a) * (i + 1) // len(tokens))
            if right > left:
                result.append(Word(text=text, start=left-start, end=right-start,
                                   estimated=True, group=f"srt-{index}"))
    if not result:
        raise ValueError("Tidak ada teks SRT dalam rentang video yang dipilih.")
    return result


def _color(rgb):
    return f"&H{rgb[5:7]}{rgb[3:5]}{rgb[1:3]}&"


def _time(ms):
    minutes, centiseconds = divmod(round(ms / 10), 6000)
    return f"{minutes//60}:{minutes%60:02}:{centiseconds//100:02}.{centiseconds%100:02}"


def _escape(text):
    # User text never contributes ASS overrides or escape sequences.
    # ZERO WIDTH SPACE prevents a literal backslash from starting \N, \n or \h.
    return (text.replace("\\", "\\\u200b").replace("{", r"\{").replace("}", r"\}")
            .replace("\r", "").replace("\n", r"\N"))


def _display_text(text, width, size):
    """libass wraps at spaces. Add hard breaks for oversized uninterrupted tokens."""
    limit = max(4, int(width / max(1, size)))
    lines = []
    for line in text.split("\n"):
        if len(line) > limit and any(len(token) > limit for token in line.split()):
            lines.extend(textwrap.wrap(line, width=limit, break_on_hyphens=False))
        else:
            lines.append(line)
    return _escape("\n".join(lines))


def _caption_runs(words, info):
    """Split only for rendering. A hand-timed word can cross a seam or an effect."""
    from .timeline import millis

    if "head" in info:
        parts = [(millis(p["offset"]), millis(p["offset"]+p["count"]), p["kind"])
                 for p in info["head"]]
    else:
        parts = [(p["offset"], p["offset"]+p.get("duration",p.get("end",0)-p.get("start",0)), p["kind"])
                 for p in info.get("parts",[]) if p["kind"] != "main" and "offset" in p]
    bounds = sorted(set(info.get("joins", ())) | {t for a,b,_ in parts for t in (a,b)})
    run, previous = [], None
    for word in words:
        left = word.start
        index = bisect_right(bounds,left)
        for right in [*bounds[index:bisect_left(bounds,word.end)], word.end]:
            if run and (previous != index or word.group != run[-1].group or left-run[-1].end > 750):
                yield run, kind
                run = []
            if not run:
                kind = next((k for a,b,k in parts if a <= left < b), "main")
            if kind not in ("flash","glitch"):
                run.append(word if (left,right)==(word.start,word.end)
                           else word.model_copy(update={"start":left,"end":right}))
            previous = index
            left = right
            index += 1
    if run:
        yield run, kind


def compile_ass(draft: Draft, info: dict) -> str:
    w, h = info["width"], info["height"]
    style = draft.style
    draft.validate_time(info["duration"])
    if style.enabled and style.preset not in fonts():
        raise ValueError("Font preset belum tersedia di mesin ini.")
    vertical = w <= h
    scale = min(w, h) / 1080
    size = max(8, round((90 if vertical else 80) * scale * style.size / 100))
    outline = round(style.outline * scale, 2)
    font = DAFTAR_FONT[style.preset]["utama"]["nama"]
    margin = max(2, int(w * .04))
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {w}", f"PlayResY: {h}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,{outline},0,5,{margin},{margin},0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    x, y = w // 2, info.get("seam") or round(h * (.76 if vertical else .87))
    if style.position == "custom":
        x, y = round(w * style.x / 100), round(h * style.y / 100)
    y = max(size, min(h-size, y))
    title = draft.headline
    if title:
        if title.preset not in fonts() or not title.text.strip() or "\0" in title.text:
            raise ValueError("Periksa isi dan font teks pembuka.")
        face = DAFTAR_FONT[title.preset]["utama"]["nama"]
        pixels = max(8, round(min(w,h)*.075*title.size/100))
        # Reserve a separate safe band even when a manual subtitle crosses the title.
        for step in range(pixels, 6, -1):
            rows = textwrap.wrap(" ".join(title.text.split()), max(1,int(w*.86/step)))
            if len(rows)*step*1.2 <= h*.32:
                break
        half = round(len(rows)*step*.6)
        choices = {"top":round(.06*h)+half, "middle":h//2, "bottom":round(.94*h)-half}
        ty = choices[title.position]
        text = _escape("\n".join(rows))
        end = min(title.duration, info["duration"])
        lines.append(f"Dialogue: 1,0:00:00.00,{_time(end)},Default,,0,0,0,,"
                     + rf"{{\an5\pos({w//2},{ty})\fn{face}\fs{step}\bord{max(1,outline)}\c{_color(title.color)}}}" + text)
    if not style.enabled:
        return "\n".join(lines) + "\n"
    base, active = _color(style.color), _color(style.highlight)
    plans = {str(p.get("kata_utama", "")).lower().strip(string.punctuation): p
             for p in info.get("typography", []) if isinstance(p, dict)}
    scales = render_layout_core.emphasis_scales(210 if vertical else 200)
    faces = DAFTAR_FONT[style.preset]
    for run, kind in _caption_runs(draft.words,info):
        advanced = info.get("hook_advanced" if kind in ("hook","hook_v2") else "advanced")
        if style.position == "layout" and "panel_tops" in info:
            section = bisect_right(info["joins"], run[0].start)
            y = info["panel_tops"][section] or round(h * (.76 if vertical else .87))
        for group in word_groups(run, style.words_per_group):
            times = [(word.start, word.end) for word in group]
            windows = (karaoke_windows(times, times[0][0], times[-1][1], hold_until_next=True)
                       if style.karaoke else [(times[0][0], times[-1][1])])
            tokens = []
            for word in group:
                plan = plans.get(word.text.strip().lower().strip(string.punctuation)) if advanced else None
                emphasis = typography_core.emphasis(plan, faces, scales)
                tags = emphasis.font_tag() + typography_core.scale_tag(emphasis.scale)
                text = _display_text(word.text, w-2*margin, size*emphasis.scale/100)
                tokens.append((tags, text))
            for i, (begin, end) in enumerate(windows):
                if _time(begin) == _time(end):
                    continue
                parts = []
                for j, (tags, text) in enumerate(tokens):
                    color = active if i == j and style.karaoke else base
                    parts.append(rf"{{{tags}\c{color}}}" + text)
                row_y = y
                if title and begin < title.duration and abs(y-ty) < half+size*1.75:
                    row_y = round(h*(.76 if ty <= h/2 else .24))
                lines.append(f"Dialogue: 0,{_time(begin)},{_time(end)},Default,,0,0,0,,"
                             + rf"{{\pos({x},{row_y})}}" + " ".join(parts))
    return "\n".join(lines) + "\n"
