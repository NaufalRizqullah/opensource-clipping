"""Offline checks for the common cover plan and both rendering backends."""

import os
from pathlib import Path
import runpy
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from clipping import thumbnail_core as covers


ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "extension/agent/starwish/opensource-clipping"
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                                 reason="FFmpeg and ffprobe required")


def test_frame_is_on_the_kept_timeline():
    assert covers.pick_frame([1]) == (0, 0)
    assert covers.pick_frame([15]) == (0, 7)
    assert covers.pick_frame([30, 30]) == (1, 0)
    assert covers.pick_frame([60, 20, 400]) == (2, 70)
    assert covers.pick_frame([480], fps=24) == (0, 120)
    assert covers.pick_frame([480], titled=False) == (0, 0)
    for counts in ([], [0], [-1, 2], [True], [1.5]):
        with pytest.raises(ValueError):
            covers.pick_frame(counts)
    with pytest.raises(ValueError):
        covers.pick_frame([1], fps=float("nan"))


@pytest.fixture
def face():
    pytest.importorskip("PIL.ImageFont")
    for path in ("DejaVuSans.ttf", Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/arial.ttf",
                 Path(os.environ.get("OSC_FONT_DIR", ".")) / "montserrat-black.ttf"):
        try:
            return covers.load_face(path)
        except OSError:
            pass
    pytest.skip("No local TrueType font")


@pytest.mark.parametrize("size", [(720, 1280), (1280, 720), (720, 720)])
def test_title_fits_actual_glyph_width_and_height(face, size):
    width, height = size
    narrow = covers.title_layout("i" * 20, width, height, face)
    wide = covers.title_layout("W" * 20, width, height, face)
    assert len(narrow.lines) < len(wide.lines)
    for text in ("Crisis Request for Help", "W" * 160, ("WIDE words " * 14).strip()):
        plan = covers.title_layout(text, width, height, face)
        assert "".join(plan.lines).replace(" ", "") == text.replace(" ", "")
        assert len(plan.lines) * plan.size + 2 * plan.outline <= height * .75
        for line in plan.lines:
            left, _, right, _ = face.getbbox(line)
            assert (right - left) * plan.size / sum(face.getmetrics()) <= width - 2 * (plan.margin + plan.outline)


@pytest.mark.parametrize("style,family,bold", [
    ("CLASSIC", "DejaVu Sans", False), ("DEFAULT", "Montserrat Medium", False),
    ("HORMOZI", "Anton", False), ("CINEMATIC", "Bebas Neue", False), ("STORYTELLER", "Lora", True),
])
def test_agent_uses_preset_and_core_line_breaks(style, family, bold, face, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(AGENT))
    import caption_timing
    import kinetic

    def font(name, *, bold):
        assert (name, bold) == expected
        return face

    expected = family, bold
    monkeypatch.setattr(kinetic, "workspace_font", font)
    path = tmp_path / "cover.ass"
    title = r"Crisis Request for Help {\pos(0,0)}\N"
    caption_timing.write_thumbnail_title(path, title, style)
    ass = path.read_text(encoding="utf-8")
    plan = covers.title_layout(caption_timing._ass_text(title), 720, 1280, face)
    assert f"Style: Default,{family},{plan.size}," in ass
    assert ass.rstrip().endswith(r"\N".join(plan.lines))
    assert r"\pos" not in ass


def color_video(path, rate, duration, switch=0):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    f"color=red:s=320x180:r={rate}:d={duration}",
                    "-vf", f"drawbox=color=blue:t=fill:enable='eq(n,{switch})'",
                    "-c:v", "mpeg4", str(path)], check=True, timeout=15)


def check_blue_cover(path, size):
    from PIL import Image

    with Image.open(path) as image:
        assert image.size == size
        red, green, blue = image.getpixel((4, 4))
        assert red < 20 and green < 20 and 95 < blue < 155
        # A white title must be visible and centered, without clipped edges.
        box = image.convert("L").point(lambda x: 255 if x > 200 else 0).getbbox()
        assert box is not None
        left, top, right, bottom = box
        assert left > .04 * image.width and right < .96 * image.width
        assert abs(left + right - image.width) < .08 * image.width
        assert abs(top + bottom - image.height) < .12 * image.height


@needs_ffmpeg
def test_studio_short_video_uses_local_font_and_midpoint(face, tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    create = runpy.run_path(str(ROOT / "clipping/studio/thumbnail.py"))["buat_thumbnail"]
    monkeypatch.setattr("urllib.request.urlretrieve", lambda *_: pytest.fail("unexpected font download"))
    source = tmp_path / "source.mp4"
    color_video(source, 30, 2, switch=30)
    local = tmp_path / "fonts"
    local.mkdir()
    shutil.copyfile(face.path, local / "chosen.ttf")
    cfg = SimpleNamespace(file_font_thumbnail=str(tmp_path / "chosen.ttf"), font_dir=str(local))
    output = tmp_path / "cover.jpg"
    create(source, output, "Crisis Request for Help", cfg)
    check_blue_cover(output, (320, 180))


@needs_ffmpeg
@pytest.mark.parametrize("rate,duration", [(1, 1), (5, .6), (30, 6)])
def test_starwish_seeks_after_trim_or_at_last_source_frame(rate, duration, tmp_path, monkeypatch):
    pytest.importorskip("PIL.Image")
    monkeypatch.syspath_prepend(str(AGENT))
    import render

    options = {}
    switch = 1 if rate == 5 else 0
    if rate == 30:
        # Removing seconds 1–3 moves the midpoint of the remaining 4s to
        # source second 4. The hook must not change that choice.
        options = dict(cuts=[(30, 90)], hook={"start": 0, "end": 1})
        switch = 120
    source = tmp_path / "source.mp4"
    color_video(source, rate, duration, switch)
    result = render.render_interval(source, tmp_path, 192, 192 + duration, source_offset=192,
                                    ratio="16:9", render_height=360, thumbnail_title="Crisis Request for Help",
                                    font_style="HORMOZI", **options)
    check_blue_cover(tmp_path / result["thumbnail"], (640, 360))
