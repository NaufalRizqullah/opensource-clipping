"""Advanced Typography shares styling while keeping the two ASS event clocks."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from clipping import config, render_layout_core, typography_core as core


FACES = config.DAFTAR_FONT["HORMOZI"]
SCALES = render_layout_core.emphasis_scales(210)
POP = dict(kata_utama="rsud", style="khusus", scale_level=2, animasi="bounce_pop")
RISE = dict(kata_utama="buka", style="utama", scale_level=1, animasi="stagger_up")


@pytest.mark.parametrize("item,font,scale,animation", [
    (None, "Montserrat", 100, None),
    (RISE, "Montserrat", 110, "stagger_up"),
    (POP, "Anton", 155, "bounce_pop"),
    (dict(POP, scale_level=3), "Anton", 210, "bounce_pop"),
    (dict(POP, animasi=None), "Anton", 155, None),
    ({"kata_utama": "legacy"}, "Anton", 155, "bounce_pop"),
])
def test_plan_selects_only_preset_faces_and_emphasis(item, font, scale, animation):
    style = core.emphasis(item, FACES, SCALES)
    assert style.is_keyword == bool(item)
    assert style.font_tag() == rf"\fn{font}\b0"
    assert (style.scale, style.animation) == (scale, animation)


def test_wrap_accounts_for_peak_width_and_drops_only_the_initial_gap():
    style = core.emphasis(POP, FACES, SCALES)
    boxes = [core.WordBox(i, "X", style, w, h, 10) for i, (w, h) in enumerate([(40, 20), (50, 30), (8, 9)])]
    first, second = core.wrap_words(boxes, 100)
    assert first == ([(boxes[0], 0), (boxes[1], 50)], 100, 30)
    assert second == ([(boxes[2], 0)], 8, 9)
    assert list(core.wrap_words([], 100)) == []


def test_bounce_uses_line_delay_or_the_remaining_time_of_a_short_word():
    pop = core.emphasis(POP, FACES, SCALES)
    pos, delayed = core.plain_tags(pop, 22, 34, rise=30, delay_ms=250)
    assert pos == r"\pos(22,34)"
    assert r"\t(250,250,\alpha&H00&)" in delayed
    assert r"\t(250,330," in delayed and delayed.endswith(r"\t(330,400,\fscx155\fscy155)")
    _, short = core.plain_tags(pop, 22, 34, rise=18, available_ms=30)
    assert r"\alpha" not in short
    assert r"\t(0,16," in short and short.endswith(r"\t(16,30,\fscx155\fscy155)")
    assert core.plain_tags(pop, 22, 34, rise=18, available_ms=1)[1] == core.scale_tag(155)


def test_zero_length_karaoke_window_does_not_highlight():
    segments = list(core.karaoke_spans(1, 3, (2, 2)))
    assert segments == [(1, 2, "FFFFFF"), (2, 3, "FFFFFF")]
    assert list(core.karaoke_spans(1, 3, (1, 3))) == [(1, 3, "00FFFF")]


@pytest.mark.parametrize("karaoke", [False, True])
def test_studio_advanced_split_tracks_the_line_and_keeps_word_timing(tmp_path, monkeypatch, karaoke):
    for name in ("mediapipe.tasks.python.vision", "cv2", "PIL", "requests", "yt_dlp"):
        pytest.importorskip(name)
    studio = runpy.run_path(str(Path(core.__file__).parent / "studio" / "subtitles.py"))
    for face in FACES.values():
        (tmp_path / face["file"]).write_bytes(b"x" * 1001)
    monkeypatch.setattr(studio["ImageFont"], "truetype", lambda *args: SimpleNamespace(getlength=lambda text: 40))
    cfg = SimpleNamespace(
        use_advanced_text=True, use_karaoke_effect=karaoke, gaya_font_aktif="HORMOZI", dev_mode=True,
        daftar_font=config.DAFTAR_FONT, font_dir=str(tmp_path), warna_kata_khusus="&H00BBFF&",
        scale_kata_khusus_169=200, ass_font_169=80, render_output_height=720,
    )
    segment = dict(start=10, end=12, words=[
        dict(start=10.25, end=10.75, word="RSUD,"), dict(start=10.5, end=11.25, word="buka!"),
    ])
    refs = []
    path = tmp_path / "advanced.ass"
    studio["buat_file_ass"]([segment], 10, 12, path, "split", cfg, typography_plan=[POP, RISE],
                            get_x_func=lambda t: refs.append(t) or 480, source_dim=(1920, 1080))
    first, second = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("Dialogue:")]
    assert refs == [10.25]
    assert first.startswith("Dialogue: 0,0:00:00.00,0:00:02.00,") and first.endswith("}RSUD,")
    assert r"\pos(294,399)\fnAnton\b0" in first and r"\fnMontserrat\b0" in second
    if karaoke:
        assert r"\t(250,250,\c&H00FFFF&)\t(500,500,\c&HFFFFFF&)" in first
        assert r"\move" not in second and r"\alpha" not in first
    else:
        assert r"\c&H00BBFF&" in first and r"\t(330,400,\fscx150\fscy150)" in first
        assert r"\move(345,429,345,399,500,650)" in second
