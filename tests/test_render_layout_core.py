"""Studio and Starwish must agree on clip dimensions and subtitle geometry."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from clipping import render_layout_core as layout


ROOT = Path(__file__).resolve().parents[1]
SIZES = {
    "9:16": [(360, 640), (480, 854), (720, 1280), (1080, 1920)],
    "16:9": [(640, 360), (854, 480), (1280, 720), (1920, 1080)],
    "1:1": [(360, 360), (480, 480), (720, 720), (1080, 1080)],
    "3:4": [(360, 480), (480, 640), (720, 960), (1080, 1440)],
    "4:5": [(360, 450), (480, 600), (720, 900), (1080, 1350)],
}


@pytest.fixture
def timing(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "extension/agent/starwish/opensource-clipping"))
    import caption_timing

    return caption_timing


@pytest.fixture(scope="module")
def studio():
    for module in ("mediapipe.tasks.python.vision", "cv2", "PIL", "requests", "yt_dlp"):
        pytest.importorskip(module)
    return runpy.run_path(str(ROOT / "clipping/studio/subtitles.py"))


@pytest.mark.parametrize("ratio", SIZES)
def test_all_standard_sizes_are_even_and_match_the_requested_ratio(timing, ratio):
    assert set(timing.ASPECT_RATIOS) == set(layout.ASPECT_RATIOS) == set(SIZES)
    assert timing.render_dimensions(ratio) == SIZES[ratio][-1]
    for edge, expected in zip((360, 480, 720, 1080), SIZES[ratio]):
        assert layout.dimensions(ratio, edge) == timing.render_dimensions(ratio, edge) == expected
        assert all(side % 2 == 0 for side in expected)


@pytest.mark.parametrize("ratio", SIZES)
def test_studio_dimensions_and_ass_metrics_match_agent(studio, timing, ratio, tmp_path):
    from clipping import config

    cfg = SimpleNamespace(
        use_advanced_text=False, use_karaoke_effect=True, gaya_font_aktif="HORMOZI",
        daftar_font=config.DAFTAR_FONT, font_dir=str(tmp_path), warna_kata_khusus="&H00FFFF&",
        ass_font_916=config.ASS_FONT_916, ass_margin_916=config.ASS_MARGIN_916,
        ass_align_916=config.ASS_ALIGN_916, scale_kata_khusus_916=config.SCALE_KATA_KHUSUS_916,
        ass_font_169=config.ASS_FONT_169, ass_margin_169=config.ASS_MARGIN_169,
        ass_align_169=config.ASS_ALIGN_169, scale_kata_khusus_169=config.SCALE_KATA_KHUSUS_169,
    )
    assert studio["_is_vertical_ratio"](ratio) == (ratio != "16:9")
    for edge, expected in zip((360, 480, 720, 1080), SIZES[ratio]):
        cfg.render_output_height = str(edge)
        assert studio["_get_render_dims"](cfg, ratio) == expected

    # Starwish uses a 720px reference canvas, whatever the final MP4 size.
    cfg.render_output_height = 720
    path = tmp_path / "studio.ass"
    studio["buat_file_ass"]([], 0, 1, path, ratio, cfg)
    ass = path.read_text(encoding="utf-8")
    style = next(line.split(",") for line in ass.splitlines() if line.startswith("Style: Default,"))
    agent = timing._caption_layout("HORMOZI", ratio)
    assert f"PlayResX: {agent['width']}\nPlayResY: {agent['height']}\n" in ass
    assert (style[1], int(style[2])) == (agent["font"], agent["size"])
    assert list(map(int, style[-5:-1])) == [agent["align"], agent["margin_lr"], agent["margin_lr"], agent["margin_v"]]


def test_rounding_when_exactly_between_two_even_sizes():
    assert layout.dimensions("4:5", 500) == (500, 624)
    assert layout.dimensions("4:5", 500, ties_up=True) == (500, 626)


def test_legacy_studio_split_and_classic_agent_defaults(studio, timing, tmp_path):
    font = {"nama": "Test", "file": "test.ttf"}
    cfg = SimpleNamespace(
        render_output_height="bad", use_advanced_text=False, use_karaoke_effect=False,
        gaya_font_aktif="test", daftar_font={"test": {"utama": font, "khusus": font}},
        font_dir=str(tmp_path), warna_kata_khusus="&H00FFFF&", scale_kata_khusus_169=160,
        ass_font_169=73,
    )
    assert studio["_get_render_dims"](cfg, "split") == (1920, 1080)
    path = tmp_path / "split.ass"
    studio["buat_file_ass"]([], 0, 1, path, "split", cfg)
    style = next(line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("Style:"))
    assert style.startswith("Style: Default,Test,73,") and style.endswith(",5,40,40,0,1")
    with pytest.raises(ValueError, match="ratio"):
        timing.render_dimensions("split")
    classic = timing._caption_layout("CLASSIC", "9:16")
    assert (classic["size"], classic["margin_v"], classic["margin_lr"]) == (45, 104, 42)


def test_emphasis_scales_keep_regular_text_and_intermediate_rounding():
    assert layout.emphasis_scales(210) == (100, 110, 155, 210)
    assert layout.emphasis_scales(201) == (100, 110, 150, 201)
