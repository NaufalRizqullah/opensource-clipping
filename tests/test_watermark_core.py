"""Cross-check watermark placement and alpha in Studio and Starwish."""

from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from clipping import watermark_core as marks


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "extension/agent/starwish/opensource-clipping"))
    import watermark

    return watermark


@pytest.fixture(scope="module")
def studio():
    for name in ("cv2", "PIL", "numpy"):
        pytest.importorskip(name)
    return runpy.run_path(str(ROOT / "clipping/studio/watermark.py"))


@pytest.mark.parametrize("position,x,y,expr", [
    ("top-left",       7,   7,   "x=7:y=7"),
    ("top-center",     160, 7,   "x=(w-tw)/2:y=7"),
    ("top-right",      314, 7,   "x=w-tw-7:y=7"),
    ("center-left",    7,   310, "x=7:y=(h-th)/2"),
    ("center",         160, 310, "x=(w-tw)/2:y=(h-th)/2"),
    ("center-right",   314, 310, "x=w-tw-7:y=(h-th)/2"),
    ("bottom-left",    7,   614, "x=7:y=h-th-7"),
    ("bottom-center",  160, 614, "x=(w-tw)/2:y=h-th-7"),
    ("bottom-right",   314, 614, "x=w-tw-7:y=h-th-7"),
])
def test_nine_anchors_for_images_and_text(agent, tmp_path, position, x, y, expr):
    assert marks.coordinates(position, 7, (360, 640), (39, 19)) == (x, y)
    mark = agent.normalize_watermark({"text": "100% OSC", "position": position, "padding": 7})
    assert agent.drawtext_filter(mark, tmp_path, 360, 640).endswith(expr)


def test_preserve_studio_and_starwish_defaults(agent, studio, tmp_path):
    renderer = studio["TextWatermarkRenderer"](SimpleNamespace(watermark_text="OSC"))
    assert tuple(studio["VALID_POSITIONS"]) == agent.POSITIONS == marks.POSITIONS
    assert renderer._calculate_position(360, 640, 40, 20) == (320, 310)
    assert renderer.opacity == .7
    assert renderer._compute_font_size(360) == 16
    mark = agent.normalize_watermark({"text": "OSC"})
    vf = agent.drawtext_filter(mark, tmp_path, 640, 360)
    assert "fontsize=11:" in vf and "white@0.7:" in vf and vf.endswith("x=w-tw-7:y=7")


@pytest.mark.parametrize("opacity", [1, 40, 70, 100])
def test_cached_logo_preserves_source_and_partial_alpha(agent, studio, tmp_path, opacity):
    from PIL import Image
    import numpy as np

    source = Image.new("RGBA", (30, 10), (255, 0, 0, 128))
    source.putpixel((0, 0), (255, 0, 0, 0))
    source.putpixel((1, 0), (255, 0, 0, 255))
    source.save(tmp_path / "logo.png")
    settings = agent.normalize_watermark(dict(image="logo.png", padding=4, opacity=opacity, scale=10))
    _, graph = agent.image_overlay(settings, source, tmp_path, 160, 100, 1)
    assert "overlay=x=126:y=4:" in graph
    with Image.open(tmp_path / "watermark.png") as overlay:
        alpha = np.asarray(overlay.getchannel("A"))
    assert alpha[0, :3].tolist() == [0, int(255 * (opacity / 100)), int(128 * (opacity / 100))]
    assert source.getpixel((2, 0))[3] == 128

    renderer = studio["ImageWatermarkRenderer"](SimpleNamespace(
        watermark_image=str(tmp_path / "logo.png"), watermark_position="top-right",
        watermark_scale=10, watermark_opacity=opacity, watermark_padding=4,
    ))
    # Reusing the prepared overlay must never apply opacity a second time.
    for _ in range(2):
        black = np.zeros((100, 160, 3), dtype=np.uint8)
        assert renderer.render(black) is black
        np.testing.assert_array_equal(black[4:14, 126:156, 2], alpha)
        assert black.sum() == alpha.sum()
    assert len(renderer._overlay_cache) == 1


def test_bounded_logo_fits_before_resize_and_studio_retains_crop(agent, studio, tmp_path):
    from PIL import Image
    import numpy as np

    logo = Image.new("RGBA", (400, 20), "red")
    logo.save(tmp_path / "wide.png")
    settings = agent.normalize_watermark({"image": "wide.png", "padding": 20, "scale": 100})
    _, graph = agent.image_overlay(settings, logo, tmp_path, 360, 640, 1)
    with Image.open(tmp_path / "watermark.png") as overlay:
        assert overlay.size == (320, 16)
    assert "overlay=x=20:y=20:" in graph
    renderer = studio["ImageWatermarkRenderer"](SimpleNamespace(
        watermark_image=str(tmp_path / "wide.png"), watermark_padding=20,
        watermark_scale=20, watermark_position="top-right", watermark_opacity=100,
    ))
    result = renderer.render(np.zeros((100, 160, 3), dtype=np.uint8))
    assert np.all(result[20:40, :, 2] == 255)
    assert not result[:20].any() and not result[40:].any()


def test_studio_text_cached_by_resolution(studio):
    import numpy as np

    renderer = studio["TextWatermarkRenderer"](SimpleNamespace(
        watermark_text="OSC", watermark_opacity=40, watermark_position="bottom-left",
    ))
    for width, height in [(360, 640), (640, 360), (360, 640)]:
        first = renderer.render(np.zeros((height, width, 3), dtype=np.uint8))
        second = renderer.render(np.zeros_like(first))
        np.testing.assert_array_equal(first, second)
        assert 0 < first.max() <= 102
        assert not first[:height // 2].any()
    assert len(renderer._overlay_cache) == 2
