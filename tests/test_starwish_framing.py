from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def framing(monkeypatch):
    agent = Path(__file__).resolve().parents[1] / "starwish" / "opensource-clipping"
    monkeypatch.syspath_prepend(str(agent))
    import framing

    return framing


def test_opt_in_requires_portrait_and_boolean(framing):
    for value in (0, 1, "false", None):
        with pytest.raises(ValueError, match="boolean"):
            framing.validate_face_tracking(value, "9:16")
    assert framing.validate_face_tracking(False, "16:9") is False
    with pytest.raises(ValueError, match="9:16"):
        framing.validate_face_tracking(True, "16:9")


def test_camera_ignores_jitter_and_returns_after_occlusion(framing):
    assert not framing.smooth_positions([None] * 8, 0.3)
    path = framing.smooth_positions([0.2, 0.21, 0.8] + [None] * 6, 0.3)
    assert path[0] == path[1] and 0.2 < path[2] < 0.5
    assert path[3:7] == [path[2]] * 4
    assert path[6] < path[7] < path[8] < 0.5
    assert framing.position_at(path, 0.375) == pytest.approx((path[1] + path[2]) / 2)
    assert framing.smooth_positions([0, 1], 0.4)[0] == 0.2


def test_face_in_right_window_maps_back_to_source_coordinates(framing):
    np = pytest.importorskip("numpy")
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    rgb[:, 100:, :] = 255

    def detect(image):
        if image.shape[1] == 100 and image[0, 0, 0] == 255:
            return [SimpleNamespace(origin_x=40, width=20, height=20)]
        return []

    assert framing._face_center(rgb, detect) == 0.75
    assert framing._face_center(rgb, lambda image: []) is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_crop_moves_in_output_pixels_and_resets_at_hook_cut(framing, tmp_path):
    # A grayscale horizontal ramp makes the center of each crop measurable.
    path = [0.25, 0.5, 0.75, 0.75, 0.75]
    framing.write_crop_commands(path, tmp_path / "framing.txt", 1, {"start": 0.5, "end": 0.75}, 0.25)
    pixels = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "nullsrc=s=256x64:r=8,format=gray,geq=lum=X",
        "-vf", "sendcmd=f=framing.txt,crop@follow=w=32:h=64:x=0", "-frames:v", "10",
        "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ], cwd=tmp_path)
    centers = [pixels[i * 32 * 64 + 16] for i in range(10)]
    assert centers == pytest.approx([192, 192, 64, 96, 128, 160, 192, 192, 192, 192], abs=1)
