"""PNG attachments, alpha and input ordering for the Starwish renderer."""

from pathlib import Path
import shutil
import subprocess

import pytest
from PIL import Image


AGENT = Path(__file__).resolve().parents[1] / "starwish" / "opensource-clipping"


@pytest.fixture(autouse=True)
def agent(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))


@pytest.mark.parametrize("mark", [
    {"image": "../logo.png"}, {"image": r"C:\logo.png"}, {"image": "logo.jpg"},
    {"image": "logo.png", "text": "conflict"}, {"text": "hello", "scale": 12},
    {"image": "logo.png", "scale": True}, {"image": "logo.png", "scale": 101},
    {"image": "logo.png", "scale": 0}, {"image": "logo.png", "opacity": -1},
    {"image": "logo.png", "font_size": 0}, {"image": "logo.png", "padding": 540},
])
def test_bad_watermark_rejected_before_download(mark):
    import harness

    with pytest.raises(ValueError, match="watermark"):
        harness.requested_video({"youtube_url": "https://youtu.be/D5MnF6tq8ao", "watermark": mark})


@pytest.mark.parametrize("problem", ["missing", "duplicate", "invalid", "jpeg", "empty", "animated"])
def test_only_one_valid_named_static_png_is_accepted(tmp_path, problem):
    from watermark import take_logo

    path = tmp_path / "logo.png"
    files = [path]
    if problem == "duplicate":
        (tmp_path / "other").mkdir()
        files.append(tmp_path / "other" / path.name)
        for f in files:
            Image.new("RGB", (4, 4)).save(f)
    elif problem == "invalid":
        path.write_bytes(b"invalid")
    elif problem == "jpeg":
        Image.new("RGB", (4, 4)).save(path, "JPEG")
    elif problem == "empty":
        Image.new("RGBA", (4, 4)).save(path)
    elif problem == "animated":
        Image.new("RGB", (4, 4)).save(path, save_all=True, append_images=[Image.new("RGB", (4, 4), "red")])
    with pytest.raises(ValueError, match="watermark.image"):
        take_logo(files, tmp_path, path.name)


@pytest.mark.parametrize("options,anchor", [
    ({}, "x=281:y=7"), ({"padding": 0}, "x=288:y=0"), ({"padding": 48}, "x=240:y=48"),
    ({"padding": 48, "position": "bottom-left"}, "x=48:y=240"),
    ({"padding": 48, "position": "center"}, "x=144:y=144"),
])
def test_logo_padding_in_output_pixels(tmp_path, options, anchor):
    pytest.importorskip("cv2")
    from watermark import image_overlay, normalize_watermark

    logo = Image.new("RGBA", (72, 72), "red")
    mark = normalize_watermark({"image": "logo.png", "scale": 20, **options}, short_edge=360)
    _, graph = image_overlay(mark, logo, tmp_path, 360, 360, 1)
    assert f"overlay={anchor}:" in graph


@pytest.mark.parametrize("youtube", [True, False])
def test_logo_is_separate_from_source_and_broll(tmp_path, monkeypatch, youtube):
    import workspace_job

    root = tmp_path / "input"
    root.mkdir()
    Image.new("RGBA", (24, 16), "red").save(root / "My Logo.PNG")
    (root / "insert.mp4").touch()
    source = (tmp_path if youtube else root) / "source.mp4"
    source.touch()
    monkeypatch.setattr(workspace_job, "tool_media", lambda video_id, stage: source)
    monkeypatch.setattr(workspace_job, "prepare_transcript", lambda *args: ([], None, "none"))
    calls = []

    def capture(path, stage, start, end, **kwargs):
        assert path == source and kwargs["broll_file"].name == "insert.mp4"
        assert kwargs["watermark"] == {"image": "My Logo.PNG", "position": "top-right", "opacity": 70, "scale": 15}
        calls.append(kwargs["watermark_image"])
        return {}

    monkeypatch.setattr(workspace_job, "render_interval", capture)
    workspace_job.process(root, tmp_path / "out", "D5MnF6tq8ao" if youtube else None,
                          ranges=[{"start": 0, "end": 5}, {"start": 5, "end": 10}],
                          watermark={"image": "My Logo.PNG"}, broll={"file": "insert.mp4"})
    assert len(calls) == 2 and calls[0] is calls[1] and calls[0].mode == "RGBA"


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_png_overlay_retains_alpha_and_does_not_end_video_or_brand_thumbnail(tmp_path):
    pytest.importorskip("cv2")
    from render import render_interval

    source = tmp_path / "black.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=360x360:r=30",
                    "-t", "2", "-c:v", "mpeg4", str(source)], check=True)
    logo = Image.new("RGBA", (72, 72), (255, 255, 255, 0))
    logo.paste((255, 255, 255, 128), (24, 0, 48, 72))
    logo.paste((255, 255, 255, 255), (48, 0, 72, 72))
    record = render_interval(source, tmp_path, 0, 1, ratio="1:1", render_height=360, watermark_image=logo,
                             watermark={"image": "logo.png", "scale": 20, "opacity": 50})

    def pixels(name):
        return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / name),
                                        "-pix_fmt", "gray", "-f", "rawvideo", "-"])

    video = pixels(record["video"])
    assert len(video) == 30 * 360 * 360
    for frame in (0, 29):
        row = frame * 360 * 360 + 40 * 360
        for x, expected in ((10, 0), (292, 0), (316, 64), (340, 127)):
            assert abs(video[row + x] - expected) < 6
    assert max(pixels(record["thumbnail"])) < 6
