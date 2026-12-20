"""Executed with python -I from an empty directory using the installed wheel."""

import importlib.metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise AssertionError("External connections are forbidden in the wheel test")


sys.addaudithook(offline)
root = Path.cwd()
source_tree = Path(__file__).resolve().parents[1]
assert not root.is_relative_to(source_tree)
assert all(not Path(p).resolve().is_relative_to(source_tree) for p in sys.path)
assert all(importlib.util.find_spec(name) is None for name in (
    "extension", "web", "fastapi", "torch", "faster_whisper", "googleapiclient",
))
media = "--render" in sys.argv
sys.argv[:] = ["consumer", "--not-a-clipping-option"]
before = set(root.iterdir())
import clipping
from clipping import ClipRequest, ClippingEngine, ExecutionContext

assert before == set(root.iterdir())
assert Path(clipping.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert clipping.__version__ == importlib.metadata.version("opensource-clipping")
assert not {"clipping.config", "clipping.runner", "clipping.studio", "cv2"} & sys.modules.keys()
source = root / "input.mp4"
candidate = {"rank": 1, "start_time": 0.0, "end_time": 1.0, "title_indonesia": "Offline"}
if media:
    from clipping import config, engine, studio
    import cv2

    cv2.setNumThreads(1)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
        "testsrc2=size=320x180:rate=12:duration=1.5", "-f", "lavfi", "-i",
        "sine=frequency=440:duration=1.5", "-c:v", "libx264", "-threads", "1",
        "-c:a", "aac", str(source),
    ], check=True, timeout=30)
    # Keep the real media pipeline, including the dynamic Studio loader, crop,
    # FFmpeg encoding, muxing and thumbnail extraction. Avoid model/asset downloads.
    config._RUNTIME_DEFAULTS["render_height"] = "source"
    encoder = {"name": "libx264", "args": ["-c:v", "libx264", "-threads", "1", "-preset", "ultrafast"]}
    studio.detect_video_encoder = lambda *a, **kw: encoder
    hybrid = studio._core.render_hybrid
    hybrid.detect_video_encoder = studio.detect_video_encoder
    hybrid.get_face_detector = lambda cfg: SimpleNamespace(detect=lambda image: SimpleNamespace(detections=[]))
    studio._core.siapkan_font_tipografi = lambda cfg: None
    studio._core.buat_thumbnail = lambda path, dest, title, cfg, at: studio.buat_thumbnail(path, dest, "", cfg, at)
else:
    # Contract-only installation, without renderer dependencies.
    source.write_bytes(b"synthetic source")
    engine = clipping.engine = SimpleNamespace()
    sys.modules["cv2"] = SimpleNamespace(
        VideoCapture=lambda path: SimpleNamespace(get=lambda key: 180, release=lambda: None),
        CAP_PROP_FRAME_HEIGHT=4,
    )

    def render(rank, clip, ratio, glitch, segments, cfg, encoder, **kwargs):
        path = Path(cfg.outputs_dir) / "clip.mp4"
        path.write_bytes(b"synthetic clip")
        return {"rank": rank, "status": "success", "video_path": str(path), "video_exists": True}

    clipping.studio = SimpleNamespace(
        _get_render_dims=lambda *a, **kw: (320, 180),
        detect_video_encoder=lambda *a, **kw: None, proses_klip=render,
    )

engine.transcribe_video = Mock(return_value=("Offline", []))
engine.analyze_with_ai = Mock(return_value=[candidate])
request = ClipRequest(source=str(source), source_platform="local", max_clips=1, aspect_ratio="16:9",
                      subtitles=False, use_hook_glitch=False, use_broll=False, use_auto_bgm=False)
context = ExecutionContext(job_id="external", work_dir=root / "jobs", whisper_device="cpu",
                           environ={"GOOGLE_API_KEY": "synthetic"})
result = ClippingEngine().run(request, context=context)
engine.transcribe_video.assert_called_once()
engine.analyze_with_ai.assert_called_once()
assert result.status == "completed" and len(result.clips) == 1
assert result.core_version == clipping.__version__ and result.schema_version == 1
assert Path(result.manifest_path).is_file()
video = Path(result.clips[0].artifacts["video"])
assert video.is_relative_to(context.outputs_dir) and video.stat().st_size
if media:
    assert Path(result.clips[0].artifacts["thumbnail"]).stat().st_size
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(video)
    ], timeout=30))
    streams = {s["codec_type"]: s for s in info["streams"]}
    assert streams["audio"]["codec_name"] == "aac"
    assert streams["video"]["codec_name"] == "h264"
    assert (streams["video"]["width"], streams["video"]["height"]) == (320, 180)
    assert 0.8 <= float(info["format"]["duration"]) <= 1.3
    print("Verified H.264 + AAC", info["format"]["duration"], video.stat().st_size)
