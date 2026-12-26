"""Gaming Split geometry, public adapters and real MP4 output (no model downloads)."""

import json
import shutil
import subprocess

import pytest

from clipping import ClipError, ClipRequest, ExecutionContext, gaming_split, hook_core, service
from clipping.config import build_config, build_runtime_config
from clipping.gaming_split import Rect


SOURCE = (1920, 1080)
OUTPUT = (1080, 1920)
URL = "https://example.test/stream"
OPTIONS = dict(layout="gaming-split", facecam_roi="24:480:400:240", top_ratio=0.5, game_crop="3:4",
               auto_facecam_height=True)


def test_source_crop_then_cover_with_no_stretch():
    frame = Rect(0, 0, *SOURCE)
    assert frame.center_crop(1, 1) == (420, 0, 1080, 1080)
    assert frame.center_crop(3, 4) == (555, 0, 810, 1080)
    for ratio, expected in [("1:1", (454, 0, 1012, 1080)), ("3:4", (555, 108, 810, 864))]:
        plan = gaming_split.plan(SOURCE, OUTPUT, (24, 480, 400, 240), 0.4, ratio)
        assert plan.top == 768 and OUTPUT[1] - plan.top == 1152
        assert plan.camera == (55, 480, 338, 240)
        assert plan.game == expected


@pytest.mark.parametrize("camera, target", [
    (Rect(0, 460, 388, 242), Rect(0, 47, 1080, 674)),
    (Rect(1680, 10, 240, 240), Rect(156, 0, 768, 768)),
])
def test_auto_camera_fits_entire_overlay_without_changing_game(camera, target):
    auto = gaming_split.plan(SOURCE, OUTPUT, camera, 0.4, "1:1", fit_camera=True)
    manual = gaming_split.plan(SOURCE, OUTPUT, camera, 0.4, "1:1")
    assert auto.camera == camera
    assert auto.camera_target == target
    assert manual.camera_target == (0, 0, 1080, 768)
    assert auto.top == manual.top and auto.game == manual.game


@pytest.mark.parametrize("share, top, bottom, game", [
    (0.35, 672, 1248, Rect(492, 0, 935, 1080)),
    (0.40, 768, 1152, Rect(454, 0, 1012, 1080)),
    (0.50, 960, 960, Rect(420, 60, 1080, 960)),
])
def test_share_changes_panel_heights_and_keeps_full_auto_camera(share, top, bottom, game):
    camera = Rect(0, 461, 388, 241)
    plan = gaming_split.plan(SOURCE, OUTPUT, camera, share, "1:1", fit_camera=True)
    assert plan.top == top and OUTPUT[1] - top == bottom
    assert plan.game == game and plan.camera == camera
    if share == 0.35:
        # One pixel of rounding at 1080p should not trigger any blur.
        assert plan.camera_target == Rect(0, 0, OUTPUT[0], top)
    else:
        assert plan.camera_target.height == 671


@pytest.mark.parametrize("camera, top", [
    (Rect(0, 705, 440, 375), 920),
    (Rect(1299, 653, 621, 427), 742),
    (Rect(1600, 0, 320, 180), 608),
])
@pytest.mark.parametrize("detect", [True, False])
def test_auto_height_matches_full_camera_and_leaves_manual_setting_intact(camera, top, detect):
    auto = gaming_split.plan(SOURCE, OUTPUT, camera, 0.50, "1:1", fit_camera=detect, auto_height=True)
    assert auto.top == top
    assert auto.camera == camera
    assert auto.camera_target == (0, 0, OUTPUT[0], top)
    assert abs(top - OUTPUT[0] * camera.height / camera.width) <= 1
    assert auto.game == Rect(420, 0, 1080, 1080).center_crop(OUTPUT[0], OUTPUT[1] - top)
    manual = gaming_split.plan(SOURCE, OUTPUT, camera, 0.50, "1:1", fit_camera=detect)
    assert manual.top == 960


def test_impossible_height_uses_manual_split_or_standard_fallback():
    # A very tall selection would consume the entire canvas at full width.
    camera = Rect(0, 0, 100, 300)
    assert gaming_split.plan(SOURCE, OUTPUT, camera, 0.4, "3:4", auto_height=True).top == 768
    assert gaming_split.plan(SOURCE, OUTPUT, None, 0.4, "3:4", auto_height=True).top == 0


def test_edge_roi_and_fallback():
    plan = gaming_split.plan(SOURCE, (720, 1280), (1720, 980, 200, 100), 0.35, "3:4")
    assert plan.top == 448
    assert plan.camera.x + plan.camera.width <= 1920
    assert plan.camera.y + plan.camera.height == 1080
    with pytest.raises(ValueError, match="1920x1080"):
        gaming_split.plan(SOURCE, OUTPUT, (1721, 980, 200, 100), 0.4, "1:1")
    fallback = gaming_split.plan(SOURCE, OUTPUT, None, 0.4, "3:4")
    assert not fallback.top and fallback.camera is None
    assert fallback.game == Rect(0, 0, *SOURCE).center_crop(9, 16)


def test_facecam_survives_streamer_moving_inside_the_overlay():
    # A streamer leans around the webcam, so the same overlay can move by a
    # fair share of its own size between samples.
    frames = [[(0, 60 + dx, 110, 110)] for dx in (-70, 0, 60, -30, 40, 10)]
    roi = gaming_split.stable_facecam(frames, SOURCE)
    assert roi is not None
    assert gaming_split.stable_facecam(frames[:2] + [[]] * 4, SOURCE) is None


def test_facecam_requires_consensus_across_frames_and_rejects_competing_faces():
    npc = (815, 240, 230, 230)
    streamer = (1750, 944, 100, 100)
    frames = [[npc, (50 + dx, 340, 95, 96)] for dx in (-8, 5, 0, 3)]
    roi = gaming_split.stable_facecam(frames + [[npc]], SOURCE)
    assert roi.x == 0 and roi.y < 340 and roi.width > 190
    assert gaming_split.stable_facecam([[npc]] * 5, SOURCE) is None
    assert gaming_split.stable_facecam([[]] * 6, SOURCE) is None
    assert gaming_split.stable_facecam([frames[0] * 10, [], [], [], []], SOURCE) is None
    assert gaming_split.stable_facecam([f + [streamer] for f in frames], SOURCE) is None
    assert gaming_split.stable_facecam(frames[:2] + [[streamer], [streamer]], SOURCE) is None


@pytest.mark.parametrize("extra", [
    ["--facecam-roi", "a:b:c:d"], ["--facecam-roi", "1:2:0:50"],
    ["--facecam-roi", "-1:2:100:50"], ["--ratio", "3:4"], ["--game-crop", "16:9"],
    ["--top-ratio", "1"], ["--top-ratio", "nan"], ["--split-screen"], ["--camera-switch"],
    ["--dynamic-split"], ["--dev-mode", "--dev-mode-with-output"],
    ["--dev-mode-with-output", "--dev-mode-with-output-merge"],
])
def test_cli_invalid_combinations(extra):
    with pytest.raises(SystemExit):
        build_config(["--url", URL, "--layout", "gaming-split", *extra])


@pytest.mark.parametrize("flag", ["--dev-mode", "--dev-mode-with-output", "--dev-mode-with-output-merge"])
def test_gaming_debug_flag_survives_cli_job_setup(flag, tmp_path, monkeypatch):
    from main import _job_inputs

    monkeypatch.chdir(tmp_path)
    cfg = build_config(["--url", URL, "--layout", "gaming-split", "--auto-facecam-height", flag])
    request, context = _job_inputs(cfg, URL, "preview")
    runtime = service._configure(request, context)
    assert runtime.auto_facecam_height and runtime.layout == "gaming-split"
    assert getattr(runtime, flag[2:].replace("-", "_"))


def test_gaming_defaults_across_interfaces(tmp_path, monkeypatch):
    from web.api import config_adapter
    from web.api.models import JobCreateRequest
    from web.api.managed.app import JobInput

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_adapter, "PROJECT_ROOT", tmp_path)
    for options in (
        build_config(["--url", URL, "--layout", "gaming-split"]),
        ClipRequest(source=URL, layout="gaming-split"),
        JobCreateRequest(url=URL, layout="gaming-split"),
        JobInput(url=URL, layout="gaming-split"),
        config_adapter.build_job_inputs(dict(url=URL, layout="gaming-split"), "web")[0],
    ):
        assert (options.top_ratio, options.game_crop) == (0.35, "1:1")
        assert options.auto_facecam_height is False
    assert ClipRequest.from_dict(dict(source=URL, layout="standard", top_ratio=0.4)).layout == "standard"


def test_layout_options_survive_every_adapter(tmp_path, monkeypatch):
    from main import _job_inputs
    from web.api import config_adapter
    from web.api.models import JobCreateRequest
    from web.api.managed.app import JobInput

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_adapter, "PROJECT_ROOT", tmp_path)
    cfg = build_config(["--url", URL, "--layout", "gaming-split", "--facecam-roi", "24:480:400:240",
                        "--top-ratio", "0.5", "--game-crop", "3:4", "--auto-facecam-height"])
    data = JobCreateRequest(url=URL, **OPTIONS).model_dump(mode="json")
    managed = JobInput(url=URL, **OPTIONS).model_dump(exclude={"url", "upload_id"})
    for request, ctx in [
        _job_inputs(cfg, URL, "cli"),
        config_adapter.build_job_inputs(data, "web"),
        (ClipRequest(source=URL, **managed), ExecutionContext(job_id="managed", work_dir=tmp_path)),
    ]:
        assert ClipRequest.from_dict(request.to_dict()) == request
        runtime = service._configure(request, ctx)
        assert {name: getattr(runtime, name) for name in OPTIONS} == OPTIONS
        assert not runtime.use_split_screen and not runtime.use_camera_switch

    assert build_config(["--url", URL, "--split-screen"]).layout == "standard"
    with pytest.raises(ValueError):
        JobCreateRequest(url=URL, use_split_screen=True, **OPTIONS)
    with pytest.raises(ValueError):
        JobInput(url=URL, aspect_ratio="4:5", **OPTIONS)
    with pytest.raises(ClipError):
        ClipRequest(source=URL, top_ratio=True, layout="gaming-split")
    with pytest.raises(ClipError):
        ClipRequest(source=URL, auto_facecam_height=True)
    with pytest.raises(ClipError):
        ClipRequest(source=URL, layout="gaming-split", auto_facecam_height="yes")
    with pytest.raises(SystemExit):
        build_config(["--url", URL, "--auto-facecam-height"])


def test_invalid_manual_area_fails_before_transcription(pipeline, monkeypatch):
    import cv2
    from clipping import ClippingEngine

    monkeypatch.setattr(cv2, "CAP_PROP_FRAME_WIDTH", 3, raising=False)
    request = ClipRequest(source=URL, layout="gaming-split", facecam_roi="920:0:400:240")
    ctx = ExecutionContext(job_id="badroi", work_dir=pipeline.root, validate_config=False)
    with pytest.raises(ClipError, match="1080x1080") as error:
        ClippingEngine().run(request, context=ctx)
    assert error.value.code == "INVALID_REQUEST"
    assert not pipeline.calls.transcribe and not pipeline.calls.analyze


@pytest.fixture
def studio():
    for module in ("mediapipe.tasks.python.vision", "cv2", "PIL", "requests", "yt_dlp"):
        pytest.importorskip(module)
    from clipping import studio
    return studio._core


def test_visible_overlay_border_refines_a_face_estimate(studio):
    import numpy as np
    frames = []
    for color in (80, 140, 200):
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        frame[240:375, 12:212] = color
        frames.append(frame)
    estimate = Rect(62, 277, 173, 119)
    assert studio.face_detection.refine_facecam(estimate, frames) == (12, 240, 200, 135)


@pytest.mark.parametrize("right", [False, True])
def test_flush_webcam_ignores_partial_interior_line_and_finds_soft_outer_edge(studio, right):
    import numpy as np

    frames = []
    for color in (60, 66, 63):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[110:230, :199] = color
        frame[110:230, 199] = 2 * color // 3
        frame[110:230, 200] = color // 3
        frame[146:190, 45:48] = 255
        frames.append(frame[:, ::-1] if right else frame)
    offset = 440 if right else 0
    estimate = Rect(offset + 28, 125, 144, 99)
    assert studio.face_detection.refine_facecam(estimate, frames) == (offset, 110, 200, 120)


@pytest.mark.parametrize("right", [False, True])
def test_clamped_face_estimate_can_shrink_to_a_flush_corner(studio, right):
    import numpy as np

    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    x = 740 if right else 0
    frame[352:, x:x + 220] = 100
    estimate = Rect(701 if right else 0, 362, 259, 178)
    assert studio.face_detection.refine_facecam(estimate, [frame] * 3) == (x, 352, 220, 188)


def test_small_face_estimate_grows_to_a_large_flush_webcam(studio):
    import numpy as np

    frames = []
    for i in range(4):
        # The game changes between samples, the webcam rectangle does not.
        frame = np.full((540, 960, 3), 20 + 5 * i, dtype=np.uint8)
        frame[0:160, 0:200] = 200
        # A soft, moving shape has no hard border of its own.
        fade = np.hanning(80)[:, None, None] * np.hanning(100)[None, :, None]
        frame[40:120, 40:140] = (120 + 10 * i) * fade + 200 * (1 - fade)
        frames.append(frame)
    estimate = Rect(60, 60, 90, 60)
    roi = studio.face_detection.refine_facecam(estimate, frames)
    assert roi == (0, 0, 200, 160)


@pytest.mark.parametrize("right", [False, True])
def test_soft_horizontal_edge_near_face_beats_distant_hud(studio, right):
    import numpy as np

    frame = np.zeros((540, 960), dtype=np.uint8)
    frame[12:24, :220] = 230
    frame[352:, :220] = 5
    frame[353:, :220] = 11
    frame[365:, :220] = 45
    frame[365:, :219] = 11
    x = 740 if right else 0
    if right:
        frame = frame[:, ::-1].copy()
    roi = studio.face_detection.refine_facecam(Rect(x, 370, 220, 170), [frame] * 3)
    assert abs(roi.y - 352) <= 1 and roi.y + roi.height == 540


def test_nearly_full_frame_rectangle_is_not_a_webcam(studio):
    import numpy as np

    frames = []
    for i in range(3):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[:, 630:] = 120 + 10 * i  # one persistent edge near the right border
        frame[100:160, 100:160] = 200
        frames.append(frame)
    roi = studio.face_detection.refine_facecam(Rect(90, 90, 80, 80), frames)
    assert roi.width * roi.height <= studio.face_detection.MAX_PANEL_SHARE * 640 * 360


def test_weak_or_missing_edges_keep_face_estimate(studio):
    import numpy as np

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[110:230, :200] = 10
    estimate = Rect(28, 125, 144, 99)
    assert studio.face_detection.refine_facecam(estimate, [frame] * 3) == estimate


def test_auto_camera_preserves_all_four_corners_and_fills_padding(studio):
    import numpy as np

    camera = np.full((40, 100, 3), 100, dtype=np.uint8)
    camera[:4, :4], camera[:4, -4:] = 30, 60
    camera[-4:, :4], camera[-4:, -4:] = 150, 200
    panel = np.zeros((80, 100, 3), dtype=np.uint8)
    target = Rect(0, 20, 100, 40)
    studio.render_hybrid._draw_facecam(panel, camera, target, None)
    np.testing.assert_array_equal(target.pixels(panel), camera)
    assert panel[:20].all() and panel[-20:].all()


def test_facecam_detection_is_locked_for_every_highlight_of_a_video(studio, tmp_path):
    from types import SimpleNamespace

    cfg = SimpleNamespace(file_video_asli=str(tmp_path / "stream.mp4"))
    calls = []

    def locate(*args, **kwargs):
        calls.append(args)
        return (24, 480, 400, 240)

    assert studio._locked_facecam(cfg, SOURCE, 0, 10, None, locate=locate) == (24, 480, 400, 240)
    assert studio._locked_facecam(cfg, SOURCE, 20, 30, None, locate=locate) == (24, 480, 400, 240)
    assert len(calls) == 1
    # The dev preview keeps its own per-clip pass for the detection boxes.
    def moved(*args, debug_samples):
        debug_samples.append("current")
        return (100, 50, 200, 120)

    samples = []
    assert studio._locked_facecam(cfg, SOURCE, 40, 50, samples, locate=moved) == (24, 480, 400, 240)
    assert samples == ["current"]
    assert studio._locked_facecam(cfg, SOURCE, 60, 70, [], locate=lambda *a, **k: None) == (24, 480, 400, 240)


def test_failed_facecam_detection_is_retried_and_videos_do_not_share_a_lock(studio, tmp_path):
    from types import SimpleNamespace

    cfg = SimpleNamespace(file_video_asli=str(tmp_path / "stream.mp4"))
    results = [None, (0, 0, 388, 241)]

    def locate(*args, **kwargs):
        return results.pop(0)

    assert studio._locked_facecam(cfg, SOURCE, 0, 10, None, locate=locate) is None
    assert studio._locked_facecam(cfg, SOURCE, 20, 30, None, locate=locate) == (0, 0, 388, 241)
    other = SimpleNamespace(file_video_asli=str(tmp_path / "other.mp4"))
    assert studio._locked_facecam(other, SOURCE, 0, 10, None,
                                  locate=lambda *a, **k: (100, 50, 200, 120)) == (100, 50, 200, 120)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
@pytest.mark.parametrize("mode", [
    "manual", "auto-trim", "auto-height", "hook", "hook-v2", "fallback",
    "dev", "dev-fallback", "dev-dual", "dev-dual-trim", "dev-merge",
    "captions-trim-hook", "captions-fallback",
])
def test_real_mp4_has_two_crops_and_synchronized_audio(studio, tmp_path, monkeypatch, mode):
    import cv2

    captions = mode.startswith("captions-")
    fallback = mode in ("fallback", "dev-fallback", "captions-fallback")
    if captions and b" subtitles " not in subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"]):
        pytest.skip("FFmpeg with libass required")
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "stream.mp4"
    # The yellow stripe lies inside the square crop only. The corner webcam is red.
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=1920x1080:r=12:d=2",
        "-f", "lavfi", "-i", "sine=f=440:r=48000:d=2",
        "-vf", "drawbox=x=24:y=480:w=400:h=240:color=red:t=fill,"
        "drawbox=x=460:y=0:w=80:h=1080:color=yellow:t=fill",
        "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast", "-c:a", "aac", str(source)
    ], check=True, timeout=30)
    encoder = {"name": "CPU", "args": ["-c:v", "libx264", "-threads", "1", "-preset", "ultrafast"]}
    if captions:
        monkeypatch.setattr(studio, "siapkan_font_tipografi", lambda cfg: None)
    else:
        def unexpected_subtitles(*args, **kwargs):
            pytest.fail("--no-subs must skip font setup and subtitle generation")
        monkeypatch.setattr(studio, "siapkan_font_tipografi", unexpected_subtitles)
        monkeypatch.setattr(studio, "buat_file_ass", unexpected_subtitles)
    monkeypatch.setattr(studio, "buat_thumbnail", lambda *args: None)
    monkeypatch.setattr(studio, "siapkan_glitch_video", lambda *args, **kwargs: None)
    calls = []

    def locate(*args, debug_samples=None):
        calls.append(args)
        if debug_samples is not None:
            debug_samples.extend([(0.4, [(140, 525, 110, 110)]), (1.3, [])])
        return None if fallback else (24, 480, 400, 240)

    monkeypatch.setattr(studio.face_detection, "locate_facecam", locate)
    manual = mode in ("manual", "dev-merge")
    dual = mode in ("dev-dual", "dev-dual-trim")
    cfg = build_runtime_config(base_dir=str(tmp_path), url_list=[URL], reuse_source=source, options=dict(
        layout="gaming-split", facecam_roi="24:480:400:240" if manual else "auto",
        auto_facecam_height=captions or mode in ("auto-height", "fallback"),
        top_ratio=0.50 if captions else 0.35,
        game_crop="1:1" if manual else "3:4", render_height="1080" if manual else "360",
        no_bgm=True, no_broll=True, no_subs=not captions,
        no_hook=mode not in ("hook", "dev-dual", "captions-trim-hook"),
        dev_mode=mode in ("dev", "dev-fallback"), dev_mode_with_output=dual,
        dev_mode_with_output_merge=mode == "dev-merge",
    ))
    clip = dict(start_time=0.25, end_time=1.65)
    if mode in ("hook", "dev-dual", "captions-trim-hook"):
        clip.update(hook_start_time=0.25, hook_end_time=0.75)
    if mode in ("hook-v2", "dev-dual-trim"):
        cfg.hook_v2 = True
        clip["hook_v2"] = {"items": [dict(start_time=t, end_time=t+0.5) for t in (1.0, 0.25)]}
    if mode in ("auto-trim", "dev-dual-trim", "captions-trim-hook"):
        clip["keep_segments"] = [dict(start_time=0.25, end_time=0.75), dict(start_time=1.15, end_time=1.65)]
    word = dict(word="TEST", start=0.25, end=1.65)
    dialogue = [dict(start=0.25, end=1.65, words=[word])]
    result = studio.proses_klip(1, clip, "9:16", None, dialogue, cfg, encoder)
    assert result["status"] == "success", result.get("error")
    assert len(calls) == (0 if manual else 1)
    if mode == "auto-height":
        assert result["effective_top_ratio"] == 216 / 640
        assert result["top_ratio"] == cfg.top_ratio == 0.35
    if fallback:
        assert result["effective_top_ratio"] == 0
    video, audio = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_entries",
        "stream=width,height,codec_type,start_time,duration", result["video_path"]
    ]))["streams"]
    assert audio["codec_type"] == "audio"
    dims = OUTPUT if manual else (360, 640)
    if cfg.dev_mode:
        assert result["video_path"].endswith("_dev_mode_ready.mp4")
        dims = (1920, 1080)
    if cfg.dev_mode_with_output_merge:
        dims = (2648, 1220)
    assert (video["width"], video["height"]) == dims
    intro = 1 + 2 * hook_core.transition_frames(cfg.white_flash_duration) / hook_core.FPS
    expected = {"auto-trim": 1.0, "hook": 1.9, "hook-v2": 1.4 + intro,
                "dev-dual": 1.9, "dev-dual-trim": 1.0 + intro, "captions-trim-hook": 1.5}.get(mode, 1.4)
    assert float(video["duration"]) == pytest.approx(expected, abs=.001)
    ends = [float(s["start_time"]) + float(s["duration"]) for s in (video, audio)]
    assert abs(ends[0] - ends[1]) < 1 / 30
    if dual:
        preview, sound = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-of", "json", "-show_entries",
            "stream=width,height,codec_type,start_time,duration", result["dev_video_path"]
        ]))["streams"]
        assert (preview["width"], preview["height"]) == (1920, 1080)
        assert float(preview["duration"]) == pytest.approx(expected, abs=.001)
        assert sound["codec_type"] == "audio"
        assert float(sound["duration"]) == pytest.approx(float(audio["duration"]), abs=1/30)
        assert not list(tmp_path.rglob("*_dev.mp4"))
    capture = cv2.VideoCapture(result["video_path"])
    try:
        for t in (100, 800, 1200) if captions else (100, 800):
            capture.set(cv2.CAP_PROP_POS_MSEC, t)
            ok, frame = capture.read()
            assert ok
            if cfg.dev_mode:
                # The first sample has a yellow face box, the second one has no detection.
                b, g, r = frame[540, 195]
                assert bool(g > 155 and r > 180 and b < 115) == (t == 100)
                # The red source webcam stays bright only when the ROI was accepted.
                assert bool(frame[500, 128, 2] > 170) == (mode == "dev")
                continue
            if cfg.dev_mode_with_output_merge:
                assert frame[600, 168, 2] > 170
                frame = frame[100:1180, 2000:2608]
            h, w = frame.shape[:2]
            if captions:
                # Neither solid background has green. Check the actual glyphs
                # on the hook and both trims, or the usual 9:16 bottom position.
                rows, cols = (frame[:, :, 1] > 180).nonzero()
                assert len(rows)
                assert (cols.min() + cols.max()) / 2 == pytest.approx(w / 2, abs=5)
                if fallback:
                    assert rows.min() > h * 0.65
                else:
                    assert (rows.min() + rows.max()) / 2 == pytest.approx(216, abs=5)
                continue
            top = 216 if mode == "auto-height" else int(.35*h)
            assert frame[top - 4, w//2].argmax() == (0 if mode == "fallback" else 2)
            assert frame[top + 4, w//2, 0] > 200
            assert bool(frame[3*h//4, w//40, 1] > 200) == manual
    finally:
        capture.release()
