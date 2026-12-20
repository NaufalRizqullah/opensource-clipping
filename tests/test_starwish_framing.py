from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest


def detection(x, size, score):
    return SimpleNamespace(bounding_box=SimpleNamespace(origin_x=x, origin_y=0, width=size, height=size),
                           categories=[SimpleNamespace(score=score)])


@pytest.fixture
def framing(monkeypatch):
    agent = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"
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


def test_visual_rule_runs_from_studio(framing):
    import dynamic_split
    from studio_core import studio_module

    repo = Path(__file__).resolve().parents[1]
    assert not (repo / "extension/agent/starwish/opensource-clipping/visual_layout.py").exists()
    assert dynamic_split._layout is studio_module("visual_layout")
    assert Path(dynamic_split._layout.__file__) == repo / "clipping/studio/visual_layout.py"


def test_sparse_studio_tracks_do_not_borrow_faces_from_another_shot(framing):
    from studio_core import studio_module

    times = [0.1, 0.3, 1.0, 1.2]
    def bracket(t):
        return studio_module("visual_layout").surrounding_samples(times, t, float, cuts=[0.4, 0.8])

    assert bracket(0.2) == (0.1, 0.3)
    assert bracket(0.39) == (0.3, 0.3)
    assert bracket(0.4) == (None, None)
    assert bracket(0.8) == (1.0, 1.0)


def test_distinct_faces_require_separate_targets(framing):
    from dynamic_split import distinct_faces

    face = framing._Face
    speaker = face(0.74, 0.26, 0.08, 0.14, 0.97)
    profile = face(0.36, 0.28, 0.06, 0.11, 0.81)
    detections = [speaker, speaker._replace(center=0.735), profile,
                  profile._replace(y=0.29, score=0.75), face(0.42, 0.84, 0.05, 0.08, 0.77)]
    assert distinct_faces(detections) == [speaker, profile]


def test_dynamic_layout_tracks_two_of_three_and_holds_brief_profile(framing):
    from dynamic_split import CENTER, plan_layout

    left = framing._Face(0.26, 0.3, 0.1, 0.2, 0.9)
    right = left._replace(center=0.76)
    far = left._replace(center=0.9, width=0.04)
    observations = [(0, [left], True), (0.2, [right, left, far], True),
                    (0.5, [right], False), (0.8, [right], True), (2, [], False)]
    solo, two, profile, after_cut, missing = plan_layout(observations)
    assert not solo.split and solo.top == (left.center, left.y)
    assert two.split and (two.top, two.bottom) == ((left.center, left.y), (right.center, right.y))
    assert profile.split and (profile.top, profile.bottom) == (two.top, two.bottom)
    assert not after_cut.split and after_cut.top == (right.center, right.y)
    assert not missing.split and missing.top == CENTER


def test_deadzone_suppresses_minor_pan_and_resets_on_camera_cut(framing):
    from dynamic_split import plan_layout

    face = framing._Face(0.5, 0.4, 0.1, 0.2, 0.94)
    moving = face._replace(center=0.52, y=0.44)
    far = face._replace(center=0.6)
    shots = [(0, [face], True), (0.25, [moving], False), (0.5, [far], False), (0.75, [moving], True)]
    first, slight, follow, cut = plan_layout(shots, track_deadzone=0.08, aspect=16/9)
    assert first.top == slight.top == (0.5, 0.4)
    assert 0.5 < follow.top[0] < far.center
    assert cut.top == (moving.center, moving.y)
    assert plan_layout(shots, track_deadzone=0)[1].top[0] > slight.top[0]
    for value in (False, "0.1", float("nan"), float("inf"), -0.1, 1.1):
        with pytest.raises(ValueError, match="track_deadzone"):
            framing.validate_track_deadzone(value)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_dynamic_split_pixels_and_hook_layout_reset(framing, tmp_path):
    from clip_ranges import hook_timeline
    from dynamic_split import Layout, layout_filter, write_layout_commands

    points = [Layout(0, False, (0.5, 0.4), (0.8, 0.4)),
              Layout(0.2, True, (0.25, 0.4), (0.75, 0.4))]
    commands = tmp_path / "layout.txt"
    write_layout_commands(points, commands, hook_timeline([{"start": 0.2, "end": 0.4}], 0.4))
    vf = layout_filter(36, 64, "1", points[1], commands.name)
    frames = subprocess.check_output(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "nullsrc=s=256x64:r=30,format=gray,geq=lum=X", "-vf", vf, "-frames:v", "18",
        "-pix_fmt", "gray", "-f", "rawvideo", "-"], cwd=tmp_path)
    for i in range(18):
        top = frames[i * 36 * 64 + 16 * 36 + 18]
        bottom = frames[i * 36 * 64 + 48 * 36 + 18]
        expected = (64, 192) if i < 6 or i >= 12 else (128, 128)
        assert (top, bottom) == pytest.approx(expected, abs=3), i


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_panel_crops_move_each_frame_and_snap_on_same_layout_cut(framing, tmp_path):
    from clip_ranges import hook_timeline
    from dynamic_split import Layout, layout_at, layout_filter, write_layout_commands

    points = [Layout(0, True, (0.25, 0.4), (0.75, 0.4)),
              Layout(8/30, True, (0.375, 0.6), (0.625, 0.2)),
              Layout(12/30, True, (0.75, 0.3), (0.25, 0.7), cut=True)]
    intro = 4/30
    cover = layout_at(points, intro)
    assert cover.top == pytest.approx((0.3125, 0.5))
    assert cover.bottom == pytest.approx((0.6875, 0.3))
    assert layout_at(points, 11/30).top == points[1].top
    commands = tmp_path / "layout.txt"
    write_layout_commands(points, commands, hook_timeline([{"start": intro, "end": 2*intro}], 16/30))
    frames = subprocess.check_output(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "nullsrc=s=256x64:r=30,format=gray,geq=lum=X", "-vf", layout_filter(36, 64, "1", cover, commands.name),
        "-frames:v", "20", "-pix_fmt", "gray", "-f", "rawvideo", "-"], cwd=tmp_path)
    for i, source_frame in enumerate([*range(4, 8), *range(16)]):
        x = 64 + 4 * min(source_frame, 8) if source_frame < 12 else 192
        top = frames[i * 36 * 64 + 16 * 36 + 18]
        bottom = frames[i * 36 * 64 + 48 * 36 + 18]
        assert (top, bottom) == pytest.approx((x, 256 - x), abs=2), i


def test_camera_ignores_jitter_and_returns_after_occlusion(framing):
    assert not framing.smooth_positions([None] * 8, 0.3)
    path = framing.smooth_positions([0.2, 0.21, 0.8] + [None] * 6, 0.3)
    assert path[0] == path[1] and 0.2 < path[2] < 0.5
    assert path[3:7] == [path[2]] * 4
    assert path[6] < path[7] < path[8] < 0.5
    assert framing.position_at(path, 0.375) == pytest.approx((path[1] + path[2]) / 2)
    assert framing.smooth_positions([0, 1], 0.4)[0] == 0.2


@pytest.mark.parametrize("bad", [{"start": False}, {"start": -1}, {"end": float("inf")},
                                 {"start": float("nan")}, {"end": 1}, {"side": "top"},
                                 {"speaker": " "}, {"speaker": None}, {"extra": True}])
def test_speaker_turn_validation(framing, bad):
    turn = {"start": 1, "end": 2, "speaker": "A", "side": "left"}
    with pytest.raises(ValueError, match="speaker_focus"):
        framing.validate_speaker_focus({"mode": "dim", "turns": [{**turn, **bad}]}, "9:16")


def test_speaker_switch_tracks_shot_boundaries_and_uncertainty(framing):
    from dynamic_split import Layout, focus_layout, layout_at

    left, right = (0.25, 0.4), (0.75, 0.4)
    points = [Layout(0, True, left, right), Layout(2, False, left, right, cut=True)]
    turns = [{"start": 9, "end": 10.5, "speaker": "A", "side": "right"},
             {"start": 10.5, "end": 11.5, "speaker": "B", "side": "left"},
             {"start": 11, "end": 11.25, "speaker": "C", "side": "right"},
             {"start": 11.5, "end": 11.75, "speaker": "C", "side": "unknown"},
             {"start": 11.9, "end": 13, "speaker": "A", "side": "right"}]
    result = focus_layout(points, 10, 13, {"mode": "switch", "turns": turns})
    assert layout_at(result, 0.49).top == right  # no pan toward the next speaker
    assert layout_at(result, 0.5).top == left
    assert not layout_at(result, 0.5).split
    assert layout_at(result, 1).split  # simultaneous speakers
    assert layout_at(result, 1.6).split  # unknown side
    assert layout_at(result, 1.8).split  # gap
    assert layout_at(result, 1.95).top == right
    assert layout_at(result, 2).top == left  # solo shot wins
    shaded = focus_layout(points, 10, 13, {"mode": "dim", "turns": turns})
    assert [layout_at(shaded, t).dim for t in (0.4, 0.5, 1, 1.6, 1.8, 2)] == ["top", "bottom", "", "", "", ""]
    assert focus_layout(points, 20, 23, {"mode": "dim", "turns": turns}) == points


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
@pytest.mark.parametrize("mode", ["dim", "switch"])
def test_focus_pixels_replay_hook_and_reset_for_body(framing, tmp_path, mode):
    from clip_ranges import hook_timeline
    from dynamic_split import Layout, focus_layout, layout_at, layout_filter, write_layout_commands

    points = [Layout(0, True, (0.25, 0.4), (0.75, 0.4))]
    turns = [{"start": 10.1, "end": 10.2, "speaker": "A", "side": "left"},
             {"start": 10.2, "end": 10.3, "speaker": "B", "side": "right"}]
    points = focus_layout(points, 10, 10.4, {"mode": mode, "turns": turns})
    commands = tmp_path / "layout.txt"
    write_layout_commands(points, commands, hook_timeline([{"start": 0.2, "end": 0.3}], 0.4))
    vf = layout_filter(36, 64, "1", layout_at(points, 0.2), commands.name, dimming=mode == "dim")
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
        "nullsrc=s=256x64:r=30,format=yuv420p,geq=lum=X:cb=128:cr=128", "-vf", vf, "-frames:v", "15",
        "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], cwd=tmp_path)
    for i, state in enumerate(["right", "both", "left", "right", "both"]):
        for j in range(3):
            offset = (3 * i + j) * 36 * 64 * 3 // 2
            top, bottom = (raw[offset + y * 36 + 18] for y in (16, 48))
            expected = {"both": (64, 192), "left": (64, 64), "right": (192, 192)}
            if mode == "dim":
                expected.update(left=(64, 113), right=(42, 192))
            assert (top, bottom) == pytest.approx(expected[state], abs=3), (i, j)


def test_face_in_right_window_maps_back_to_source_coordinates(framing):
    np = pytest.importorskip("numpy")
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    rgb[:, 100:, :] = 255

    def detect(image):
        if image.shape[1] == 100 and image[0, 0, 0] == 255:
            return [detection(40, 20, 0.92)]
        return []

    assert framing._face_center(rgb, detect) == 0.75
    assert framing._face_center(rgb, lambda image: []) is None


def test_weak_screen_detection_does_not_hide_speaker_in_tile(framing):
    np = pytest.importorskip("numpy")
    rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    rgb[:, 140:] = 255

    def detect(view):
        if view.shape[1] == 320:
            return [detection(288, 31, 0.51)]
        if view.shape[1] == 180 and view[0, 0, 0] == 255:
            return [detection(0, 28, 0.95), detection(148, 31, 0.51)]
        return []

    assert framing._face_center(rgb, detect, previous=0.52) == pytest.approx(154 / 320)


def test_small_wide_shot_faces_are_rechecked_before_following_screen(framing):
    np = pytest.importorskip("numpy")
    rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    rgb[68:, 208:] = 255

    def detect(view):
        if view.shape[1] >= 180:
            return [detection(0, 40, 0.58)]
        return [detection(36, 18, 0.94)] if view[0, 0, 0] == 255 else []

    assert framing._face_center(rgb, detect) == pytest.approx(253 / 320)
    assert framing._face_center(rgb, lambda view: [detection(0, 40, 0.51)]) is None


def test_two_credible_faces_keep_subject_unless_other_face_is_clearly_larger(framing):
    np = pytest.importorskip("numpy")
    rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    left = detection(60, 25, 0.93)
    assert framing._face_center(rgb, lambda view: [left, detection(220, 28, 0.95)],
                                previous=0.23) == pytest.approx(72.5 / 320)
    assert framing._face_center(rgb, lambda view: [left, detection(220, 50, 0.95)],
                                previous=0.23) == pytest.approx(245 / 320)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_crop_moves_in_output_pixels_and_resets_at_hook_cut(framing, tmp_path):
    from clip_ranges import PlaybackSpan
    # A grayscale horizontal ramp makes the center of each crop measurable.
    path = [0.25, 0.5, 0.75, 0.75, 0.75]
    framing.write_crop_commands(path, tmp_path / "framing.txt",
                                [PlaybackSpan(0, 0.5, 0.75, 0.25), PlaybackSpan(0.25, 0, 1, 1)])
    pixels = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "nullsrc=s=256x64:r=8,format=gray,geq=lum=X",
        "-vf", "sendcmd=f=framing.txt,crop@follow=w=32:h=64:x=0", "-frames:v", "10",
        "-pix_fmt", "gray", "-f", "rawvideo", "-",
    ], cwd=tmp_path)
    centers = [pixels[i * 32 * 64 + 16] for i in range(10)]
    assert centers == pytest.approx([192, 192, 64, 96, 128, 160, 192, 192, 192, 192], abs=1)
