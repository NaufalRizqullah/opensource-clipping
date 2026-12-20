"""Motion in Studio pixels and normalized Starwish source coordinates."""

from pathlib import Path
import runpy

import pytest

from clipping import framing_core as motion


def test_camera_does_not_chase_small_movements():
    for target in (90, 99, 100, 105, 110):
        assert motion.follow_axis(100, target, 10, .3) == 100
    assert motion.follow_axis(100, 120, 10, .3) == 103
    assert motion.follow_axis(100, 80, 10, .3) == 97
    assert motion.follow_axis(100, 120, 0, 0) == 100


def test_deadzone_in_pixels_and_normalized_units_gives_same_crop():
    width, height = 1920, 1080
    radius = height * 9 / 16 * .08
    xy = motion.follow_center((960, 540), (1200, 430), deadzone=(radius, radius), smoothing=.45)
    normalized = motion.follow_center(
        (.5, .5), (1200 / width, 430 / height),
        deadzone=(radius / width, radius / height), smoothing=.45,
    )
    assert xy == pytest.approx((normalized[0] * width, normalized[1] * height))


def test_pan_snap_only_resets_x_but_cut_resets_both_axes():
    settings = dict(deadzone=(10, 0), smoothing=.25, snap_distance=50)
    assert motion.follow_center((20, 20), (70, 40), **settings) == (30, 25)
    assert motion.follow_center((20, 20), (71, 40), **settings) == (71, 25)
    assert motion.follow_center((20, 20), (21, 40), reset=True, **settings) == (21, 40)


def samples(*pairs):
    return [dict(time=i / 4, cx=x, cy=y) for i, (x, y) in enumerate(pairs)]


def test_studio_start_and_speaker_switch_keep_distinct_initial_centers():
    raw = samples((0, 10), (60, 20), (80, 30))
    params = dict(radius=10, smoothing=.5, snap_distance=100)
    assert motion.smooth_track([], **params) == []
    settled = motion.smooth_track(raw, **params)
    direct = motion.smooth_track(raw, settle=False, **params)
    assert settled[0] == dict(time=0, cx=35, cy=15)
    assert direct[0] == raw[0]
    assert direct[1] == dict(time=.25, cx=25, cy=15)
    assert raw == samples((0, 10), (60, 20), (80, 30))


def test_visual_tracking_resets_only_at_cuts_including_after_detection_gaps():
    raw = samples((100, 40), (500, 60), (250, 10))
    params = dict(radius=20, smoothing=.5, snap_distance=30)
    uncut = motion.smooth_track(raw, cuts=[], **params)
    assert uncut[0] == raw[0]
    assert uncut[1] == dict(time=.25, cx=290, cy=50)
    assert uncut[2] == dict(time=.5, cx=280, cy=30)
    for cuts in ([.5], [.3, .45]):
        assert motion.smooth_track(raw, cuts=cuts, **params) == [*uncut[:2], raw[2]]


@pytest.fixture(scope="module")
def studio():
    for module in ("mediapipe.tasks.python.vision", "cv2", "PIL", "requests", "yt_dlp"):
        pytest.importorskip(module)
    return runpy.run_path(str(Path(motion.__file__).parent / "studio/utils.py"))


def test_studio_position_and_boxes_do_not_cross_a_shot_boundary(studio):
    position = studio["track_position"]
    boxes = studio["face_boxes_at"]
    track = [dict(time=0, cx=0, cy=20, zoom=1, face_boxes=[(0, 0, 10, 20)]),
             dict(time=1, cx=40, cy=30, zoom=2, face_boxes=[(40, 20, 50, 40)])]
    fallback = (960, 540, 1)
    assert position(track, .25, fallback) == (10, 22.5, 1.25)
    assert boxes(track, .25) == [(10, 5, 20, 25)]
    assert position(track, .49, fallback, [.5]) == (0, 20, 1)
    assert position(track, .5, fallback, [.5]) == (40, 30, 2)
    assert boxes(track, .5, [.5]) == track[1]["face_boxes"]
    assert position(track, .5, fallback, [.25, .75]) == fallback
    assert boxes(track, .5, [.25, .75]) == []
    track[1]["face_boxes"].append((1, 2, 3, 4))
    assert boxes(track, .49) == track[0]["face_boxes"]
    assert boxes(track, .5) == track[1]["face_boxes"]


def test_agent_routes_single_and_split_motion_through_shared_core(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(motion.__file__).parents[1] / "extension/agent/starwish/opensource-clipping"))
    import dynamic_split
    import framing
    from studio_core import framing_module

    core = framing_module()
    calls = []

    def axis(current, target, radius, smoothing):
        calls.append((radius, smoothing))
        return motion.follow_axis(current, target, radius, smoothing)

    monkeypatch.setattr(core, "follow_axis", axis)
    path = framing.smooth_positions([.5, .75], .5)
    assert framing.position_at(path, .125) == pytest.approx(.52625)
    assert calls == [(.075, .3)] * 2
    calls.clear()
    face = framing._Face(.5, .5, .2, .2, .99)
    points = dynamic_split.plan_layout([(0, [face], True), (.25, [face._replace(center=.7)], False)])
    assert len(calls) == 2
    assert calls[0] == pytest.approx((.08 * (9/16)**2, .45))
    assert calls[1] == pytest.approx((.08 * (9/16), .45))
    assert dynamic_split.layout_at(points, .125).top == pytest.approx(
        motion.interpolate(points[0].top, points[1].top, .5)
    )
