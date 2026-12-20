"""Active-speaker timing across Studio and the isolated Starwish render clock."""

from pathlib import Path

import pytest

from clipping import diarization, speaker_core


def turn(speaker, start, end, side="left"):
    return dict(start=start, end=end, speaker=speaker, side=side)


def test_studio_lookup_matches_both_public_helpers_in_either_playback_direction():
    turns = [turn("C", 192.9, 193.3), turn("A", 191.5, 193.5), turn("B", 192, 192.9),
             turn("A", 192.5, 193.7), turn("D", 193.5, 193.5)]
    timeline = speaker_core.studio_timeline(turns)
    assert timeline.at(192.9) == ("C", "A", "B")
    assert timeline.at(193.5) == ("A", "D")
    for t in [194, 192, 193.5, 191.5, 193.7, 192.9, 193.3, 191, 193.6]:
        active = timeline.at(t)
        assert list(active) == diarization.get_active_speakers(turns, t)
        assert (active[0] if active else None) == diarization.get_active_speaker(turns, t)
    assert speaker_core.studio_timeline(None).at(0) == ()


def test_clip_uses_local_frame_boundaries_and_excludes_the_ending_speaker():
    turns = [turn("before", 190, 192), turn("A", 191, 192.1), turn("B", 192.1, 192.201),
             turn("C", 192.401, 192.402), turn("D", 192.8, 194), turn("after", 193, 194)]
    speech = speaker_core.clip_timeline(turns, 192, 193)
    assert speech.boundaries == (0, 3 / 30, 7 / 30, 24 / 30, 1)
    assert [speech.solo_at(frame / 30) for frame in range(30)] == (
        ["A"] * 3 + ["B"] * 4 + [None] * 17 + ["D"] * 6
    )
    assert speech.at(1) == ()


def test_conflicting_face_assignments_are_ambiguous_until_one_turn_ends():
    turns = [turn("A", 0, 1), turn("A", .2, 1.5), turn("A", .5, .9, "right")]
    audio = speaker_core.clip_timeline(turns, 0, 2)
    faces = speaker_core.clip_timeline(turns, 0, 2, with_side=True)
    assert audio.solo_at(.6) == "A"
    assert faces.solo_at(.6) is None
    assert faces.solo_at(.9) == ("A", "left")
    assert faces.solo_at(1.2) == ("A", "left")
    assert faces.solo_at(1.5) is None


@pytest.mark.parametrize("mode", ["switch", "dim"])
def test_automatic_and_manual_focus_agree_through_nested_and_adjacent_turns(monkeypatch, mode):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"))
    from dynamic_split import Layout, focus_layout, layout_at
    from speaker_focus import candidate_spans

    pair = Layout(0, True, (.25, .4), (.75, .4))
    points = [pair, pair._replace(time=1.5, cut=True)]
    # The shorter A interval must not terminate the longer one. B starts on its final boundary.
    turns = [turn("B", 1, 2, "right"), turn("A", .2, .6), turn("A", 0, 1)]
    assert list(candidate_spans(points, turns, 2)) == [(0, 30, "A"), (30, 45, "B"), (45, 60, "B")]
    focused = focus_layout(points, 0, 2, dict(mode=mode, turns=turns))
    for t in (0, .6, .99, 1, 1.5, 1.9):
        point = layout_at(focused, t)
        if mode == "switch":
            assert not point.split
            assert point.top == (pair.top if t < 1 else pair.bottom)
        else:
            assert point.split
            assert point.dim == ("bottom" if t < 1 else "top")
