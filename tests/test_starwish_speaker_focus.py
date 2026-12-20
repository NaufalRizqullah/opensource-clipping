"""Automatic podcast framing checks without model downloads or a GPU."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def focus(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"))
    import speaker_focus
    return speaker_focus


def test_diarization_keeps_overlap_and_suppresses_short_blips(focus):
    scores = [[0.9, 0.1, 0.0]] * 4 + [[0.2, 0.8, 0.8]] + [[0.92, 0.8, 0.0]] * 4
    assert focus.voice_turns(scores, 0.69) == [
        {"speaker": "SPEAKER_00", "start": 0, "end": 0.69},
        {"speaker": "SPEAKER_01", "start": 0.32, "end": 0.69},
    ]
    assert not focus.voice_turns([[0.1, float("nan")]] * 12, 1)


def test_speech_windows_split_at_cuts_overlaps_and_solo_shots(focus):
    from dynamic_split import Layout

    pair = Layout(0, True, (0.25, 0.4), (0.75, 0.4), cut=True)
    layouts = [pair, pair._replace(time=1), pair._replace(time=3, split=False)]
    turns = [{"start": 0, "end": 4, "speaker": "A"}, {"start": 1.5, "end": 2, "speaker": "B"}]
    assert list(focus.candidate_spans(layouts, turns, 4)) == [(0, 30, "A"), (30, 45, "A"), (60, 90, "A")]
    assert not list(focus.candidate_spans(layouts, [], 4))
    assert not list(focus.candidate_spans(layouts, [{"start": 1, "end": 1.1, "speaker": "A"}], 4))


def test_lip_motion_requires_confident_single_active_side(focus):
    talking = [0.04, 0.3, 0.05, 0.18, 0.09, 0.4]
    still = [0.3] * 6
    assert focus.match_side(talking, still) == "left"
    assert focus.match_side(still, talking) == "right"
    assert focus.match_side(talking, talking) is None
    assert focus.match_side(still, still) is None
    assert focus.match_side([None] * 6, [None] * 6) is None
    assert focus.match_side([None, None, None, 0.1, 0.4, 0.1], still) is None


def test_same_voice_can_change_sides_after_cut(focus, monkeypatch):
    from dynamic_split import Layout

    pair = Layout(0, True, (0.25, 0.4), (0.75, 0.4))
    layouts = [pair, pair._replace(time=1, cut=True)]

    def opening(i, center, *_):
        moving = (i < 15) == (center == pair.top)
        return 0.3 if moving and i % 2 else 0.05

    monkeypatch.setattr(focus, "mouth_opening", opening)
    turns = [{"start": 0, "end": 2, "speaker": "A"}]
    spans = focus.candidate_spans(layouts, turns, 2)
    assert list(focus.match_faces(range(30), layouts, spans, None, None)) == [
        {"start": 0.0, "end": 1.0, "speaker": "A", "side": "left"},
        {"start": 1.0, "end": 2.0, "speaker": "A", "side": "right"},
    ]


def test_inference_uses_original_clip_audio_and_reports_source_time(focus, monkeypatch):
    import sys
    from dynamic_split import Layout

    monkeypatch.setitem(sys.modules, "mediapipe", SimpleNamespace())
    monkeypatch.setattr(focus, "speaker_scores", lambda pcm, path: [[0.8]] * 10)

    def media(cmd, stage):
        assert cmd[cmd.index("-ss") + 1] == "3.500000"
        assert cmd[cmd.index("-t") + 1] == "1.000000"
        assert cmd[cmd.index("-map") + 1] == "0:a:0"
        assert cmd[cmd.index("-ar") + 1] == "16000"
        return b"audio"

    solo = Layout(0, False, (0.4, 0.4), (0.8, 0.4))
    matches, info = focus.analyze_speakers(Path("source.mp4"), 3.5, 192, 1, 0, [solo], ["ffmpeg"], [], media)
    assert not matches
    assert info["turns"] == [{"speaker": "SPEAKER_00", "start": 192.0, "end": 192.8}]


def test_streaming_keeps_frame_count_and_excludes_lookahead(focus, monkeypatch):
    import sys
    np = pytest.importorskip("numpy")
    steps = []

    class Session:
        def __init__(self, path, *args, **kwargs):
            self.mel = path.endswith("mel.onnx")

        def run(self, _, feed):
            if self.mel:
                n = feed["audio"].shape[1] // 160
                return np.zeros((1, 128, n)), [n]
            new = feed["chunk"].shape[1] // 8
            cached = feed["spkcache"].shape[1] + feed["fifo"].shape[1]
            steps.append((new, cached))
            return (np.zeros((1, new + cached, 4)), np.zeros((1, new, 512)), [new])

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        SessionOptions=SimpleNamespace, InferenceSession=Session))
    pcm = np.ones(80 * 16000, dtype="<f4").tobytes()
    assert len(list(focus.speaker_scores(pcm, Path(".")))) == 1000
    assert steps == [(380, 0), (381, 340), (321, 380)]
    assert not list(focus.speaker_scores(bytes(16000), Path(".")))
