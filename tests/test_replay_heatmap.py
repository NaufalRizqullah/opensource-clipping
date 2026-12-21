"""Offline checks for replay extraction, transcript isolation and job settings."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from clipping import ClipError, ClipRequest, ExecutionContext, service
from clipping.config import build_config
from clipping.replay_core import MAX_PEAKS, extract_with_replay, replay_context, replay_peaks


URL = "https://www.youtube.com/watch?v=xn62VNS-IsM"


def heatmap(*values):
    return [{"start_time": i * 10, "end_time": i * 10 + 10, "value": v} for i, v in enumerate(values)]


def test_player_ranges_take_priority_over_the_intro_without_extra_extraction():
    group = {
        "markerType": "MARKER_TYPE_HEATMAP",
        "markersDecoration": {"timedMarkerDecorations": [{
            "visibleTimeRangeStartMillis": 20000, "decorationTimeMillis": 30000,
            "visibleTimeRangeEndMillis": 40000, "label": "untrusted text",
        }]},
    }
    update = {"payload": {"macroMarkersListEntity": {"markersList": group}}}
    data = {"frameworkUpdates": {"entityBatchUpdate": {"mutations": [update]}}}
    raw = heatmap(1, .1, .2, .84, .2, .7, .1)
    original = Mock(return_value=raw)
    extractor = SimpleNamespace(_extract_heatmap=original)
    ydl = Mock()
    ydl.get_info_extractor.return_value = extractor
    ydl.extract_info.side_effect = lambda *a, **kw: {"heatmap": extractor._extract_heatmap(data)}
    info, peaks = extract_with_replay(ydl, URL)
    ydl.extract_info.assert_called_once_with(URL, download=False)
    assert extractor._extract_heatmap is original and info["heatmap"] == raw
    assert peaks[0] == dict(start=20, end=40, score=.84, marked=True)
    assert peaks[1]["start"] == 50 and peaks[-1]["start"] == 0
    hints = replay_context(peaks, 35, 50)
    assert "35.00-40.00s (0.840 Most replayed)" in hints
    assert "untrusted" not in hints and "50.00-60.00" not in hints
    assert replay_context(peaks, 40, 50) == ""


@pytest.mark.parametrize("raw", [None, {}, [], heatmap(0), heatmap(.5, .5), [
    None, {}, *heatmap(float("nan"), True, "fake timestamp", 1.1, -1),
    dict(start_time=2, end_time=1, value=1), dict(start_time=2, end_time=float("inf"), value=.5),
]])
def test_bad_or_missing_heatmap_adds_no_prompt_text(raw):
    assert replay_context(replay_peaks({"heatmap": raw})) == ""


def test_public_bins_work_without_player_internals_and_are_bounded():
    raw = heatmap(*([.01, .9, .9, .2] * 30))
    ydl = SimpleNamespace(extract_info=lambda *a, **kw: {"heatmap": raw})
    _, peaks = extract_with_replay(ydl, URL)
    assert len(peaks) == MAX_PEAKS
    assert [p["start"] for p in peaks] == [10 + 40*i for i in range(MAX_PEAKS)]
    assert not any(p["marked"] for p in peaks)
    assert replay_peaks({"duration": 12, "heatmap": raw})[0]["end"] == 12


@pytest.mark.parametrize("enabled", [True, False])
def test_cli_python_and_web_switch(enabled, tmp_path, monkeypatch):
    from main import _job_inputs
    from web.api import config_adapter
    from web.api.models import JobCreateRequest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_adapter, "PROJECT_ROOT", tmp_path)
    extra = {} if enabled else {"use_replay_heatmap": False}
    args = [] if enabled else ["--no-replay-heatmap"]
    cli = build_config(["--url", URL, *args])
    payload = JobCreateRequest(url=URL, **extra).model_dump(mode="json")
    for request, ctx in [
        _job_inputs(cli, URL, "cli"),
        config_adapter.build_job_inputs(payload, "studio"),
        (ClipRequest(source=URL, **extra), ExecutionContext(job_id="python", work_dir=tmp_path)),
    ]:
        assert request.use_replay_heatmap is enabled
        assert service._configure(request, ctx).use_replay_heatmap is enabled
    with pytest.raises(ClipError):
        ClipRequest(source=URL, use_replay_heatmap="false")


@pytest.mark.parametrize("options", [
    {}, {"use_split_screen": True}, {"use_camera_switch": True},
    {"layout": "gaming-split", "no_subs": True}, {"use_replay_heatmap": False}, {"source": "tiktok"},
])
def test_selection_gets_only_current_youtube_peaks(pipeline, monkeypatch, options):
    import clipping
    from clipping.runner import run_pipeline

    peaks = replay_peaks({"heatmap": heatmap(.1, 1, .2)})
    download = Mock(side_effect=[peaks, None])
    monkeypatch.setattr(clipping.engine, "download_video", download)
    pipeline.state.clips = []
    pipeline.run(**options)
    enabled = options.get("use_replay_heatmap", True) and options.get("source", "youtube") == "youtube"
    assert download.call_args.kwargs["use_replay_heatmap"] is enabled
    transcript, cfg = pipeline.calls.analyze[0]
    assert transcript == "transcript"
    assert cfg.replay_peaks == (peaks if enabled else [])
    run_pipeline(cfg, validate_config=False)
    assert pipeline.calls.analyze[1][1].replay_peaks == []
