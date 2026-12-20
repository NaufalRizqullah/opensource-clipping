"""Exercise Starwish's v1 boundary without downloading anything or running a model."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from clipping import ClipError, ClipRequest, ClipResult, __version__


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"


@pytest.fixture
def workspace(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import workspace_job
    monkeypatch.setattr(workspace_job, "run_worker", lambda *a, **k: pytest.fail("No model worker"))
    monkeypatch.setattr(workspace_job, "transcribe_audio", lambda *a, **k: pytest.fail("No ASR"))
    monkeypatch.delenv("OSC_RENDER_RECEIPT", raising=False)
    monkeypatch.delenv("OSC_AI_RELAY", raising=False)
    return workspace_job


def test_request_maps_only_media_options(workspace):
    req = workspace.request_for(Path("input.mp4"), 2, ratio="4:5", subtitle_mode="plain",
                                hook=True, bgm_mode="mix", broll=True, video_scale_algo="bicubic")
    assert isinstance(req, ClipRequest)
    assert (req.source_platform, req.aspect_ratio, req.max_clips) == ("local", "4:5", 2)
    assert req.subtitles and not req.use_karaoke_effect
    assert req.use_broll and req.use_hook_glitch and req.use_auto_bgm
    assert req.video_scale_algo == "bicubic"
    assert ClipRequest.from_dict(req.to_dict()) == req


@pytest.mark.parametrize("bad", [
    {}, {"video_id": None, "clips": 31}, {"video_id": None, "clips": 1, "ranges": []},
    {"video_id": None, "reuse": True, "ranges": []},
])
def test_invalid_input_never_starts_inference(workspace, tmp_path, bad):
    with pytest.raises(ClipError) as caught:
        workspace.run(tmp_path, tmp_path / "out", bad, job_id="bad")
    assert caught.value.code == "INVALID_REQUEST"
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("error,code", [(TimeoutError, "TIME_LIMIT"), (RuntimeError, "RENDER_FAILED")])
def test_private_diagnostics_stay_out_of_error(workspace, tmp_path, monkeypatch, error, code):
    monkeypatch.setattr(workspace, "run_job", Mock(side_effect=error("private-test-credential")))
    with pytest.raises(ClipError) as caught:
        workspace.run(tmp_path, tmp_path, {"video_id": None}, job_id="bad")
    assert caught.value.code == code
    assert "private-test-credential" not in json.dumps(caught.value.to_dict())


def test_missing_attachment_and_disk_limit_have_distinct_codes(workspace, tmp_path, monkeypatch):
    from clip_batch import BatchLimit, DISK_LIMIT

    with pytest.raises(ClipError) as error:
        workspace.run(tmp_path, tmp_path / "out", {"video_id": None}, job_id="source")
    assert (error.value.code, error.value.stage) == ("INVALID_SOURCE", "download")
    monkeypatch.setattr(workspace, "run_job", Mock(side_effect=BatchLimit(DISK_LIMIT)))
    with pytest.raises(ClipError) as error:
        workspace.run(tmp_path, tmp_path / "out", {"video_id": None}, job_id="disk")
    assert error.value.code == "DISK_LIMIT" and not error.value.retryable
    assert workspace._job_stage.get() is None


def test_verified_archive_and_planned_stop(workspace, tmp_path):
    import clip_batch
    import render

    stage = tmp_path / "stage"
    stage.mkdir()
    output = tmp_path / "out"
    records = []
    for n in range(1, 5):
        row = dict(start_seconds=n * 20, end_seconds=n * 20 + 20, duration_seconds=20,
                   video=f"clip_{n}.mp4", thumbnail=f"thumbnail_{n}.jpg", subtitle=f"clip_{n}.srt")
        for path in clip_batch.media_names(row):
            (stage / path).write_bytes(b"synthetic")
        records.append(row)
    render.finish_render(stage, output, records, {}, 5, shortfall=clip_batch.TIME_LIMIT)
    result = workspace.read_result(output, "archive")
    assert result.status == "partial" and result.warnings == [clip_batch.TIME_LIMIT]
    assert [c.rank for c in result.clips] == [1, 2, 3, 4]
    assert all(Path(c.artifacts["video"]).is_file() for c in result.clips[:3])
    last = result.clips[-1].artifacts
    assert "video" not in last and last["video_member"] == "clip_4.mp4"
    with ZipFile(last["archive"]) as archive:
        assert archive.read(last["video_member"]) == b"synthetic"
    with ZipFile(last["archive"], "w"):
        pass
    with pytest.raises(ClipError, match="Invalid Starwish delivery"):
        workspace.read_result(output, "missing")


@pytest.mark.parametrize("name", ["../outside.mp4", "missing.mp4", "empty.mp4"])
def test_rejects_nonlocal_missing_or_empty_video(workspace, tmp_path, name):
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "outside.mp4").write_bytes(b"outside")
    (out / "empty.mp4").touch()
    (out / "thumbnail.jpg").write_bytes(b"jpeg")
    (out / "metadata.json").write_text(json.dumps({"clips": [
        {"video": name, "thumbnail": "thumbnail.jpg", "start_seconds": 0, "end_seconds": 2,
         "duration_seconds": 2}]}))
    with pytest.raises(ClipError) as err:
        workspace.read_result(out, "invalid")
    assert err.value.code == "INVALID_OUTPUT"


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg + FFprobe required")
def test_real_cpu_manual_auto_replay_parity(workspace, tmp_path, monkeypatch):
    from caption_timing import Cue

    incoming = tmp_path / "in"
    incoming.mkdir()
    source = incoming / "source.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=5:duration=22",
        "-f", "lavfi", "-i", "sine=frequency=550:duration=22", "-c:v", "libx264",
        "-threads", "1", "-preset", "ultrafast", "-c:a", "aac", str(source),
    ], check=True, timeout=40)
    cues = [Cue(1.5, 2.5, "Hello"), Cue(18, 19, "Again")]
    track = Mock(return_value=(cues, "en", "whisper_cpu"))
    select = Mock(return_value=[dict(start=1, end=21, title="Hello", reason="Fixture",
                                     viral_score=80, windows_evaluated=1)])
    monkeypatch.setattr(workspace, "prepare_transcript", track)
    monkeypatch.setattr(workspace, "choose_highlights", select)
    base = dict(video_id=None, render_height="source", ratio="16:9", subtitle_mode="plain",
                social_metadata=False, video_encoder="cpu", video_preset="ultrafast")
    manual = dict(base, ranges=[{"start": 1, "end": 21, "title": "Hello"}])
    automatic = dict(base, clips=1)
    observed = []
    for mode, job in [("manual", manual), ("auto", automatic), ("reuse", dict(video_id=None, reuse=True))]:
        if mode == "reuse":
            for name in ("metadata.json", "transcript.json"):
                shutil.copyfile(tmp_path / "auto" / name, incoming / name)
        result = workspace.run(incoming, tmp_path / mode, job, job_id=mode)
        assert isinstance(result, ClipResult) and result.status == "completed"
        assert result.job_id == mode and result.core_version == __version__
        assert result.schema_version == 1
        clip, = result.clips
        assert (clip.rank, clip.start_time, clip.end_time, clip.title) == (1, 1, 21, "Hello")
        assert abs(clip.duration_seconds - 20) < 0.25
        record, = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))["clips"]
        assert record["caption_count"] == 2 and record["has_audio"]
        assert bool(record.get("analysis_reused")) == (mode == "reuse")
        assert (record.get("selection_mode") == "automatic") == (mode != "manual")
        streams = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_streams", "-of", "json", clip.artifacts["video"]
        ], timeout=20))["streams"]
        assert {s["codec_name"] for s in streams} == {"aac", "h264"}
        srt = Path(clip.artifacts["subtitle"]).read_text(encoding="utf-8-sig")
        assert "00:00:00,500 --> 00:00:01,500" in srt and "Again" in srt
        jpeg = Path(clip.artifacts["thumbnail"]).read_bytes()
        assert jpeg.startswith(b"\xff\xd8")
        observed.append((clip.duration_seconds, srt, jpeg))
        assert select.call_count == (0 if mode == "manual" else 1)
    assert track.call_count == 2 and observed[0] == observed[1] == observed[2]
