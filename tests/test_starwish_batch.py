"""Offline boundaries, delivery and time/disk admission for 4–30 automatic clips."""

import errno
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import zipfile

import pytest
import yaml


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"


@pytest.fixture(autouse=True)
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    monkeypatch.delenv("OSC_BATCH_SECONDS", raising=False)


def test_auto_and_manual_bounds_and_manifest():
    import harness
    from clip_ranges import normalize_ranges

    manifest = yaml.safe_load((AGENT / "agent.yaml").read_text(encoding="utf-8"))
    props = manifest["inputs"]["params"]["properties"]
    assert [props["clips"][k] for k in ("minimum", "maximum", "default")] == [1, 30, 1]
    assert props["ranges"]["maxItems"] == 3
    assert {"name": "clips_extra.zip", "type": "application/zip", "required": False} in manifest["outputs"]["files"]
    for n in range(1, 31):
        assert harness.requested_video({"clips": n}) is None
        assert harness.requested_video({"clips": n, "url": "https://youtu.be/kR8bhkVAgBY"}) == "kR8bhkVAgBY"
        assert harness.RUNNING_STAGE.fullmatch(f"running render-{n}")
    assert not harness.RUNNING_STAGE.fullmatch("running render-31")
    with pytest.raises(ValueError):
        normalize_ranges([{"start": 0, "end": 20}] * 4)
    with pytest.raises(ValueError):
        harness.requested_video({"ranges": [{"start": 0, "end": 20}], "clips": 30})


@pytest.mark.parametrize("count", [1, 3, 30])
def test_harness_counts_download_time(monkeypatch, count):
    import harness

    workspace = object.__new__(harness.Workspace)
    workspace.headers = {}
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(harness, "time", SimpleNamespace(monotonic=lambda: clock.now))
    def rpc(method, params, **kw):
        if method != "tools/call":
            return {"protocolVersion": "2025-06-18", "tools": [{"name": "run_command"}, {"name": "youtube-source"}]}
        if params["name"] == "youtube-source":
            clock.now += 125
            return {}
        args = params["arguments"]
        assert args["timeout_seconds"] == 475
        assert "OSC_BATCH_SECONDS=475 " in args["command"]
        assert json.loads(args["stdin"])["clips"] == count
        return {"content": [{"type": "text", "text": "STARWISH_CPU_CLIP_COMPLETE"}]}
    monkeypatch.setattr(workspace, "rpc", rpc)
    workspace.render("kR8bhkVAgBY", clips=count)


@pytest.mark.parametrize("params", [{"reuse": True}, {"ranges": [{"start": 0, "end": 2}]}])
def test_manual_and_reuse_share_one_clock_with_setup(monkeypatch, params):
    import harness

    workspace = object.__new__(harness.Workspace)
    workspace.headers = {}
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(harness, "time", SimpleNamespace(monotonic=lambda: clock.now))
    def rpc(method, args, **kw):
        if method == "initialize":
            clock.now += 5
        if method != "tools/call":
            return {"protocolVersion": "2025-06-18", "tools": [{"name": "run_command"}]}
        assert args["arguments"]["timeout_seconds"] == 595
        assert "OSC_BATCH_SECONDS=595 " in args["arguments"]["command"]
        return {"content": [{"type": "text", "text": "STARWISH_CPU_CLIP_COMPLETE"}]}
    monkeypatch.setattr(workspace, "rpc", rpc)
    workspace.render(None, **params)


def test_no_new_render_or_ai_call_after_source_spends_budget(monkeypatch):
    import harness

    workspace = object.__new__(harness.Workspace)
    workspace.headers = {}
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(harness, "time", SimpleNamespace(monotonic=lambda: clock.now))
    def rpc(method, args, **kw):
        if method != "tools/call":
            return {"protocolVersion": "2025-06-18", "tools": [{"name": "run_command"}, {"name": "youtube-source"}]}
        assert args["name"] == "youtube-source"
        clock.now += 580
        return {}
    monkeypatch.setattr(workspace, "rpc", rpc)
    with pytest.raises(RuntimeError, match="Insufficient time"):
        workspace.render("kR8bhkVAgBY", provider=object())


def test_short_workspace_job_enforces_and_resets_budget(monkeypatch, tmp_path):
    import clip_batch as batch
    import workspace_job as job

    monkeypatch.setenv("OSC_BATCH_SECONDS", "65")
    def process(*args, **kwargs):
        assert 0 < batch.media_timeout() <= 30
        raise ValueError("test cleanup")
    monkeypatch.setattr(job, "process", process)
    with pytest.raises(ValueError, match="test cleanup"):
        job.run_job(tmp_path, tmp_path, {"video_id": None})
    assert batch.media_timeout() is None
    monkeypatch.setenv("OSC_BATCH_SECONDS", "0")
    with pytest.raises(batch.BatchLimit):
        job.run_job(tmp_path, tmp_path, {"video_id": None})
    assert batch.media_timeout() is None


@pytest.fixture
def source(tmp_path, monkeypatch):
    import workspace_job as job
    from caption_timing import Cue

    source = tmp_path / "in"
    source.mkdir()
    (source / "sample.mp4").touch()
    cues = [Cue(i, i+5, f"cue {i}") for i in range(0, 600, 5)]
    monkeypatch.setattr(job, "prepare_transcript", lambda *a: (cues, "en", "whisper_cpu"))
    monkeypatch.setattr(job, "probe", lambda _: {"streams": [{"codec_type": "video", "duration": "600"}]})
    monkeypatch.setattr(job, "choose_highlights", lambda cues, stage, count, **kw: [
        {"start": i*20, "end": (i+1)*20, "title": f"Title {i}", "reason": "Speech",
         "viral_score": 99-i, "windows_evaluated": 3} for i in range(count)])
    return source


@pytest.mark.parametrize("stop", ["disk", "full", "time", "timeout", "failure"])
def test_only_planned_stops_deliver_finished_ranks(stop, source, tmp_path, monkeypatch):
    import clip_batch as batch
    import workspace_job as job
    import render

    output = tmp_path / "out"
    clock = SimpleNamespace(now=1)
    monkeypatch.setattr(batch, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(job, "time", batch.time)
    def free(_):
        low = stop == "disk" and clock.now > 2
        return SimpleNamespace(free=batch.DISK_RESERVE + 1 if low else 20 * 1024**3)
    monkeypatch.setattr(batch.shutil, "disk_usage", free)
    def fake_render(path, stage, start, end, *, index, **kw):
        assert batch.media_timeout() > 0
        if stop == "failure" and index == 2:
            raise render.RenderError("corrupt source")
        if stop == "full" and index == 2:
            (stage / "clip_2.mp4").write_bytes(b"partial")
            raise OSError(errno.ENOSPC, "disk full")
        if stop == "timeout" and index == 2:
            clock.now += 700
            batch.media_timeout()
        clock.now += 300 if stop == "time" else 1
        name = "clip.mp4" if index == 1 else f"clip_{index}.mp4"
        (stage / name).write_bytes(b"video")
        return {"start_seconds": start, "end_seconds": end, "video": name}
    monkeypatch.setattr(job, "render_interval", fake_render)
    if stop == "failure":
        with pytest.raises(render.RenderError, match="corrupt source"):
            job.process(source, output, None, clips=30)
        assert not output.exists()
        return
    job.process(source, output, None, clips=30)
    manifest = json.loads((output / "metadata.json").read_text())
    assert manifest["requested_clips"] == 30 and manifest["returned_clips"] == 1
    assert manifest["shortfall_reason"] == (batch.DISK_LIMIT if stop in ("disk", "full") else batch.TIME_LIMIT)
    assert (output / "clip.mp4").read_bytes() == b"video"
    assert not (output / "clip_2.mp4").exists() and not (output / "clips_extra.zip").exists()
    assert batch.media_timeout() is None


def test_per_clip_worker_uses_remaining_time_and_stops_at_remote_call_limit(tmp_path, monkeypatch):
    import clip_batch as batch

    def worker(command, **options):
        assert 0 < options["timeout"] <= batch.BATCH_SECONDS - batch.DELIVERY_SECONDS
        return subprocess.CompletedProcess(command, batch.CALL_LIMIT_EXIT)

    monkeypatch.setattr(batch.subprocess, "run", worker)
    budget = batch.ClipBatch(batch.time.monotonic(), tmp_path, tmp_path)
    with budget.rendering(5):
        batch.run_worker(["worker"], check=True)
    assert budget.reason == batch.CALL_LIMIT and batch.media_timeout() is None


def test_budget_checks_disk_before_ai_and_archive_before_encode(tmp_path, source, monkeypatch):
    import clip_batch as batch
    import workspace_job as job

    monkeypatch.setattr(job, "choose_highlights", lambda *a, **kw: pytest.fail("Should stop before selection"))
    monkeypatch.setattr(batch.shutil, "disk_usage", lambda _: SimpleNamespace(free=512))
    with pytest.raises(job.RenderError, match="free disk"):
        job.process(source, tmp_path / "out", None, clips=30)
    budget = batch.ClipBatch(batch.time.monotonic(), tmp_path, tmp_path)
    budget.archive_bytes = batch.MAX_FILE_BYTES - batch.MIB
    assert budget.check(5, 20) == batch.FILE_LIMIT


def test_archive_failure_rolls_back_entire_delivery(tmp_path, monkeypatch):
    import render

    records = [{"video": f"clip_{i}.mp4"} for i in range(1, 5)]
    for record in records:
        (tmp_path / record["video"]).write_bytes(b"data")
    monkeypatch.setattr(render, "MAX_FILE_BYTES", 50)
    output = tmp_path / "out"
    with pytest.raises(render.RenderError, match="size limit"):
        render.finish_render(tmp_path, output, records, {}, 4)
    assert not list(output.iterdir())


def test_model_scores_all_windows_before_limiting_descriptions():
    import clip_batch
    import highlight

    class Scores:
        def token_count(self, messages):
            return 100

        def complete(self, messages, schema, budget):
            fields = schema["properties"]["clips"]["items"]["properties"]
            if "score_1" in fields:
                return {name: 99 if "ending" in messages[1]["content"] else 35 for name in fields}
            return {"title": "Title", "reason": "A satisfying resolution."}
    text = "\n".join(f"[{i} - {i+5}] dialogue" for i in range(0, 600, 5)) + " ending"
    picks = highlight.select_highlights(text, Scores(), 30, calls_per_clip=5)
    assert picks[0]["start"] >= 480 and picks[0]["windows_evaluated"] == 3
    assert len(picks) == (clip_batch.MAX_REMOTE_CALLS - 3) // 5
    assert picks[-1]["_shortfall"] == clip_batch.CALL_LIMIT
    picks = highlight.select_highlights(text, Scores(), 30, selection_deadline=0)
    assert len(picks) == 1 and picks[0]["_shortfall"] == clip_batch.TIME_LIMIT


@pytest.mark.parametrize("audio", [False, True])
@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg is required")
def test_real_fourth_clip_decodes_after_archive(tmp_path, source, monkeypatch, audio):
    import workspace_job as job
    import render

    # Only inference is simulated. Keep the CPU encode small and use the repository fixture.
    options = (["-f", "lavfi", "-i", "sine=frequency=440:duration=80", "-vf", "fps=30",
                "-c:v", "libx264", "-threads", "2", "-c:a", "aac"] if audio else ["-c", "copy"])
    subprocess.run(["ffmpeg", "-v", "error", "-stream_loop", "1", "-i", str(AGENT / "fixtures/color-bars.mp4"),
                    *options, "-t", "80", "-y", str(source / "sample.mp4")], check=True)
    monkeypatch.setattr(job, "probe", render.probe)
    output = tmp_path / "out"
    job.process(source, output, None, clips=4, render_height=360, subtitle_mode="off")
    manifest = json.loads((output / "metadata.json").read_text())
    assert manifest["returned_clips"] == 4
    with zipfile.ZipFile(output / manifest["clips_archive"]) as archive:
        assert set(archive.namelist()) == {"clip_4.mp4", "thumbnail_4.jpg", "clip_4.srt"}
        assert b"cue 60" in archive.read("clip_4.srt")
        media = tmp_path / "fourth.mp4"
        media.write_bytes(archive.read("clip_4.mp4"))
        info = render.probe(media)
        assert render.video_stream(info)["width"] == 360
        assert render.duration(info, render.video_stream(info)) == pytest.approx(20, abs=1/30)
        assert any(s["codec_name"] == "aac" for s in info["streams"]) == audio
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(media), "-f", "null", "-"], check=True)
