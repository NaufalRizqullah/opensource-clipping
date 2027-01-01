"""Run in a Linux CPU environment with FFmpeg after the package review."""

from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"
FIXTURE = AGENT / "fixtures" / "color-bars.mp4"


def test_workspace_has_one_quantized_model_and_enforces_disk_budget():
    yaml = pytest.importorskip("yaml")
    install = yaml.safe_load((AGENT / "agent.yaml").read_text(encoding="utf-8"))["workspace"]["install"]
    assert "sh install_qwen.sh" in install and install.rstrip().endswith("sh install_check.sh /opt/osc-llama/Qwen3-4B-Q4_K_M.gguf")
    check = (AGENT / "install_check.sh").read_text(encoding="utf-8")
    assert "TARGET_BYTES=15000000000" in check
    assert 'test "$used" -le "$TARGET_BYTES"' in check
    assert "du -sb --total /opt /usr" in check and 'test "$used" -gt "$model_bytes"' in check
    setup = (AGENT / "install_qwen.sh").read_text(encoding="utf-8")
    assert "Qwen3-4B-Q4_K_M.gguf" in setup and "sha256sum -c" in setup
    assert not any(dep in (install + setup).lower() for dep in ("vllm", "torch", "model.safetensors"))


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    spec = importlib.util.spec_from_file_location("cpu_clip_harness", AGENT / "harness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_supported_video_sources_are_accepted(harness):
    assert harness.requested_video({}) is None
    assert harness.requested_video({"youtube_url": "https://youtu.be/kR8bhkVAgBY"}) == "kR8bhkVAgBY"
    for url in ("file:///tmp/video.mp4", "https://example.org/a", "https://youtube.com/watch?v=INVALID"):
        with pytest.raises(ValueError):
            harness.requested_video({"youtube_url": url})


@pytest.mark.parametrize("params", [{"dynamic_split": "true"}, {"dynamic_split": 1},
                                    {"dynamic_split": True, "ratio": "16:9"}])
def test_invalid_dynamic_split_is_rejected_before_workspace(harness, params):
    with pytest.raises(ValueError, match="dynamic_split"):
        harness.requested_video(params)


@pytest.mark.parametrize("focus", [None, True, {}, {"mode": "off", "turns": []},
                                   {"mode": "switch", "auto": 1}, {"mode": "off", "auto": True},
                                   {"mode": "dim", "auto": True, "turns": []},
                                   {"mode": "switch"}, {"mode": "dim", "turns": []}])
def test_invalid_speaker_focus_is_rejected_before_workspace(harness, focus):
    with pytest.raises(ValueError, match="speaker_focus"):
        harness.requested_video({"speaker_focus": focus})


@pytest.mark.parametrize("hook", [None, {}, {"start": True, "end": 2}, {"start": 2, "end": 2},
                                  {"start": 2, "end": 1}, {"start": 2, "end": 2.001},
                                  {"start": 0, "end": float("inf")}, {"start": 0, "end": 1, "extra": 3}])
def test_rejects_invalid_hook(harness, hook):
    with pytest.raises(ValueError):
        harness.requested_video({"hook": hook})


def test_hook_must_fit_selected_clip(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import render

    monkeypatch.setattr(render, "probe", lambda path: {"streams": [{"index": 0, "codec_type": "video", "duration": 60}]})
    with pytest.raises(render.RenderError, match="duration of clip 2"):
        render.render_interval(FIXTURE, tmp_path, 10, 15, index=2, hook={"start": 4, "end": 6})


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_hook_on_silent_video_preserves_frames_and_applies_glitch_only_at_cut(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    from render import FFMPEG, hook_media_args
    from clip_ranges import hook_timeline

    # Decode the two original intervals separately for a pixel reference. Even
    # stationary bars have small differences between compressed source frames.
    timeline = hook_timeline([{"start": 0.1, "end": 0.4}], 0.4)
    args = hook_media_args(FIXTURE, 1, 0, False, timeline, "scale=160:90")
    data = subprocess.check_output([*FFMPEG, *args, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    frame_size = 160 * 90 * 3
    frames = [data[i:i + frame_size] for i in range(0, len(data), frame_size)]
    assert len(frames) == 9 + 12
    reference = b"".join(subprocess.check_output([
        *FFMPEG, "-ss", str(seek), "-t", str(length), "-i", str(FIXTURE),
        "-vf", "setpts=PTS-STARTPTS,fps=30,scale=160:90", "-frames:v", str(round(length * 30)),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]) for seek, length in ((1.1, 0.3), (1, 0.4)))
    assert len(data) == len(reference)
    changed = [i for i, frame in enumerate(frames) if frame != reference[i * frame_size:(i + 1) * frame_size]]
    assert changed == [5, 6, 7, 8]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_one_frame_hook_after_last_video_timestamp(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    from render import FFMPEG, hook_media_args
    from clip_ranges import hook_timeline

    # The last frame of the 5 fps fixture is still visible at 59.94 s.
    start = 59.94
    timeline = hook_timeline([{"start": start, "end": start + 1 / 30}], 60)
    args = hook_media_args(FIXTURE, 0, 0, False, timeline, "scale=64:36")
    pixels = subprocess.check_output([*FFMPEG, *args, "-frames:v", "2", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    frame_size = 64 * 36 * 3
    first = subprocess.check_output([*FFMPEG, "-i", str(FIXTURE), "-vf", "fps=30,scale=64:36", "-frames:v", "1",
                                     "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    assert len(pixels) == 2 * frame_size
    assert pixels[:frame_size] != first and pixels[frame_size:] == first


def test_normalizes_mixed_range_formats_in_request_order(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    from clip_ranges import normalize_ranges

    assert normalize_ranges([
        {"start": "06:00", "end": "06:45"},
        {"start": 1.5, "end": 12},
        {"start": "01:02:03.5", "end": "01:02:04.25"},
    ]) == [{"start": 360, "end": 405}, {"start": 1.5, "end": 12}, {"start": 3723.5, "end": 3724.25}]


@pytest.mark.parametrize("ranges", [
    [{"start": 0, "end": 1, "title": "  "}], [{"start": 0, "end": 1, "title": "x" * 161}],
    [{"start": 0, "end": 1, "font_style": "unknown"}],
    None, [], {"start": 0, "end": 1}, [{"start": 0, "end": 1}] * 4,
    [{"start": 1}], [{"start": 0, "end": 1, "extra": True}], [{"start": 1, "end": 1}],
    [{"start": 3, "end": 2}], [{"start": -1, "end": 1}], [{"start": False, "end": 1}],
    [{"start": 0, "end": float("inf")}], [{"start": float("nan"), "end": 2}],
    [{"start": "00:60", "end": 120}], [{"start": "01:60:00", "end": 7210}],
    [{"start": "not a time", "end": 1}], [{"start": 0, "end": 1}, None],
])
def test_rejects_invalid_ranges(monkeypatch, ranges):
    monkeypatch.syspath_prepend(str(AGENT))
    from clip_ranges import normalize_ranges

    with pytest.raises(ValueError):
        normalize_ranges(ranges)


def test_media_failure_reports_bounded_stderr_tail(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import render

    command = [sys.executable, "-c",
               "import sys; sys.stderr.write('early diagnostic' + 'x' * 8192 + "
               "'\\nInvalid data found when processing input\\n'); sys.exit(183)"]
    with pytest.raises(render.RenderError) as failure:
        render.run_media(command, "CPU clip encoding")
    message = str(failure.value)
    assert "CPU clip encoding" in message and "183" in message
    assert "Invalid data found when processing input" in message
    assert "early diagnostic" not in message
    assert len(message) < 2200


def test_rejects_attachment_and_youtube_together(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import workspace_job

    source = tmp_path / "input" / "fixtures" / "video.mp4"
    source.parent.mkdir(parents=True)
    source.touch()
    with pytest.raises(workspace_job.RenderError, match="exactly one source"):
        workspace_job.process(tmp_path / "input", tmp_path / "output", "kR8bhkVAgBY")


def test_explicit_range_preserves_legacy_silent_mp4_clip(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import workspace_job

    source = tmp_path / "input" / "fixtures" / "source.mp4"
    source.parent.mkdir(parents=True)
    source.touch()
    calls = []

    def fake_render(local_source, stage, start, end, *, source_offset, index, captions, font_style, thumbnail_title,
                    ratio, watermark, render_height, bgm_mode, hook, face_tracking, dynamic_split, subtitle_mode, **settings):
        assert subtitle_mode == "karaoke"
        assert font_style == "CLASSIC" and thumbnail_title is None and ratio == "9:16" and watermark is None and render_height == 1080
        assert not captions
        assert bgm_mode == "off" and hook is None and face_tracking is False and dynamic_split is False
        calls.append((local_source, start, end, source_offset, index))
        return {}

    monkeypatch.setattr(workspace_job, "probe", lambda path: {"streams": [{"codec_type": "video"}]})
    monkeypatch.setattr(workspace_job, "render_interval", fake_render)
    monkeypatch.setattr(workspace_job, "finish_render", lambda *args: None)
    workspace_job.process(tmp_path / "input", tmp_path / "output", None, ranges=[{"start": 0.2, "end": 59.6}])
    assert calls == [(source, 0.2, 59.6, 0, 1)]


@pytest.mark.parametrize("option", [{"file": "../other.mp4"}, {"file": "a.mov"},
                                    {"file": "extra.mp4", "duration": 2}, {"file": "extra.mp4", "duration": True}])
def test_rejects_invalid_broll(harness, option):
    with pytest.raises(ValueError, match="broll"):
        harness.requested_video({"broll": option})


def test_broll_attachment_must_be_unique(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import workspace_job

    for folder in ("first", "second"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "insert.mp4").touch()
    with pytest.raises(workspace_job.RenderError, match="exactly one MP4 matching broll.file"):
        workspace_job.process(tmp_path, tmp_path / "out", None, broll={"file": "insert.mp4"})


@pytest.mark.parametrize("choice", [0, -1, 17])
def test_qwen_broll_follows_edited_dialogue_or_skips(tmp_path, monkeypatch, choice):
    monkeypatch.syspath_prepend(str(AGENT))
    import workspace_job
    from caption_timing import Cue
    from types import SimpleNamespace

    def worker(args, **kwargs):
        assert args[-1] == "broll"
        assert json.loads(kwargs["input"]) == {"description": "Monitor", "windows": ["lihat monitor"]}
        Path(args[-2]).write_text(json.dumps(choice))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(workspace_job.subprocess, "run", worker)
    args = ([Cue(5, 7, "lihat monitor")], 12, [(30, 60)], {"duration": 4, "description": "Monitor"}, tmp_path)
    if choice == 17:
        with pytest.raises(workspace_job.RenderError, match="invalid B-roll"):
            workspace_job.plan_broll(*args)
    else:
        frame, meta = workspace_job.plan_broll(*args)
        if choice == -1:
            assert frame is None and meta["reason"]
        else:
            assert frame == 120 and meta["dialogue"] == "lihat monitor"


def test_qwen_broll_requires_description_and_dialogue(tmp_path, harness):
    import workspace_job
    with pytest.raises(ValueError, match="description"):
        harness.requested_video({"broll": {"file": "monitor.mp4", "placement": "qwen"}})
    frame, meta = workspace_job.plan_broll([], 40, [], {"duration": 4, "description": "Monitor"}, tmp_path)
    assert frame is None and meta["reason"]


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required")
def test_broll_covers_exact_frames_after_trim_without_importing_audio(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    from caption_timing import Cue
    from render import render_interval

    insert = tmp_path / "red.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=90x160:r=25",
                    "-f", "lavfi", "-i", "sine=f=440", "-t", "3", "-c:v", "mpeg4", str(insert)], check=True)
    result = render_interval(FIXTURE, tmp_path, 1, 8, render_height=360, subtitle_mode="plain",
                             captions=[Cue(2, 6, "Still speaking")], cuts=[(30, 60)],
                             broll_file=insert, broll_duration=3)
    assert not result["has_audio"]
    assert result["broll"] == {"file": "red.mp4", "start_seconds": 1.5, "end_seconds": 4.5}
    assert "00:00:01,000 --> 00:00:05,000" in (tmp_path / "clip.srt").read_text()
    pixels = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / "clip.mp4"), "-an",
                                      "-vf", "scale=8:8", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    top = [pixels[i:i+3] for i in range(0, len(pixels), 8*8*3)]
    assert len(top) == 180
    assert [i for i, (r, g, b) in enumerate(top) if r > 220 and g < 35 and b < 35] == list(range(45, 135))


@pytest.mark.parametrize("quality", [{}, {"watermark": {"text": "OpenSource Clipping", "position": "top-right"}},
                                     {"watermark": {"text": "OpenSource Clipping", "position": "top-right", "opacity": 40}},
                                     {"watermark": {"image": "Logo.png", "position": "top-right", "scale": 3}},
                                     {"watermark": {"text": "OSC", "position": "bottom-left", "padding": 0, "font_size": 32}},
                                     {"watermark": {"image": "Logo.png", "position": "top-right", "scale": 3, "padding": 48}},
                                     {"bgm_mode": "background"}, {"bgm_mode": "ducking"},
                                     {"bgm_mode": "ducking", "bgm_normalize": False},
                                     {"bgm_mode": "background", "bgm_normalize": True, "clips": 2},
                                     {"bgm_mode": "ducking", "bgm_mood": "auto", "clips": 3},
                                     {"bgm_mode": "background", "bgm_mood": "upbeat"},
                                     {"bgm_mode": "ducking", "bgm_track": "the_mountain-epic-mood-129192.mp3",
                                      "bgm_volume_percent": 20, "clips": 3},
                                     {"bgm_volume_percent": 0},
                                     {"broll": {"file": "detail.mp4"}},
                                     {"subtitle_mode": "karaoke"}, {"subtitle_mode": "plain"}, {"subtitle_mode": "off"},
                                     {"advanced_text": True, "advanced_text_hook": False, "typography_plan": []},
                                     {"video_sharpen": True, "edge_glow": True, "edge_glow_mode": "full"},
                                     {"edge_glow": False, "video_sharpen": False},
                                     {"video_crf": 18, "video_preset": "fast", "video_bitrate": "auto",
                                      "video_scale_algo": "lanczos"},
                                     {"video_crf": 0},
                                     {"video_encoder": "nvenc"},
                                     {"silence_trim": True}, {"silence_trim": False}, {"hook_v2": True}, {"hook_v2": False},
                                     pytest.param({"subtitle_source": "whisper", "whisper_model": "small",
                                                   "whisper_device": "cpu"}, id="transcription-whisper"),
                                     pytest.param({"subtitle_source": "youtube"}, id="transcription-youtube"),
                                     pytest.param({"use_dlp_subs": False}, id="transcription-studio-whisper"),
                                     pytest.param({"use_dlp_subs": True}, id="transcription-studio-auto"),
                                     pytest.param({"clips": 1, "use_replay_heatmap": False}, id="replay-disabled"),
                                     pytest.param({"hook_v2": True, "hook_v2_items": 6, "words_per_sub": 15},
                                                  id="manual-caption-hook-limits"),
                                     pytest.param({"clips": 2, "hook_v2": True, "hook_v2_items": 2, "words_per_sub": 1},
                                                  id="auto-caption-hook-limits"),
                                     {"hook": {"start": "00:01.5", "end": 3}},
                                     {"face_tracking": True}, {"face_tracking": False},
                                     {"dynamic_split": True, "track_deadzone": 0.12}, {"dynamic_split": False},
                                     {"speaker_focus": {"mode": "switch", "auto": True}},
                                     {"voiceover": {"mode": "auto", "style": "reaction"}},
                                     {"voiceover": {"mode": "manual", "script": "Halo teman!"}},
                                     {"speaker_focus": {"mode": "switch", "turns": [
                                         {"speaker": "A", "start": 360, "end": 364, "side": "left"}]}},
                                     {"ratio": "16:9", "render_height": 480}, {"source_height": 2160}, {"exact_source_height": True}, {"font_style": "HORMOZI"},
                                     {"render_height": 1440}, {"render_height": 2160}, {"render_height": "source"},
                                     {"clips": 3, "source_height": 1080, "exact_source_height": True}])
def test_harness_calls_workspace_and_propagates_failed_render(tmp_path, monkeypatch, harness, quality):
    monkeypatch.setenv("STARWISH_MCP_URL", "https://example.invalid")
    monkeypatch.setenv("STARWISH_MCP_TOKEN", "test")
    workspace = harness.Workspace()
    calls = []
    result = {"content": [{"type": "text", "text": "STARWISH_CPU_CLIP_COMPLETE"}]}
    responses = {"initialize": {"protocolVersion": "2025-06-18"}, "notifications/initialized": None,
                 "tools/list": {"tools": [{"name": "run_command"},
                            {"name": "youtube-source", "inputSchema": {"properties": {"action": {}, "params": {}}}}]}, "tools/call": result}

    def fake_rpc(method, params, **kwargs):
        calls.append((method, params))
        return responses[method]

    request = tmp_path / "request.json"
    mode = {} if "clips" in quality else {"ranges": [{"start": "06:00", "end": "06:45"}]}
    if "font_style" in quality:
        mode["ranges"][0].update(title="Saved Qwen title", font_style="CINEMATIC")
    request.write_text(json.dumps({"params": {**quality, **mode, "youtube_url": "https://youtu.be/kR8bhkVAgBY",
                                              "subtitle_language": "en"}}),
                       encoding="utf-8")
    monkeypatch.setenv("STARWISH_REQUEST_FILE", str(request))
    monkeypatch.setattr(workspace, "rpc", fake_rpc)
    monkeypatch.setattr(harness, "Workspace", lambda: workspace)
    harness.main()
    assert [method for method, _ in calls] == [*responses, "tools/call"]
    skip = quality.get("subtitle_source") == "whisper" or quality.get("use_dlp_subs") is False
    assert calls[-2][1] == {"name": "youtube-source", "arguments": {
        "action": "download", "params": {"video_id": "kR8bhkVAgBY", "language": "skip" if skip else "en",
                                         "source_height": str(quality.get("source_height", 1080)),
                                         "height_mode": "exact" if quality.get("exact_source_height") else "up-to",
                                         "replay_mode": "auto" if "clips" in quality and quality.get("use_replay_heatmap", True) else "off"}}}
    assert calls[0][1]["clientInfo"]["name"] == "opensource-clipping"
    call = calls[-1][1]
    assert call["name"] == "run_command"
    assert harness.WORKSPACE_COMMAND in call["arguments"]["command"]
    selection = {"clips": quality["clips"]} if "clips" in quality else {"ranges": [{"start": 360, "end": 405}]}
    if "broll" in quality:
        selection["broll"] = {"file": "detail.mp4", "duration": 4}
    if "subtitle_mode" in quality:
        selection["subtitle_mode"] = quality["subtitle_mode"]
    if "use_dlp_subs" in quality:
        selection["subtitle_source"] = "auto" if quality["use_dlp_subs"] else "whisper"
    for key in ("voiceover", "speaker_focus", "bgm_mode", "bgm_track", "bgm_mood", "bgm_volume_percent", "bgm_normalize",
                "subtitle_source", "whisper_device", "whisper_model",
                "advanced_text", "advanced_text_hook", "typography_plan", "words_per_sub", "hook_v2_items",
                "video_sharpen", "edge_glow", "edge_glow_mode",
                "video_encoder", "video_crf", "video_preset", "video_bitrate", "video_scale_algo"):
        if key in quality:
            selection[key] = quality[key]
    if "silence_trim" in quality:
        selection["silence_trim"] = quality["silence_trim"]
    if "hook_v2" in quality:
        selection["hook_v2"] = quality["hook_v2"]
    if "face_tracking" in quality:
        selection["face_tracking"] = quality["face_tracking"]
    if "track_deadzone" in quality:
        selection["track_deadzone"] = quality["track_deadzone"]
    if "dynamic_split" in quality:
        selection["dynamic_split"] = quality["dynamic_split"]
    if "hook" in quality:
        selection["hook"] = {"start": 1.5, "end": 3}
    if "watermark" in quality:
        selection["watermark"] = {"opacity": 70, **quality["watermark"]}
    if "render_height" in quality:
        selection["render_height"] = quality["render_height"]
    if "ratio" in quality:
        selection["ratio"] = quality["ratio"]
    if "font_style" in quality:
        selection["font_style"] = "HORMOZI"
        selection["ranges"][0].update(title="Saved Qwen title", font_style="CINEMATIC")
    assert json.loads(call["arguments"]["stdin"]) == {"video_id": "kR8bhkVAgBY", "subtitle_language": "en", **selection}
    result["isError"] = True
    with pytest.raises(RuntimeError, match="render did not finish"):
        workspace.render(None)


@pytest.mark.parametrize(("states", "success"), [
    (["running", "exit=0"], True), (["exit=1"], False), ([""], False),
    (["unrecognized"], False), (["running selecting"] * 10 + ["running render-3", "exit=0"], True),
    (["running render-1", "running social-metadata", "exit=0"], True),
    (["running"] * 12, False),
])
def test_workspace_checks_same_render_after_malformed_relay(monkeypatch, harness, states, success):
    monkeypatch.setenv("STARWISH_MCP_URL", "https://example.invalid")
    monkeypatch.setenv("STARWISH_MCP_TOKEN", "test")
    workspace = harness.Workspace()
    commands = []
    elapsed = [0]
    monkeypatch.setattr(harness, "WORKSPACE_TIMEOUT", 240)
    receipts = iter(states)
    monkeypatch.setattr(harness.time, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(harness.time, "sleep", lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds))

    def fake_rpc(method, params, **kwargs):
        if method == "initialize":
            return {"protocolVersion": "2025-06-18"}
        if method == "notifications/initialized":
            return
        if method == "tools/list":
            return {"tools": [{"name": "run_command"}]}
        command = params["arguments"]["command"]
        commands.append(command)
        if len(commands) == 1:
            elapsed[0] += 130  # A long-running render has already lost its initial relay.
            return {"isError": True, "content": [{"type": "text", "text":
                "Tool error (relay.malformed): The tool server sent a malformed answer."}]}
        state = next(receipts)
        response = {"exit_code": 0 if state else 1, "stdout": state + "\n"}
        return {"content": [{"type": "text", "text": json.dumps(response)}]}

    monkeypatch.setattr(workspace, "rpc", fake_rpc)
    if success:
        workspace.render(None)
    else:
        with pytest.raises(RuntimeError, match="relay.malformed"):
            workspace.render(None)
    assert len(commands) >= 2
    check, = set(commands[1:])
    assert check.startswith("cat /tmp/osc-render-")
    assert check.removeprefix("cat ") in commands[0]
    assert sum(harness.WORKSPACE_COMMAND in command for command in commands) == 1


@pytest.mark.parametrize("ratio", ["square", None, 1, []])
def test_invalid_ratio_rejected_before_downloading(harness, ratio):
    with pytest.raises(ValueError, match="ratio"):
        harness.requested_video({"youtube_url": "https://youtu.be/mewsIHj4xmw", "ratio": ratio})


@pytest.mark.parametrize("height", [None, True, 1080.0, "720", "max", 1441, 0])
def test_invalid_render_height_rejected_before_downloading(harness, height):
    with pytest.raises(ValueError, match="render_height"):
        harness.requested_video({"youtube_url": "https://youtu.be/mewsIHj4xmw", "render_height": height})


@pytest.mark.parametrize("mode", [None, True, "", "random"])
def test_rejects_invalid_bgm_before_download(harness, mode):
    with pytest.raises(ValueError, match="bgm_mode"):
        harness.requested_video({"bgm_mode": mode})


@pytest.mark.parametrize("key,value", [
    ("bgm_track", "../demo.mp3"), ("bgm_track", "https://example.org/song.mp3"),
    ("bgm_track", "chill/alex-morgan-background-music-545525.mp3"), ("bgm_track", None),
    ("bgm_track", []), ("bgm_volume_percent", True), ("bgm_volume_percent", "20"),
    ("bgm_volume_percent", 0.2), ("bgm_volume_percent", None),
    ("bgm_volume_percent", -1), ("bgm_volume_percent", 101),
    ("bgm_normalize", 1), ("bgm_normalize", "false"), ("bgm_normalize", None),
])
def test_invalid_music_settings_fail_before_download(harness, key, value):
    with pytest.raises(ValueError, match=key):
        harness.requested_video({"youtube_url": "https://youtu.be/D5MnF6tq8ao", key: value})


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_studio_track_and_volume_affect_mix(monkeypatch):
    from array import array

    monkeypatch.syspath_prepend(str(AGENT))
    from bgm import BGM_TRACK, music_input_and_filter

    jazz = "alex-morgan-peaceful-cafe-jazz-relaxing-coffee-shop-541031.mp3"

    def music(track, percent):
        options = music_input_and_filter("background", False, 2, track, percent)
        return array("f", subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "anullsrc=d=2",
            *options, "-t", "2", "-map", "[a_out]", "-ac", "1", "-ar", "8000", "-f", "f32le", "-",
        ]))

    quiet, loud = music(jazz, 20), music(jazz, 100)
    assert len(quiet) == len(loud) == 16000
    assert max(quiet) > 0 and max(loud) == pytest.approx(5 * max(quiet), rel=0.001)
    assert quiet != music(BGM_TRACK, 20)
    defaults = music_input_and_filter("ducking", True, 2)
    assert Path(defaults[defaults.index("-i") + 1]).name == BGM_TRACK
    assert "volume=0.25[bgm]" in defaults[-1] and "sidechaincompress" in defaults[-1]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
@pytest.mark.parametrize("has_audio", [False, True])
def test_background_and_ducking_use_same_track_and_duration(monkeypatch, has_audio):
    monkeypatch.syspath_prepend(str(AGENT))
    from bgm import music_input_and_filter

    samples = []
    for mode in ("background", "ducking"):
        options = music_input_and_filter(mode, has_audio, 1)
        # Loud source audio must activate the sidechain compressor.
        samples.append(subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "aevalsrc=0.5*sin(440*2*PI*t):d=1",
            *options, "-t", "1", "-map", "[a_out]", "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
        ]))
    assert len(samples[0]) == len(samples[1]) == 16000
    assert (samples[0] != samples[1]) == has_audio


@pytest.mark.parametrize("value", [None, {}, {"text": " "}, {"text": "one\ntwo"}, {"text": "x" * 81},
                                   {"text": "ok", "position": "outside"}, {"text": "ok", "image": "x"}])
def test_invalid_watermark_rejected_before_download(harness, value):
    with pytest.raises(ValueError, match="watermark"):
        harness.requested_video({"youtube_url": "https://youtu.be/mewsIHj4xmw", "watermark": value})


@pytest.mark.parametrize("opacity", [0, 101, -1, True, 40.5, "40", None])
def test_invalid_watermark_opacity_rejected(harness, opacity):
    with pytest.raises(ValueError, match=r"watermark\.opacity"):
        harness.requested_video({"watermark": {"text": "example", "opacity": opacity}})


@pytest.mark.parametrize("field,bad", [
    ("padding", -1), ("padding", True), ("padding", 1.5), ("padding", 180),
    ("font_size", -1), ("font_size", False), ("font_size", "24"), ("font_size", None),
])
def test_watermark_sizes_rejected_before_download(harness, field, bad):
    with pytest.raises(ValueError, match="watermark." + field):
        harness.requested_video({"youtube_url": "https://youtu.be/mewsIHj4xmw", "render_height": 360,
                                 "watermark": {"text": "OSC", field: bad}})


def test_watermark_auto_size_and_explicit_pixels(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    from watermark import drawtext_filter, normalize_watermark

    def make_filter(**options):
        mark = normalize_watermark({"text": "OSC", **options}, short_edge=360)
        return drawtext_filter(mark, tmp_path, 360, 640)

    assert make_filter() == make_filter(font_size=0)
    assert "fontsize=19:" in make_filter() and "x=w-tw-7:y=7" in make_filter()
    flush = make_filter(padding=0, font_size=32, position="bottom-left")
    assert "fontsize=32:" in flush and "x=0:y=h-th-0" in flush
    centered = make_filter(padding=20, position="center")
    assert "x=(w-tw)/2:y=(h-th)/2" in centered
    assert "fontsize=80:" in make_filter(padding=30, font_size=1000)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
@pytest.mark.parametrize("settings,expected", [({}, 178), ({"opacity": 40}, 102)])
def test_watermark_pixels_match_opacity(tmp_path, monkeypatch, settings, expected):
    monkeypatch.syspath_prepend(str(AGENT))
    from watermark import drawtext_filter, normalize_watermark

    watermark = normalize_watermark({"text": "OpenSource Clipping", **settings})
    vf = drawtext_filter(watermark, tmp_path, 1280, 720)
    pixels = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=black:s=1280x720,format=rgb24",
        "-vf", vf, "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], cwd=tmp_path)
    # Solid white glyphs over black reach opacity * 255. Allow one rounding level.
    assert abs(max(pixels) - expected) <= 1


@pytest.mark.parametrize("enabled,settings,colors", [
    (False, {}, None),
    (True, {}, "white@0.7:borderw=1:bordercolor=black@0.5:"),
    (True, {"opacity": 40}, "white@0.4:borderw=1:bordercolor=black@0.285714:"),
    (True, {"opacity": 1}, "white@0.01:borderw=1:bordercolor=black@0.00714286:"),
    (True, {"opacity": 100}, "white@1:borderw=1:bordercolor=black@0.714286:"),
])
def test_render_seeks_in_section_using_absolute_timestamps(tmp_path, monkeypatch, enabled, settings, colors):
    monkeypatch.syspath_prepend(str(AGENT))
    import render

    source = tmp_path / "section.mp4"
    source.touch()
    monkeypatch.setattr(render, "probe", lambda path: {"streams": [
        {"index": 0, "codec_type": "video", "duration": "55"},
        {"index": 1, "codec_type": "audio", "duration": "55"},
    ]})
    commands = []

    def intercept(command, stage, *, cwd=None):
        commands.append(command)
        assert cwd == (tmp_path if enabled else None)
        raise render.RenderError("Intercepted before encoding")

    monkeypatch.setattr(render, "run_media", intercept)
    text = "Channel's 100%: %{pts}, [brackets]"
    watermark = {"text": text, **settings} if enabled else None
    with pytest.raises(render.RenderError, match="Intercepted before encoding"):
        render.render_interval(source, tmp_path, 360, 405, source_offset=355, watermark=watermark)
    command, = commands
    assert float(command[command.index("-ss") + 1]) == 5
    assert float(command[command.index("-t") + 1]) == 45
    vf = command[command.index("-vf") + 1]
    assert ("drawtext=" in vf) == enabled
    if enabled:
        assert colors in vf
        assert "expansion=none" in vf and "x=w-tw-22:y=22" in vf and text not in vf
        assert (tmp_path / "watermark.txt").read_text(encoding="utf-8") == text


@pytest.mark.parametrize("value", [None, False, "OFF", "unknown", {}])
def test_invalid_subtitle_mode_rejected_before_download(harness, value):
    with pytest.raises(ValueError, match="subtitle_mode"):
        harness.requested_video({"youtube_url": "https://youtu.be/kR8bhkVAgBY", "subtitle_mode": value})


@pytest.mark.parametrize("mode", ["karaoke", "plain", "off"])
def test_render_modes_keep_hook_srt_and_conditionally_burn_captions(tmp_path, monkeypatch, mode):
    monkeypatch.syspath_prepend(str(AGENT))
    from caption_timing import Cue, Word
    import render

    source = tmp_path / "source.mp4"
    source.touch()
    monkeypatch.setattr(render, "probe", lambda path: {"streams": [{"index": 0, "codec_type": "video", "duration": "4"}]})
    command = []

    def intercept(args, stage, **options):
        command.extend(args)
        raise render.RenderError("Intercepted encoding")

    monkeypatch.setattr(render, "run_media", intercept)
    cue = Cue(1, 2, "dialogue", (Word(1, 2, "dialogue"),))
    with pytest.raises(render.RenderError, match="Intercepted encoding"):
        render.render_interval(source, tmp_path, 0, 4, captions=[cue], hook={"start": 1, "end": 2}, subtitle_mode=mode)
    srt = (tmp_path / "clip.srt").read_text(encoding="utf-8")
    assert srt.count("dialogue") == 2 and "00:00:02,000 --> 00:00:03,000" in srt
    assert ("ass=filename=clip.ass" in command[command.index("-filter_complex") + 1]) == (mode != "off")


@pytest.mark.parametrize("caption_source", ["youtube_manual", "whisper_cpu", "whisper_cuda"])
def test_youtube_job_transcribes_once_and_rebases_each_clip(tmp_path, monkeypatch, caption_source):
    monkeypatch.syspath_prepend(str(AGENT))
    import workspace_job
    from caption_timing import Cue, Word, write_captions

    rendered = []
    starts = (360, 1023, 2040)
    speech = [Cue(s + 1, s + 2, f"word{i}", (Word(s + 1, s + 2, f"word{i}"),))
              for i, s in enumerate(starts)]
    transcribed = []
    output = tmp_path / "output"
    source_dir = tmp_path / "tool-output" / "download"
    source_dir.mkdir(parents=True)
    media = source_dir / "kR8bhkVAgBY.mp4"
    media.touch()
    monkeypatch.setattr(workspace_job, "TOOL_OUTPUT", source_dir.parent)
    if caption_source == "youtube_manual":
        (source_dir / "captions.json").write_text(json.dumps({
            "cues": [asdict(cue) for cue in speech], "language": "en", "source": caption_source}))
    monkeypatch.setattr(workspace_job, "probe", lambda path: {"streams": [{"codec_type": "audio"}]})

    def fake_transcribe(model, path, stage, language, **kwargs):
        assert path == media and not kwargs
        model.source = caption_source
        transcribed.append((path.name, language))
        return speech, "en"

    def fake_render(source, stage, start, end, *, source_offset, index, captions, font_style, thumbnail_title,
                    face_tracking, dynamic_split, track_deadzone, subtitle_mode, **settings):
        assert subtitle_mode == "off"
        assert dynamic_split is True and face_tracking is False and track_deadzone == 0.12
        assert settings["speaker_focus"] == focus
        assert font_style == ("CINEMATIC" if index == 2 else "HORMOZI")
        assert thumbnail_title == f"Saved title {index}"
        assert source.is_file()
        rendered.append((start, end, source_offset, index))
        cue, = captions
        assert (cue.start, cue.end, cue.text) == (1, 2, f"word{index - 1}")
        assert (cue.words[0].start, cue.words[0].end) == (1, 2)
        filename = "clip" if index == 1 else f"clip_{index}"
        for ext in (".mp4", ".jpg"):
            (stage / (filename + ext)).touch()
        write_captions(captions, stage / (filename + ".srt"), stage / (filename + ".ass"), subtitle_mode=subtitle_mode)
        return {"video": filename + ".mp4", "thumbnail": filename + ".jpg", "subtitle": filename + ".srt",
                "word_timed_cues": sum(bool(c.words) for c in captions)}

    monkeypatch.setattr(workspace_job, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(workspace_job, "render_interval", fake_render)
    ranges = [{"start": s, "end": s + 45, "title": f"Saved title {i}"} for i, s in enumerate(starts, 1)]
    ranges[1]["font_style"] = "CINEMATIC"
    focus = {"mode": "dim", "turns": [{"speaker": "A", "start": starts[0], "end": starts[0]+4, "side": "left"}]}
    workspace_job.process(tmp_path / "input", output, "kR8bhkVAgBY", ranges,
                          subtitle_language="en", font_style="HORMOZI", dynamic_split=True, track_deadzone=0.12,
                          subtitle_mode="off", speaker_focus=focus, hook_v2_items=6)
    assert transcribed == ([] if caption_source == "youtube_manual" else [(media.name, "en")])
    assert rendered == [(s, s + 45, 0, i) for i, s in enumerate(starts, 1)]
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    transcript = json.loads((output / metadata["transcript"]).read_text(encoding="utf-8"))
    assert transcript["source"] == caption_source and transcript["coverage"] == "full_source"
    assert [cue["start"] for cue in transcript["cues"]] == [s + 1 for s in starts]
    for clip in metadata["clips"]:
        assert "hook_v2" not in clip
        assert (clip["caption_source"], clip["caption_language"], clip["word_timed_cues"]) == (caption_source, "en", 1)
        assert "00:00:01,000 --> 00:00:02,000" in (output / clip["subtitle"]).read_text()


def test_caption_gap_uses_clip_whisper_and_absolute_transcript(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import workspace_job
    from caption_timing import Cue, Word

    source_dir = tmp_path / "tool-output" / "download"
    source_dir.mkdir(parents=True)
    (source_dir / "kR8bhkVAgBY.mp4").touch()
    (source_dir / "captions.json").write_text(json.dumps({
        "language": "en", "source": "youtube_auto", "cues": [asdict(Cue(1, 2, "Introduction"))]}))
    monkeypatch.setattr(workspace_job, "TOOL_OUTPUT", source_dir.parent)
    monkeypatch.setattr(workspace_job, "probe", lambda path: {"streams": [{"codec_type": "audio"}]})

    cue = Cue(4, 5, "hello", (Word(4, 5, "hello"),))

    def transcribe(model, path, stage, language, *, local_start, length):
        assert path.is_file()
        assert (model.model_name, model.device) == ("small", "cpu")
        assert (local_start, length) == (360, 45)
        model.source = "whisper_cpu"
        model.runtime = {"whisper_model": "small", "whisper_device": "cpu", "whisper_compute_type": "int8"}
        return [cue], "en"

    def fake_render(path, stage, start, end, *, captions, **settings):
        assert captions == [cue]
        return {}

    saved = []
    monkeypatch.setattr(workspace_job, "transcribe_audio", transcribe)
    monkeypatch.setattr(workspace_job, "render_interval", fake_render)
    monkeypatch.setattr(workspace_job, "finish_render", lambda stage, output, clips, transcript, requested: saved.append((clips, transcript)))
    workspace_job.process(tmp_path / "input", tmp_path / "output", "kR8bhkVAgBY", [{"start": 360, "end": 405}],
                          whisper_model="small", whisper_device="cpu")
    (clip,), transcript = saved[0]
    assert clip["caption_source"] == "whisper_cpu" and clip["whisper_device"] == "cpu"
    assert transcript["coverage"] == "full_source"
    assert "whisper_model" not in transcript
    supplement, = transcript["supplements"]
    assert supplement["source"] == "whisper_cpu" and supplement["whisper_model"] == "small"
    word = supplement["cues"][0]["words"][0]
    assert (word["start"], word["end"]) == (364, 365)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg is required")
def test_three_requested_clips_and_metadata_preserve_order(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import workspace_job

    input_dir = tmp_path / "input"
    nested = input_dir / "fixtures"
    nested.mkdir(parents=True)
    shutil.copyfile(FIXTURE, nested / "source.mp4")
    output = tmp_path / "output"
    ranges = [{"start": 57, "end": 58.4}, {"start": 0.2, "end": 1.2}, {"start": 30, "end": 31.6}]
    workspace_job.process(input_dir, output, None, ranges)
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    records = metadata["clips"]
    assert len(records) == len(ranges)
    assert metadata["start_seconds"] == records[0]["start_seconds"]
    assert metadata["end_seconds"] == records[0]["end_seconds"]
    assert metadata["video"] == records[0]["video"]
    filenames = {"metadata.json", "transcript.json"}
    assert metadata["transcript"] == "transcript.json"
    assert json.loads((output / "transcript.json").read_text(encoding="utf-8"))["cues"] == []
    for record, interval, suffix in zip(records, ranges, ("", "_2", "_3")):
        assert (record["start_seconds"], record["end_seconds"]) == (interval["start"], interval["end"])
        assert record["duration_seconds"] == pytest.approx(interval["end"] - interval["start"], abs=0.1)
        assert (record["video"], record["thumbnail"]) == (f"clip{suffix}.mp4", f"thumbnail{suffix}.jpg")
        filenames.update((record["video"], record["thumbnail"]))
        assert (output / record["video"]).stat().st_size > 0
        assert (output / record["thumbnail"]).read_bytes().startswith(b"\xff\xd8")
    assert {p.name for p in output.iterdir()} == filenames


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg is required")
def test_error_in_later_range_cannot_deliver_partial_results(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import workspace_job

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    shutil.copyfile(FIXTURE, input_dir / "source.mp4")
    output = tmp_path / "output"
    ranges = [{"start": 0, "end": 1}, {"start": 59, "end": 62}]
    with pytest.raises(workspace_job.RenderError):
        workspace_job.process(input_dir, output, None, ranges)
    assert not output.exists() or not any(output.iterdir())


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg is required")
@pytest.mark.parametrize("normalize", [True, False])
def test_bgm_cli_requires_normalization_unless_disabled(tmp_path, normalize):
    source = tmp_path / "voice.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(FIXTURE), "-f", "lavfi",
                    "-i", "sine=frequency=550:duration=2", "-t", "2", "-c:v", "copy",
                    "-c:a", "aac", str(source)], check=True)
    output = tmp_path / "out"
    cmd = [sys.executable, str(AGENT / "render.py"), "--input", str(source), "--output-dir", str(output),
           "--start", "0", "--end", "1.8", "--render-height", "360", "--bgm-mode", "ducking",
           "--bgm-volume-percent", "20"]
    if not normalize:
        cmd.append("--no-bgm-normalize")
    subprocess.run(cmd, check=True)
    record = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert record["bgm_normalize"] is normalize
    if normalize:
        assert record["bgm_loudness"]["gain_db"] == pytest.approx(4.44, abs=0.1)
        assert record["bgm_loudness"]["output_lufs"] > -70
    else:
        assert "bgm_loudness" not in record


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg is required")
@pytest.mark.parametrize("mode,percent,has_audio", [(None, 20, False), ("ducking", 0, False),
                                                     ("background", 20, True)])
def test_bgm_cli_requires_enabled_mode_and_positive_volume(tmp_path, mode, percent, has_audio):
    track = "the_mountain-epic-mood-129192.mp3"
    output = tmp_path / "out"
    cmd = [sys.executable, str(AGENT / "render.py"), "--input", str(FIXTURE), "--output-dir", str(output),
           "--render-height", "360", "--start", "0", "--end", "1", "--bgm-track", track,
           "--bgm-volume-percent", str(percent)]
    if mode:
        cmd.extend(["--bgm-mode", mode])
    subprocess.run(cmd, check=True)
    record = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert record["has_audio"] is has_audio and record["bgm_mode"] == (mode or "off")
    assert record["bgm_normalize"] is True
    if has_audio:
        assert record["bgm_loudness"] == {"skipped": "no_source_audio"}
    else:
        assert "bgm_loudness" not in record
    if mode:
        assert record["bgm_track"] == track and record["bgm_volume_percent"] == percent
        assert record["bgm_volume"] == percent / 100


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg is required")
@pytest.mark.parametrize("with_audio,ratio,render_height,size", [
    (False, None, None, (1080, 1920)), (True, "16:9", 480, (854, 480)),
])
def test_render_outputs_and_preserves_audio(tmp_path, with_audio, ratio, render_height, size):
    source = FIXTURE
    if with_audio:
        source = tmp_path / "audio.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(FIXTURE),
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=60",
                        "-c:v", "copy", "-c:a", "aac", "-shortest", str(source)], check=True)
    output = tmp_path / "output"
    cmd = [sys.executable, str(AGENT / "render.py"), "--input", str(source),
           "--output-dir", str(output), "--start", "0.2", "--end", "1.6"]
    if render_height:
        cmd.extend(["--render-height", str(render_height)])
    if ratio:
        cmd.extend(["--ratio", ratio])
    if with_audio:
        cmd.extend(["--watermark-text", "OpenSource Clipping", "--watermark-opacity", "40",
                    "--watermark-padding", "24", "--watermark-font-size", "22",
                    "--video-crf", "24", "--video-preset", "fast", "--video-scale-algo", "area",
                    "--video-bitrate", "1500k"])
    subprocess.run(cmd, check=True)
    assert {p.name for p in output.iterdir()} == {"clip.mp4", "metadata.json", "thumbnail.jpg"}
    record = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    if with_audio:
        assert record["watermark"] == {"text": "OpenSource Clipping", "position": "top-right",
                                        "opacity": 40, "padding": 24, "font_size": 22}
        assert record["video_crf"] == 24 and record["video_preset"] == "fast"
        assert record["video_scale_algo"] == "area" and record["video_maxrate"] == "1500k"
    else:
        assert record["video_crf"] == 20 and record["video_preset"] == "veryfast"
        assert record["video_scale_algo"] == "auto" and record["video_maxrate"] is None
    assert record["render_height"] == (render_height or 1080)
    assert (record["width"], record["height"]) == size
    assert record["ratio"] == (ratio or "9:16") and record["has_audio"] == with_audio
    assert record["duration_seconds"] == pytest.approx(1.4, abs=0.1)
    assert (output / "thumbnail.jpg").read_bytes().startswith(b"\xff\xd8")
    assert subprocess.run(cmd).returncode != 0


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe is required")
def test_refuses_missing_footage(tmp_path):
    output = tmp_path / "output"
    result = subprocess.run([sys.executable, str(AGENT / "render.py"), "--input", str(FIXTURE),
                             "--output-dir", str(output), "--end", "61"])
    assert result.returncode != 0
    assert not output.exists() or not any(output.iterdir())
