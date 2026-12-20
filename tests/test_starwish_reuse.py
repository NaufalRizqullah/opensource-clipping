"""Saved edits must be sufficient for a fresh render without speech or text models."""

import json
from pathlib import Path

import pytest


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"


@pytest.fixture
def replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))
    import workspace_job

    def forbidden(*args, **kwargs):
        pytest.fail("Replay must not start a fresh analysis")

    monkeypatch.setattr(workspace_job, "process", forbidden)
    root = tmp_path / "in"
    root.mkdir()
    (root / "source.mp4").touch()
    cue = {"start": 11, "end": 12, "text": "Halo"}
    transcript = {"coverage": "full_source", "timebase": "absolute_source_seconds",
                  "cues": [{**cue, "words": [cue]}], "supplements": []}
    clip = {"start_seconds": 10, "end_seconds": 50, "font_style": "HORMOZI",
            "subtitle_mode": "plain", "dynamic_split": True, "caption_count": 1}
    metadata = {"clips": [clip]}

    def run(**params):
        (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        (root / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")
        workspace_job.run_job(root, tmp_path / "out", {"video_id": None, "reuse": True, **params})
        return json.loads((tmp_path / "out/metadata.json").read_text(encoding="utf-8"))

    return root, metadata, transcript, run


def test_replay_large_automatic_selection_rebuilds_archive(replay, monkeypatch):
    import clip_batch
    import reuse
    import zipfile

    root, metadata, transcript, run = replay
    metadata.update(requested_clips=30, returned_clips=5, shortfall_reason=clip_batch.TIME_LIMIT)
    metadata["clips"] = [dict(metadata["clips"][0], rank=i, selection_mode="automatic",
                              start_seconds=10 + 40 * i, end_seconds=50 + 40 * i,
                              caption_count=0) for i in range(1, 6)]

    def render(source, stage, start, end, *, index, **kwargs):
        name = f"clip_{index}.mp4" if index > 1 else "clip.mp4"
        (stage / name).write_bytes(b"replayed")
        return {"video": name, "caption_count": 0}

    monkeypatch.setattr(reuse, "render_interval", render)
    result = run()
    assert result["returned_clips"] == 5 and result["shortfall_reason"] == clip_batch.TIME_LIMIT
    with zipfile.ZipFile(root.parent / "out" / result["clips_archive"]) as archive:
        assert archive.namelist() == ["clip_4.mp4", "clip_5.mp4"]
        assert archive.read("clip_5.mp4") == b"replayed"


@pytest.mark.parametrize("style", ["CINEMATIC", "DEFAULT", "STORYTELLER"])
def test_replay_restores_hooks_cuts_and_insert_without_inference(replay, monkeypatch, style):
    import reuse

    root, metadata, transcript, run = replay
    (root / "monitor.mp4").touch()
    clip = metadata["clips"][0]
    clip.update(hook_v2={"items": [{"start": 0, "end": 3.4}, {"start": 6.7, "end": 347/30}]},
                broll={"file": "monitor.mp4", "start_seconds": 787/30, "end_seconds": 907/30,
                       "placement": "qwen", "applied": True, "dialogue": "IGD"},
                silence_trim=True, keep_segments=[{"start_time": 10, "end_time": 14},
                                                  {"start_time": 15, "end_time": 50}],
                caption_count=2, video="ignored.mp4", source_platform="tiktok",
                caption_source="whisper_cpu", subtitle_source="auto",
                whisper_model="small", whisper_device="cpu", whisper_compute_type="int8")

    def render(source, stage, start, end, **kwargs):
        assert source == root / "source.mp4" and (start, end) == (10, 50)
        assert kwargs["font_style"] == style and kwargs["subtitle_mode"] == "plain"
        assert kwargs["dynamic_split"] and kwargs["captions"][0].words[0].start == 1
        assert kwargs["micro_hooks"] == clip["hook_v2"]["items"]
        assert kwargs["cuts"] == [(120, 150)]
        assert kwargs["broll_file"] == root / "monitor.mp4"
        assert kwargs["broll_start_frame"] == 531 and kwargs["broll_duration"] == 4
        (stage / "clip.mp4").touch()
        return {"video": "clip.mp4", "caption_count": 2, "font_style": kwargs["font_style"]}

    monkeypatch.setattr(reuse, "render_interval", render)
    result = run(font_style=style)
    assert result["analysis_reused"] and result["caption_source"] == "whisper_cpu"
    assert result["source_platform"] == "tiktok"
    assert (result["subtitle_source"], result["whisper_model"], result["whisper_device"],
            result["whisper_compute_type"]) == ("auto", "small", "cpu", "int8")
    assert result["video"] == "clip.mp4" and result["font_style"] == style
    assert result["hook_v2"] == clip["hook_v2"] and result["broll"] == clip["broll"]
    assert json.loads((root.parent / "out/transcript.json").read_text()) == transcript


@pytest.mark.parametrize("overrides,size", [({}, 6), ({"words_per_sub": 1}, 1)])
def test_replay_regroups_captions_without_reselecting_six_hooks(replay, monkeypatch, overrides, size):
    import reuse

    _, metadata, transcript, run = replay
    items = [{"start": i * 5, "end": i * 5 + 3} for i in range(6)]
    clip = metadata["clips"][0]
    clip.update(words_per_sub=6, caption_count=2, hook_v2={"requested_items": 6, "returned_items": 6, "items": items})
    words = [{"start": 11 + i / 4, "end": 11 + (i + 1) / 4, "text": str(i)} for i in range(6)]
    transcript["cues"] = [{"start": 11, "end": 12.5, "text": "0 1 2 3 4 5", "words": words}]

    def render(source, stage, start, end, **settings):
        assert settings["words_per_sub"] == size
        assert [len(c.words) for c in settings["captions"]] == [size] * (6 // size)
        assert settings["micro_hooks"] == items
        (stage / "clip.mp4").touch()
        return {"video": "clip.mp4", "caption_count": 2 * len(settings["captions"]), "words_per_sub": size}

    monkeypatch.setattr(reuse, "render_interval", render)
    result = run(**overrides)
    assert result["caption_count"] == 12 // size
    assert result["words_per_sub"] == size and result["hook_v2"] == clip["hook_v2"]


def test_replay_validates_saved_speaker_turns_and_can_disable_them(replay, monkeypatch):
    import reuse

    _, metadata, _, run = replay
    clip = metadata["clips"][0]
    clip["speaker_focus"] = {"mode": "switch", "turns": [
        {"speaker": "A", "side": "right", "start": 11, "end": 12}]}
    with pytest.raises(ValueError, match="9:16"):
        run(ratio="16:9", dynamic_split=False)

    def render(source, stage, start, end, **kwargs):
        assert kwargs["speaker_focus"] == {"mode": "off"}
        (stage / "clip.mp4").touch()
        return {"video": "clip.mp4", "caption_count": 1}

    monkeypatch.setattr(reuse, "render_interval", render)
    assert run(speaker_focus={"mode": "off"})["analysis_reused"]


def test_replay_uses_resolved_automatic_speaker_turns(replay, monkeypatch):
    import reuse

    _, metadata, _, run = replay
    clip = metadata["clips"][0]
    focus = {"mode": "dim", "turns": [{"start": 11, "end": 12, "speaker": "A", "side": "left"}]}
    clip.update(speaker_focus=focus, speaker_turns_source="auto", diarization={"matched_intervals": 1})

    def render(source, stage, start, end, **kwargs):
        assert kwargs["speaker_focus"] == focus
        (stage / "clip.mp4").touch()
        return {"video": "clip.mp4", "caption_count": 1, "speaker_turns_source": "provided"}

    monkeypatch.setattr(reuse, "render_interval", render)
    result = run()
    assert result["speaker_turns_source"] == "auto"
    assert result["diarization"] == clip["diarization"]


@pytest.mark.parametrize("disable", [True, False])
def test_replay_preserves_body_broll_when_narration_is_removed(replay, monkeypatch, disable):
    import reuse

    root, metadata, _, run = replay
    (root / "monitor.mp4").touch()
    clip = metadata["clips"][0]
    clip.update(caption_count=2, voiceover={"mode": "manual", "script": "Halo!"},
                voiceover_intro={"duration_frames": 150, "caption_count": 1, "script_source": "qwen"},
                broll={"file": "monitor.mp4", "start_seconds": 15, "end_seconds": 19})

    def render(source, stage, start, end, **kwargs):
        assert kwargs["broll_start_frame"] == 300
        assert kwargs["voiceover"]["mode"] == ("off" if disable else "manual")
        (stage / "clip.mp4").touch()
        fields = {} if disable else {"voiceover_intro": {"caption_count": 1}}
        return {"video": "clip.mp4", "caption_count": 1 if disable else 2, **fields}

    monkeypatch.setattr(reuse, "render_interval", render)
    result = run(voiceover={"mode": "off"}) if disable else run()
    if not disable:
        assert result["voiceover_intro"]["script_source"] == "saved"


def test_replay_keeps_saved_typography_when_only_hook_is_disabled(replay, monkeypatch):
    import reuse

    _, metadata, _, run = replay
    plan = [{"kata_utama": "Halo", "style": "utama", "scale_level": 1, "animasi": "stagger_up"}]
    metadata["clips"][0].update(advanced_text=True, advanced_text_hook=True, typography_plan=plan)

    def render(source, stage, start, end, **settings):
        assert settings["advanced_text"] and not settings["advanced_text_hook"]
        assert settings["typography_plan"] == plan and "plan_selector" not in settings
        return {"caption_count": 1}

    monkeypatch.setattr(reuse, "render_interval", render)
    assert run(advanced_text_hook=False)["analysis_reused"]
    plan[0]["style"] = "untrusted"
    with pytest.raises(ValueError, match="typography_plan"):
        run()


def test_replay_overrides_sharpening_and_keeps_glow_mode(replay, monkeypatch):
    import reuse

    _, metadata, _, run = replay
    clip = metadata["clips"][0]
    clip.update(video_sharpen=True, edge_glow=True, edge_glow_mode="full")

    def render(source, stage, start, end, **settings):
        assert not settings["video_sharpen"]
        assert settings["edge_glow"] and settings["edge_glow_mode"] == "full"
        return {"caption_count": 1}

    monkeypatch.setattr(reuse, "render_interval", render)
    assert run(video_sharpen=False)["analysis_reused"]
    clip["edge_glow_mode"] = "not-a-mode"
    with pytest.raises(ValueError, match="edge_glow_mode"):
        run()


def test_replay_overrides_only_requested_quality_and_recomputes_rate(replay, monkeypatch):
    import reuse
    from video_quality import quality_overrides, VideoQuality

    _, metadata, _, run = replay
    clip = metadata["clips"][0]
    clip.update(video_crf=23, video_bitrate="auto", video_maxrate="8M", video_scale_algo="area",
                render_height=1080, video_preset="fast")

    def render(source, stage, start, end, **settings):
        assert "video_maxrate" not in settings
        quality = VideoQuality(**quality_overrides(settings))
        assert quality == VideoQuality(18, "fast", "auto", "area")
        assert quality.maxrate(settings["render_height"]) == "4M"
        return {"caption_count": 1}

    monkeypatch.setattr(reuse, "render_interval", render)
    assert run(video_crf=18, render_height=720)["analysis_reused"]
    with pytest.raises(ValueError, match="video_bitrate"):
        run(video_crf=0)
    clip["video_scale_algo"] = "area,negate"
    with pytest.raises(ValueError, match="video_scale_algo"):
        run()


@pytest.mark.parametrize("overrides", [
    {}, {"bgm_volume_percent": 0}, {"bgm_track": "the_mountain-epic-mood-129192.mp3"}, {"bgm_mode": "off"},
    {"bgm_normalize": True},
])
def test_replay_keeps_and_overrides_music_independently(replay, monkeypatch, overrides):
    import reuse

    _, metadata, _, run = replay
    music = {"bgm_mode": "ducking", "bgm_track": "the_mountain-cinematic-mood-129193.mp3",
             "bgm_volume_percent": 20, "bgm_normalize": False}
    metadata["clips"][0].update(**music, bgm_volume=0.2, bgm_loudness={"gain_db": 99})

    def render(source, stage, start, end, **settings):
        assert {k: settings[k] for k in music} == {**music, **overrides}
        assert "bgm_volume" not in settings and "bgm_loudness" not in settings
        return {"caption_count": 1}

    monkeypatch.setattr(reuse, "render_interval", render)
    assert run(**overrides)["analysis_reused"]


def test_replay_rejects_unlisted_saved_music_before_render(replay, monkeypatch):
    import reuse

    _, metadata, _, run = replay
    metadata["clips"][0].update(bgm_mode="ducking", bgm_track="../../external.mp3")
    monkeypatch.setattr(reuse, "render_interval", lambda *a, **kw: pytest.fail("must validate first"))
    with pytest.raises(ValueError, match="bgm_track"):
        run()


@pytest.mark.parametrize("replace_track", [False, True])
def test_replay_pins_auto_music_until_replaced(replay, monkeypatch, replace_track):
    import reuse

    _, metadata, _, run = replay
    original = "the_mountain-cinematic-mood-129193.mp3"
    replacement = "alex-morgan-background-music-545525.mp3"
    metadata["clips"][0].update(bgm_mode="ducking", bgm_track=original, bgm_mood="suspense",
                                 bgm_mood_source="qwen", bgm_volume_percent=20)

    def render(source, stage, start, end, **settings):
        assert "bgm_mood" not in settings and settings["bgm_volume_percent"] == 15
        assert settings["bgm_track"] == (replacement if replace_track else original)
        return {"caption_count": 1, "bgm_track": settings["bgm_track"]}

    monkeypatch.setattr(reuse, "render_interval", render)
    result = run(bgm_volume_percent=15, **({"bgm_track": replacement} if replace_track else {}))
    if replace_track:
        assert "bgm_mood" not in result and "bgm_mood_source" not in result
    else:
        assert result["bgm_mood"] == "suspense" and result["bgm_mood_source"] == "qwen"


@pytest.mark.parametrize("filename", ["saved.png", "replacement.png"])
def test_replay_requires_effective_logo_and_can_replace_it(replay, monkeypatch, filename):
    import reuse
    from PIL import Image

    root, metadata, _, run = replay
    metadata["clips"][0]["watermark"] = {"image": "saved.png", "scale": 3}
    calls = []

    def render(source, stage, start, end, **settings):
        assert source.name == "source.mp4"
        calls.append((settings["watermark"]["image"], settings["watermark_image"].size))
        return {"caption_count": 1}

    monkeypatch.setattr(reuse, "render_interval", render)
    with pytest.raises(ValueError, match="watermark.image"):
        run()
    Image.new("RGBA", (13, 8), "white").save(root / filename)
    overrides = {} if filename == "saved.png" else {"watermark": {"image": filename}}
    run(**overrides)
    assert calls == [(filename, (13, 8))]


def test_replay_validates_padding_against_new_resolution(replay, monkeypatch):
    import reuse

    _, metadata, _, run = replay
    saved = {"text": "OSC", "padding": 200, "font_size": 26}
    metadata["clips"][0].update(watermark=saved, render_height=1080)
    calls = []

    def render(source, stage, start, end, **settings):
        calls.append(settings["watermark"])
        return {"caption_count": 1}

    monkeypatch.setattr(reuse, "render_interval", render)
    with pytest.raises(ValueError, match=r"watermark\.padding"):
        run(render_height=360)
    assert not calls
    run()
    assert calls == [saved]


def test_replay_preserves_rank_and_uses_interval_supplement(replay, monkeypatch):
    import reuse

    _, metadata, transcript, run = replay
    clip = metadata["clips"][0]
    clip.update(rank=1, title="One", reason="A", thumbnail_title="One")
    metadata["requested_clips"] = 3
    metadata["clips"].append({**clip, "rank": 2, "title": "Two", "thumbnail_title": "Two",
                              "start_seconds": 0, "end_seconds": 8,
                              "broll": {"applied": False, "reason": "No match"}})
    transcript["supplements"].append({"start_seconds": 0, "end_seconds": 8,
                                      "cues": [{"start": 3, "end": 4, "text": "extra", "words": []}]})

    def render(source, stage, start, end, **kwargs):
        assert "broll_file" not in kwargs
        assert kwargs["captions"][0].text == ("Halo" if start else "extra")
        assert kwargs["thumbnail_title"] == ("One" if start else "Two")
        return {"caption_count": 1}

    monkeypatch.setattr(reuse, "render_interval", render)
    result = run()
    assert result["returned_clips"] == 2 and result["requested_clips"] == 3
    assert [clip["title"] for clip in result["clips"]] == ["One", "Two"]


def test_replay_keeps_social_draft_without_model_or_old_filename(replay, monkeypatch):
    import reuse

    root, metadata, _, run = replay
    clip = metadata["clips"][0]
    clip.update(youtube_title_final="Saved post", tiktok_caption_id_final="Teks lama", video="old.mp4")

    def render(source, stage, start, end, **settings):
        (stage / "clip.mp4").touch()
        return {"caption_count": 1, "start_seconds": start, "end_seconds": end, "video": "clip.mp4"}

    monkeypatch.setattr(reuse, "render_interval", render)
    result = run(font_style="DEFAULT")
    preview, = json.loads((root.parent / "out" / result["metadata_preview"]).read_text())
    assert preview["video"] == "clip.mp4"
    assert preview["youtube_title_final"] == result["youtube_title_final"] == "Saved post"
    assert preview["tiktok_caption_id_final"] == "Teks lama"


@pytest.mark.parametrize("missing", ["metadata.json", "transcript.json"])
def test_replay_requires_both_json_attachments(replay, missing):
    import workspace_job

    root, _, _, _ = replay
    for name in {"metadata.json", "transcript.json"} - {missing}:
        (root / name).write_text("{}")
    with pytest.raises(workspace_job.RenderError, match=missing):
        workspace_job.run_job(root, root.parent / "out", {"video_id": None, "reuse": True})


@pytest.mark.parametrize("problem", ["missing_asset", "duplicate", "bad_timing", "no_cues", "cuts", "wrong_count"])
def test_replay_rejects_mismatched_inputs_without_fallback(replay, monkeypatch, problem):
    import reuse

    root, metadata, transcript, run = replay
    clip = metadata["clips"][0]
    if problem == "missing_asset":
        clip["broll"] = {"file": "../source.mp4"}
    elif problem == "duplicate":
        (root / "other").mkdir()
        (root / "other/metadata.json").touch()
    elif problem == "bad_timing":
        transcript["timebase"] = "clip_seconds"
    elif problem == "no_cues":
        transcript["cues"] = []
    elif problem == "cuts":
        clip.update(silence_trim=True, keep_segments=[{"start_time": 11, "end_time": 50}])
    monkeypatch.setattr(reuse, "render_interval", lambda *args, **kwargs: {"caption_count": 2}
                        if problem == "wrong_count" else pytest.fail("Invalid inputs reached the renderer"))
    with pytest.raises(reuse.RenderError):
        run()
    assert not (root.parent / "out").exists()


@pytest.mark.parametrize("conflict", [{"reuse": 1}, {"clips": 1}, {"ranges": []}, {"hook_v2": True}, {"hook_v2_items": 4},
                                      {"subtitle_source": "auto"}, {"whisper_model": "medium"},
                                      {"whisper_device": "cpu"}, {"use_dlp_subs": True},
                                      {"youtube_url": "https://youtu.be/D5MnF6tq8ao"}])
def test_reuse_parameter_conflicts_before_rpc(monkeypatch, conflict):
    monkeypatch.syspath_prepend(str(AGENT))
    import harness

    with pytest.raises(ValueError, match="[Rr]euse"):
        harness.requested_video({"reuse": True, **conflict})


def test_manual_replay_forwards_only_explicit_overrides(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(AGENT))
    import harness

    params = {"reuse": True, "font_style": "CINEMATIC"}
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"params": params}))
    monkeypatch.setenv("STARWISH_REQUEST_FILE", str(request))
    monkeypatch.setenv("STARWISH_MCP_URL", "https://example.invalid")
    monkeypatch.setenv("STARWISH_MCP_TOKEN", "test")
    calls = []

    def rpc(self, method, payload, **kwargs):
        if method == "tools/call":
            calls.append(payload)
            return {"content": [{"type": "text", "text": "STARWISH_CPU_CLIP_COMPLETE"}]}
        return {"protocolVersion": "2025-06-18", "tools": [{"name": "run_command"}]}

    monkeypatch.setattr(harness.Workspace, "rpc", rpc)
    harness.main(manual_only=True)
    assert len(calls) == 1 and calls[0]["name"] == "run_command"
    assert json.loads(calls[0]["arguments"]["stdin"]) == {"video_id": None, **params}
