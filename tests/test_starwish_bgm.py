"""Music categories, constrained model output and per-clip selection."""

from array import array
import json
from pathlib import Path
import shutil
import subprocess

import pytest


AGENT = Path(__file__).resolve().parents[1] / "extension/agent/starwish/opensource-clipping"


@pytest.fixture(autouse=True)
def agent(monkeypatch):
    monkeypatch.syspath_prepend(str(AGENT))


@pytest.fixture
def audio_clip(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required")

    def make_clip(wave):
        path = tmp_path / "sample.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=30",
                        "-f", "lavfi", "-i", f"aevalsrc={wave}:s=48000:d=2", "-t", "2",
                        "-c:v", "mpeg4", "-c:a", "aac", "-b:a", "192k", str(path)], check=True)
        return path

    return make_clip


@pytest.mark.parametrize("mode", ["background", "ducking"])
def test_match_uses_dry_reference_and_preserves_timing(audio_clip, mode):
    from bgm import BGM_TRACK
    from render import integrated_lufs, mix_background_music

    # A quiet bed and a tone confined to the middle second expose both level and timing errors.
    source = audio_clip("0.4*sin(2*PI*440*t)*between(t\\,0.5\\,1.5)")
    old = source.with_name("legacy.mp4")
    shutil.copyfile(source, old)
    reference = integrated_lufs(source, 2)
    settings = dict(has_audio=True, micro_hooks=())
    assert mix_background_music(old, 2, mode, BGM_TRACK, 1, normalize=False, **settings) == {}
    assert integrated_lufs(old, 2) < reference - 4
    report = mix_background_music(source, 2, mode, BGM_TRACK, 1, normalize=True, **settings)
    assert report["source_lufs"] == reference
    assert report["gain_db"] == pytest.approx(4.44, abs=0.1)
    assert report["output_lufs"] == pytest.approx(reference, abs=0.2)
    samples = array("f", subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-vn", "-t", "2",
        "-ac", "1", "-ar", "48000", "-f", "f32le", "-",
    ]))
    assert len(samples) == 96000
    onset = next(i for i, v in enumerate(samples) if abs(v) > 0.1)
    assert abs(onset - 24000) < 48


def test_bgm_gain_ignores_music_level_and_limiting_protects_loud_peaks(audio_clip):
    from bgm import BGM_TRACK
    from render import mix_background_music

    source = audio_clip("0.99*sin(2*PI*440*t)|0.99*sin(2*PI*440*t)")
    report = mix_background_music(source, 2, "background", BGM_TRACK, 100,
                                  has_audio=True, micro_hooks=(), normalize=True)
    assert report["gain_db"] == pytest.approx(4.44, abs=0.1)
    pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
                                   "-vn", "-ar", "192000", "-f", "f32le", "-"])
    assert max(map(abs, array("f", pcm))) < 1


def test_silence_and_short_audio_do_not_get_amplified(audio_clip):
    from bgm import BGM_TRACK
    from render import integrated_lufs, mix_background_music

    source = audio_clip("0")
    assert integrated_lufs(source, 0.3) is None
    result = mix_background_music(source, 2, "ducking", BGM_TRACK, 20,
                                  has_audio=True, micro_hooks=(), normalize=True)
    assert result == {"skipped": "no_measurable_audio"}


@pytest.mark.parametrize("mood", ["chill", "epic", "sad", "suspense", "upbeat"])
def test_studio_picker_returns_a_verified_track(mood):
    from bgm import BGM_TRACKS, pick_track

    track, info = pick_track(mood, "manual")
    assert info == {"bgm_mood": mood, "bgm_mood_source": "manual"}
    assert BGM_TRACKS[track] == f"{mood}/{track}"


@pytest.mark.parametrize("params", [
    {"bgm_mood": None}, {"bgm_mood": "../sad"}, {"bgm_mood": []}, {"bgm_mood": "random"},
    {"bgm_mood": "auto", "bgm_track": "alex-morgan-background-music-545525.mp3"},
    {"reuse": True, "bgm_mood": "auto"},
])
def test_mood_rejected_before_upload_or_inference(params):
    import harness

    with pytest.raises(ValueError, match="bgm_mood"):
        harness.requested_video(params)


def test_qwen_chooses_only_an_allowed_category():
    from bgm import BGM_MOODS, choose_mood

    class Model:
        answer = "upbeat"

        def complete(self, messages, schema, budget):
            props = schema["properties"]["clips"]["items"]["properties"]
            assert props == {"mood": {"type": "string", "enum": list(BGM_MOODS)}}
            assert messages[-1] == {"role": "user", "content": "How exciting!"}
            assert budget == 64
            return {"mood": self.answer}

    model = Model()
    assert choose_mood("  ", model) is None
    assert choose_mood("How exciting!", model) == "upbeat"
    model.answer = "../unlisted.mp3"
    assert choose_mood("How exciting!", model) is None


def test_one_worker_uses_trimmed_main_dialogue_in_order(tmp_path, monkeypatch):
    import workspace_job as job
    from bgm import BGM_TRACKS
    from caption_timing import Cue

    root = tmp_path / "input"
    root.mkdir()
    (root / "source.mp4").touch()
    cues = [Cue(1, 2, "one"), Cue(2, 3, "removed"), Cue(11, 12, "two"), Cue(21, 22, "three")]
    monkeypatch.setattr(job, "prepare_transcript", lambda *a: (cues, "en", "whisper_cpu"))
    monkeypatch.setattr(job, "plan_trim", lambda *a: ([(60, 90)], {}))
    calls = []

    def worker(command, **opts):
        assert command[-1] == "bgm_mood"
        calls.append(json.loads(opts["input"]))
        Path(command[2]).write_text(json.dumps(["sad", "epic", "upbeat"]))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(job.subprocess, "run", worker)
    monkeypatch.setattr(job, "render_interval", lambda *a, **kw: {"bgm_track": kw["bgm_track"]})
    job.process(root, tmp_path / "out", None, ranges=[{"start": n, "end": n+10} for n in (0, 10, 20)],
                bgm_mode="ducking", bgm_mood="auto", silence_trim=True)
    assert calls == [["one", "two", "three"]]
    records = json.loads((tmp_path / "out/metadata.json").read_text())["clips"]
    assert [c["bgm_mood"] for c in records] == ["sad", "epic", "upbeat"]
    for record in records:
        assert record["bgm_mood_source"] == "qwen"
        assert BGM_TRACKS[record["bgm_track"]].startswith(record["bgm_mood"] + "/")


@pytest.mark.parametrize("mode,percent,mood", [("off", 25, "auto"), ("ducking", 0, "auto"),
                                               ("ducking", 25, "sad")])
def test_disabled_music_and_fixed_categories_do_not_start_qwen(tmp_path, monkeypatch, mode, percent, mood):
    import workspace_job as job

    root = tmp_path / "input"
    root.mkdir()
    (root / "source.mp4").touch()
    monkeypatch.setattr(job, "prepare_transcript", lambda *a: ([], None, "none"))
    monkeypatch.setattr(job, "plan_music", lambda *a: pytest.fail("unexpected Qwen call"))
    monkeypatch.setattr(job, "render_interval", lambda *a, **kw: {"bgm_track": kw["bgm_track"]})
    job.process(root, tmp_path / "out", None, ranges=[{"start": 0, "end": 10}],
                bgm_mode=mode, bgm_mood=mood, bgm_volume_percent=percent)
    result = json.loads((tmp_path / "out/metadata.json").read_text())
    if mood == "auto":
        assert "bgm_mood" not in result
    else:
        assert result["bgm_mood_source"] == "manual" and result["bgm_mood"] == mood


@pytest.mark.parametrize("response", [None, ["epic"], ["../../unknown", None]])
def test_fallback_never_shifts_moods_between_clips(tmp_path, monkeypatch, response):
    import workspace_job as job

    def worker(command, **opts):
        Path(command[2]).write_text(json.dumps(response))
        return subprocess.CompletedProcess(command, int(response is None))

    monkeypatch.setattr(job.subprocess, "run", worker)
    choices = job.plan_music(["text", ""], tmp_path)
    assert len(choices) == 2
    for _, details in choices:
        assert details["bgm_mood_source"] == "fallback"
        assert details["bgm_mood"] == "chill" and details["bgm_mood_warning"]
