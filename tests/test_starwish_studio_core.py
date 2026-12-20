"""Offline checks for the Studio modules used across Starwish build profiles."""

import hashlib
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys

import pytest
import yaml

from extension.agent.starwish.build_manual import SOURCE, build_manual
from extension.agent.starwish.build_providers import build_providers
from extension.agent.starwish.prepare_core import GENERATED, MODULES, build_full


CORE = SOURCE.parents[3] / "clipping"


def _workspace_config(install):
    # Unlike the generated *_core modules, the installer downloads config.py
    # from a fixed revision. Read that exact blob without fetching anything.
    revision = re.search(r"^project_url=\S+/([0-9a-f]{40})/clipping$", install, re.MULTILINE)
    assert revision, "Expected a pinned Studio revision in install_render.sh"
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{revision[1]}:clipping/config.py"],
        cwd=CORE, env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    ).replace(b"\r\n", b"\n")


def test_workspace_config_matches_live_caption_and_whisper_settings(tmp_path):
    from clipping import config

    content = _workspace_config((SOURCE / "install_render.sh").read_text(encoding="utf-8"))
    pins = (SOURCE / "clipping_core.sha256").read_text(encoding="ascii").splitlines()
    assert [hashlib.sha256(content).hexdigest(), "config.py"] in [line.split() for line in pins]
    path = tmp_path / "config.py"
    path.write_bytes(content)
    pinned = runpy.run_path(str(path))
    for name in ("DAFTAR_FONT", "ASS_FONT_916", "ASS_FONT_169", "ASS_ALIGN_916", "ASS_ALIGN_169",
                 "ASS_MARGIN_916", "ASS_MARGIN_169", "SCALE_KATA_KHUSUS_916", "SCALE_KATA_KHUSUS_169"):
        assert getattr(config, name) == pinned[name], name
    for device in ("cpu", "cuda"):
        for precision in ("float16", "float32", "int8"):
            assert config.whisper_runtime_compute_type(device, precision) == pinned["whisper_runtime_compute_type"](
                device, precision
            )


def test_studio_loader_is_cached_and_restricted(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SOURCE))
    import studio_core

    monkeypatch.chdir(tmp_path)
    (tmp_path / "audio_bgm.py").write_text("raise AssertionError('unexpected module')")
    assert Path(studio_core.subtitle_module().__file__) == CORE / "subtitle_core.py"
    assert studio_core.subtitle_module() is studio_core.subtitle_module()
    assert Path(studio_core.hook_module().__file__) == CORE / "hook_core.py"
    assert studio_core.hook_module() is studio_core.hook_module()
    assert Path(studio_core.trim_module().__file__) == CORE / "trim_core.py"
    assert studio_core.trim_module() is studio_core.trim_module()
    assert Path(studio_core.broll_module().__file__) == CORE / "broll_core.py"
    assert studio_core.broll_module() is studio_core.broll_module()
    assert Path(studio_core.voiceover_module().__file__) == CORE / "voiceover_core.py"
    assert studio_core.voiceover_module() is studio_core.voiceover_module()
    assert Path(studio_core.thumbnail_module().__file__) == CORE / "thumbnail_core.py"
    assert studio_core.thumbnail_module() is studio_core.thumbnail_module()
    assert Path(studio_core.framing_module().__file__) == CORE / "framing_core.py"
    assert studio_core.framing_module() is studio_core.framing_module()
    assert Path(studio_core.watermark_module().__file__) == CORE / "watermark_core.py"
    assert studio_core.watermark_module() is studio_core.watermark_module()
    assert Path(studio_core.render_layout_module().__file__) == CORE / "render_layout_core.py"
    assert studio_core.render_layout_module() is studio_core.render_layout_module()
    assert Path(studio_core.video_effects_module().__file__) == CORE / "video_effects_core.py"
    assert studio_core.video_effects_module() is studio_core.video_effects_module()
    assert Path(studio_core.typography_module().__file__) == CORE / "typography_core.py"
    assert studio_core.typography_module() is studio_core.typography_module()
    assert Path(studio_core.speaker_module().__file__) == CORE / "speaker_core.py"
    assert studio_core.speaker_module() is studio_core.speaker_module()
    for name in ("audio_bgm", "ffmpeg_utils", "visual_layout"):
        module = studio_core.studio_module(name)
        assert Path(module.__file__) == CORE / "studio" / f"{name}.py"
        assert studio_core.studio_module(name) is module
    for bad in ("../config", "studio.py", "render_split_screen", str(tmp_path / "audio_bgm")):
        with pytest.raises(ValueError, match="Unsupported Studio module"):
            studio_core.studio_module(bad)


@pytest.mark.parametrize("profile", ["full", "manual", "providers"])
def test_packages_import_core_from_workspace_without_the_repo(profile, tmp_path):
    package = tmp_path / "package"
    allowed = (SOURCE / ".starwishignore").read_text(encoding="utf-8").splitlines()
    if profile == "manual":
        build_manual(package)
    elif profile == "providers":
        build_providers(package, {"gemini": ["example"]})
    else:
        build_full(package)
    manifest = yaml.safe_load((package / "agent.yaml").read_text(encoding="utf-8"))
    assert ("sh install_render.sh full" in manifest["workspace"]["install"]) == (profile != "manual")
    assert not (package / "visual_layout.py").exists()
    assert all("!" + name in allowed for name in ("studio_core.py", "clipping_core.sha256", *GENERATED))
    assert "!visual_layout.py" not in allowed
    youtube = next(tool for tool in manifest["tools"] if tool["name"] == "youtube-source")
    install = (package / "install_render.sh").read_text(encoding="utf-8")
    for name in MODULES:
        module = f"{name}.py"
        content = (package / module).read_bytes()
        assert content == (CORE / module).read_bytes().replace(b"\r\n", b"\n")
        assert (package / f"{name}.sha256").read_text().split() == [hashlib.sha256(content).hexdigest(), module]
        assert f"sha256sum --check {name}.sha256" in install
        assert any(module in line and '"$lib/"' in line for line in install.splitlines())
    assert "sha256sum --check subtitle_core.sha256" in youtube["install"]
    assert "hook_core" not in youtube["install"]
    assert "trim_core" not in youtube["install"]
    assert "broll_core" not in youtube["install"]
    assert "voiceover_core" not in youtube["install"]
    assert "thumbnail_core" not in youtube["install"]
    assert "framing_core" not in youtube["install"]
    assert "watermark_core" not in youtube["install"]
    assert "render_layout_core" not in youtube["install"]
    assert "video_effects_core" not in youtube["install"]
    assert "typography_core" not in youtube["install"]
    assert "speaker_core" not in youtube["install"]
    assert "caption_timing.py" not in youtube["install"]

    # The harness has no clipping tree or media dependencies. Importing its
    # settings must not start the Studio pipeline or import heavy libraries.
    subprocess.run([sys.executable, "-I", "-S", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
import harness, studio_core
assert studio_core.studio_module.cache_info().currsize == 0
assert studio_core.subtitle_module.cache_info().currsize == 0
assert studio_core.framing_module.cache_info().currsize == 0
assert studio_core.typography_module.cache_info().currsize == 0
assert studio_core.speaker_module.cache_info().currsize == 0
assert harness.normalize_watermark({"text": "OSC"}) == {"text": "OSC", "opacity": 70, "position": "top-right"}
assert "PIL" not in sys.modules
assert harness.normalize_broll({"file": "monitor.mp4"})["duration"] == 4
assert harness.validate_voiceover({"mode": "manual", "script": "Halo!"})["script"] == "Halo!"
assert "onnxruntime" not in sys.modules and "edge_tts" not in sys.modules
assert "cv2" not in sys.modules
assert "clipping" not in sys.modules
""", str(package)], cwd=tmp_path, check=True)

    # The YouTube tool cannot see the render workspace or its installed modules.
    deps = tmp_path / ".ytdeps"
    deps.mkdir()
    copy = next(s for s in youtube["install"].splitlines() if s.endswith(" .ytdeps/"))
    for name in copy.split()[1:-1]:
        shutil.copyfile(package / name, deps / name)
    subprocess.run([sys.executable, "-I", "-S", "-c", """
import sys
sys.path.insert(0, sys.argv[1])
from caption_sources import parse_json3
cue, = parse_json3({"events": [{"tStartMs": 0, "dDurationMs": 1000,
                              "segs": [{"utf8": ">> [music] Halo"}]}]})
assert cue.text == "Halo" and not cue.words
cue, = parse_json3({"events": [{"tStartMs": 360000, "dDurationMs": 1400, "segs": [
    {"utf8": "Apa"}, {"utf8": " kabar?", "tOffsetMs": 600}]}]})
assert [(w.start, w.end, w.text) for w in cue.words] == [(360, 360.6, "Apa"), (360.6, 361.4, " kabar?")]
assert "caption_timing" not in sys.modules
assert "clipping" not in sys.modules
""", str(deps)], cwd=tmp_path, check=True)

    # Materialize the workspace subset from the local checkout, never the network.
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name in ("studio_core.py", "framing.py", "dynamic_split.py", "video_quality.py", "bgm.py", "bgm_tracks.sha256",
                 "caption_timing.py", "caption_sources.py", "render_layout_core.py",
                 "subtitle_core.py", "hook_core.py", "hook_v2.py", "clip_ranges.py",
                 "video_effects.py", "video_effects_core.py", "kinetic.py", "typography_core.py",
                 "trim_core.py", "silence_trim.py", "speaker_core.py", "speaker_focus.py",
                 "broll_core.py", "broll_placement.py", "voiceover_core.py", "voiceover.py",
                 "thumbnail_core.py", "framing_core.py", "watermark.py", "watermark_core.py",
                 "ai_settings.py", "clip_batch.py", "contracts.py", "agent_adapter.py"):
        shutil.copyfile(package / name, workspace / name)
    pins = (package / "clipping_core.sha256").read_text(encoding="ascii")
    assert pins == (SOURCE / "clipping_core.sha256").read_text(encoding="ascii")
    assert "studio/watermark.py" not in pins
    for line in pins.splitlines():
        digest, relative = line.split()
        if profile == "manual" and relative.startswith(("providers/", "metadata.py")):
            continue
        if relative == "config.py":
            content = _workspace_config(install)
        else:
            content = (CORE / relative).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == digest, relative
        target = workspace / "clipping" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    subprocess.run([sys.executable, "-I", "-S", "-c", """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import studio_core, dynamic_split, video_quality, bgm
import agent_adapter, contracts
assert Path(contracts.__file__) == Path(sys.argv[1]) / "contracts.py"
assert agent_adapter.contracts is contracts
request = agent_adapter.request_for("source.mp4", 2, ratio="4:5")
assert isinstance(request, contracts.ClipRequest) and request.schema_version == 1
assert request.aspect_ratio == "4:5" and request.max_clips == 2
assert "clipping.service" not in sys.modules and "clipping.engine" not in sys.modules
import speaker_focus
speakers = studio_core.speaker_module()
assert Path(speakers.__file__) == Path(sys.argv[1]) / "speaker_core.py"
assert speaker_focus.FPS == speakers.FPS == 30
pair = dynamic_split.Layout(0, True, (0.25, 0.4), (0.75, 0.4))
turns = [dict(start=0, end=1, speaker="A", side="left")]
assert list(speaker_focus.candidate_spans([pair], turns, 1)) == [(0, 30, "A")]
assert dynamic_split.focus_layout([pair], 0, 1, dict(mode="dim", turns=turns))[0].dim == "bottom"
assert "onnxruntime" not in sys.modules and "mediapipe" not in sys.modules
import video_effects
import hook_v2, clip_ranges
import silence_trim
import voiceover
import framing
import watermark
import caption_sources, caption_timing
import kinetic
typography = studio_core.typography_module()
assert Path(typography.__file__) == Path(sys.argv[1]) / "typography_core.py"
kinetic._width = lambda name, text, size: size
word = caption_timing.Word(0, 1, "Halo")
cue = caption_timing.Cue(0, 1, "Halo", (word,))
caption = caption_timing._caption_layout("HORMOZI", "9:16")
plan = {"halo": dict(style="khusus", scale_level=2, animasi="bounce_pop")}
event, = kinetic.word_events(cue, plan, "HORMOZI", "9:16", caption, False)
assert "fnAnton" in event[2] and "t(80,150," in event[2]
assert "PIL" not in sys.modules
effects = studio_core.video_effects_module()
assert Path(effects.__file__) == Path(sys.argv[1]) / "video_effects_core.py"
assert video_effects.GLOW_MODES is effects.GLOW_MODES
assert video_effects.SHARPEN == effects.SHARPEN
assert video_effects.hook_cut_filter is effects.hook_cut_filter
assert video_effects.glow_filter is effects.glow_filter
assert effects.glow_plan(10.01, "smooth") == (300, True, True)
layout = studio_core.render_layout_module()
assert Path(layout.__file__) == Path(sys.argv[1]) / "render_layout_core.py"
assert caption_timing.ASPECT_RATIOS is layout.ASPECT_RATIOS
assert caption_timing.render_dimensions("16:9", 480) == (854, 480)
assert caption_timing.Cue is caption_sources.Cue and caption_timing.Word is caption_sources.Word
marks = studio_core.watermark_module()
assert Path(marks.__file__) == Path(sys.argv[1]) / "watermark_core.py"
assert watermark.POSITIONS is marks.POSITIONS
assert marks.coordinates("top-right", 7, (360, 360), (72, 72)) == (281, 7)
assert watermark.normalize_watermark({"image": "logo.png"})["scale"] == 15
motion = studio_core.framing_module()
assert Path(motion.__file__) == Path(sys.argv[1]) / "framing_core.py"
assert framing.framing_module() is dynamic_split.framing_module() is motion
assert framing.smooth_positions([.5, .6], .5) == [.5, .5075]
assert "mediapipe" not in sys.modules and "cv2" not in sys.modules
covers = studio_core.thumbnail_module()
assert Path(covers.__file__) == Path(sys.argv[1]) / "thumbnail_core.py"
assert covers.pick_frame([30, 30]) == (1, 0)
assert "PIL" not in sys.modules
narration = studio_core.voiceover_module()
assert Path(narration.__file__) == Path(sys.argv[1]) / "voiceover_core.py"
assert voiceover.STYLES is narration.STYLES
assert narration.narration_filter(31) in voiceover.audio_intro(1, 0, 31)
assert "onnxruntime" not in sys.modules and "edge_tts" not in sys.modules
trimming = studio_core.trim_module()
assert Path(trimming.__file__) == Path(sys.argv[1]) / "trim_core.py"
assert silence_trim.retime_cues is trimming.retime_cues
assert silence_trim.kept_spans(0, 90, [(30, 60)]) == [(0, 30), (60, 90)]
hooks = studio_core.hook_module()
assert Path(hooks.__file__) == Path(sys.argv[1]) / "hook_core.py"
assert hook_v2.candidates is hooks.candidates
assert clip_ranges.hook_timeline is hooks.hook_timeline
intro = clip_ranges.hook_timeline([{"start": 2, "end": 5}], 10, flash_frames=clip_ranges.WHITE_FLASH_FRAMES)
assert intro[-1].offset_frames == 94
assert "between(n,90,93)" in hooks.flash_overlay(intro)
from caption_timing import Cue, Word, clip_cues, _ass_events
import broll_placement
inserts = studio_core.broll_module()
assert Path(inserts.__file__) == Path(sys.argv[1]) / "broll_core.py"
assert inserts.place(8).shifted(intro[-1].offset_frames) == (154, 274)
assert broll_placement.dialogue_windows([Cue(3, 5, "IGD")], 8, 4) == [{"frame": 90, "dialogue": "IGD"}]
cue, = clip_cues([Cue(1, 2, "halo", (Word(1, 2, "halo"),))], 1, 2)
assert list(_ass_events(cue, True))[0][:2] == (0, 1)
assert Path(studio_core.subtitle_module().__file__) == Path(sys.argv[1]) / "subtitle_core.py"
assert studio_core.ROOT == Path(sys.argv[1])
assert dynamic_split._layout.choose_face_layout("full", 2, 2, False, False) == ("split", True)
assert video_quality.VideoQuality(video_bitrate="auto").maxrate(1080) == "8M"
assert "sidechaincompress" in bgm.studio_mix("ducking", 30, 0.25)
assert "clipping.studio" not in sys.modules
if sys.argv[2] != "manual":
    import clipping.metadata, clipping.providers.shortlist, clipping.providers.validation
""", str(workspace), profile], cwd=tmp_path, check=True)
