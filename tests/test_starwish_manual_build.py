import json
import subprocess
import sys

import pytest

from extension.agent.starwish.build_manual import SOURCE, build_manual


@pytest.fixture
def package(tmp_path):
    destination = tmp_path / "manual"
    build_manual(destination)
    return destination


def test_manual_build_has_only_render_dependencies(package):
    import yaml

    manifest = yaml.safe_load((package / "agent.yaml").read_text(encoding="utf-8"))
    assert manifest["workspace"]["gpu"] == "t4"
    assert manifest["harness"]["run"] == "python3 harness.py --manual"
    tools = {tool["name"]: tool for tool in manifest["tools"]}
    public = tools["public-source"]
    assert not public.get("credentials") and "-r requirements-public.txt" in public["install"]
    public_lock = (package / "requirements-public.txt").read_text(encoding="ascii")
    assert "gdown==" in public_lock and "yt-dlp==" in public_lock
    assert public["run"] == "./public_download.py" and (package / "public_download.py").is_file()
    assert "OSC_YOUTUBE_COOKIES" in tools["youtube-source"]["credentials"]
    for filename in ("public_download.py", "video_sources.py"):
        assert "!" + filename in (SOURCE / ".starwishignore").read_text().splitlines()
    params = manifest["inputs"]["params"]
    assert "ranges" not in params.get("required", []) and "clips" not in params["properties"]
    assert "social_metadata" not in params["properties"]
    assert params["properties"]["reuse"]["default"] is False
    for key, choices, default in [
        ("subtitle_source", ["auto", "youtube", "whisper"], "auto"),
        ("whisper_model", ["base", "small", "medium", "large-v3"], "medium"),
        ("whisper_device", ["auto", "cpu", "cuda"], "auto"),
    ]:
        option = params["properties"][key]
        assert option["enum"] == choices and option["default"] == default
    styles = params["properties"]["font_style"]
    assert styles["default"] == "CLASSIC"
    assert {"DEFAULT", "STORYTELLER"}.issubset(styles["enum"])
    assert params["properties"]["ranges"]["items"]["properties"]["font_style"]["enum"] == styles["enum"]
    assert params["properties"]["ranges"]["maxItems"] == 3
    assert params["properties"]["dynamic_split"]["default"] is False
    focus = params["properties"]["speaker_focus"]["properties"]
    assert focus["mode"]["enum"] == ["off", "switch", "dim"]
    assert focus["auto"]["enum"] == [True]
    assert focus["turns"]["maxItems"] == 256
    assert params["properties"]["voiceover"]["properties"]["mode"]["enum"] == ["off", "manual"]
    assert (package / "voiceover.sha256").is_file()
    assert params["properties"]["subtitle_mode"]["default"] == "karaoke"
    assert params["properties"]["subtitle_mode"]["enum"] == ["karaoke", "plain", "off"]
    assert params["properties"]["advanced_text"]["default"] is False
    assert params["properties"]["advanced_text_hook"]["default"] is False
    assert params["properties"]["typography_plan"]["maxItems"] == 6
    assert params["properties"]["video_sharpen"]["default"] is False
    assert params["properties"]["edge_glow"]["default"] is False
    assert params["properties"]["edge_glow_mode"]["default"] == "smooth"
    assert set(params["properties"]["edge_glow_mode"]["enum"]) == {"default", "smooth", "full"}
    assert params["properties"]["video_crf"]["default"] == 20
    assert params["properties"]["video_preset"]["default"] == "auto"
    assert params["properties"]["video_bitrate"]["default"] == "off"
    assert params["properties"]["video_scale_algo"]["default"] == "auto"
    png, = [f for f in manifest["inputs"]["files"] if "image/png" in f["accept"]]
    assert png["max_count"] == 1 and not png["required"]
    mark = params["properties"]["watermark"]["properties"]
    assert {"text", "image", "font_size", "padding"} <= mark.keys()
    assert mark["padding"]["minimum"] == mark["font_size"]["minimum"] == 0
    assert "default" not in mark["padding"]
    assert params["properties"]["silence_trim"]["enum"] == [False]
    assert params["properties"]["hook_v2"]["enum"] == [False]
    assert "hook_v2_items" not in params["properties"]
    words = params["properties"]["words_per_sub"]
    assert (words["minimum"], words["default"], words["maximum"]) == (1, 5, 15)
    assert params["properties"]["broll"]["properties"]["placement"]["enum"] == ["center"]
    for name in ("dynamic_split.py", "speaker_focus.py", "voiceover.py", "studio_core.py", "clipping_core.sha256",
                 "reuse.py", "social_metadata.py", "kinetic.py",
                 "video_effects.py", "video_quality.py", "video_sources.py"):
        assert (package / name).is_file()
        assert name in (package / "install_render.sh").read_text(encoding="utf-8")
    install = manifest["workspace"]["install"] + (package / "install_render.sh").read_text(encoding="utf-8")
    for forbidden in ("vllm", "torch", "qwen"):
        assert forbidden not in install.lower()
    assert "faster-whisper==" in (package / "requirements-workspace.txt").read_text(encoding="ascii")
    assert "nvidia-cudnn-cu12==" in (package / "requirements-cuda.txt").read_text(encoding="ascii")
    assert manifest["workspace"]["install"].rstrip().endswith("sh install_check.sh /opt/whisper-medium/model.bin")
    assert "onnxruntime" in install
    for model in ("mel.onnx", "step.onnx", "face_landmarker.task"):
        assert f"  {model}\n" in install
    assert "!speaker_focus.py" in (SOURCE / ".starwishignore").read_text(encoding="utf-8").splitlines()
    assert not (package / "visual_layout.py").exists()
    assert 'sh install_render.sh full' not in manifest["workspace"]["install"]
    assert '"$project_url/$module" -o "$lib/clipping/$module"' in install
    assert '  $lib/clipping/$module" | sha256sum --check -' in install
    assert not (package / "qwen_worker.py").exists()
    assert not (package / "highlight.py").exists()
    assert (package / "fixtures/color-bars.mp4").is_file()
    with pytest.raises(FileExistsError):
        build_manual(package)


def test_music_catalog_matches_pinned_studio_assets_and_both_packages(package):
    import hashlib
    import yaml
    from extension.agent.starwish.build_manual import SOURCE

    tracks = {}
    for line in (SOURCE / "bgm_tracks.sha256").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        mp3 = SOURCE.parents[3] / "assets" / "bgm" / name
        assert mp3.name not in tracks and mp3.suffix == ".mp3"
        assert hashlib.sha256(mp3.read_bytes()).hexdigest() == digest
        tracks[mp3.name] = mp3.parent.name
    assert len(tracks) == 15 and set(tracks.values()) == {"chill", "epic", "sad", "upbeat", "suspense"}
    assert "!bgm_tracks.sha256" in (SOURCE / ".starwishignore").read_text().splitlines()
    for root in (SOURCE, package):
        assert (root / "bgm_tracks.sha256").read_bytes() == (SOURCE / "bgm_tracks.sha256").read_bytes()
        manifest = yaml.safe_load((root / "agent.yaml").read_text(encoding="utf-8"))
        properties = manifest["inputs"]["params"]["properties"]
        assert properties["bgm_mode"]["default"] == "off"
        assert properties["bgm_normalize"]["type"] == "boolean"
        assert set(properties["bgm_mood"]["enum"]) == set(tracks.values()) | ({"auto"} if root == SOURCE else set())
        assert properties["bgm_track"]["enum"] == list(tracks)
        assert properties["bgm_volume_percent"]["minimum"] == 0
        assert properties["bgm_volume_percent"]["maximum"] == 100


def test_manual_harness_requires_ranges_before_contacting_workspace(package, tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"params": {"youtube_url": "https://youtu.be/mewsIHj4xmw"}}))
    monkeypatch.setenv("STARWISH_REQUEST_FILE", str(request))
    p = subprocess.run([sys.executable, "harness.py", "--manual"], cwd=package, capture_output=True, text=True)
    assert p.returncode != 0 and "requires one to three explicit ranges" in p.stderr


def test_manual_build_rejects_auto_music_before_contacting_workspace(package, tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"params": {"ranges": [{"start": 0, "end": 10}],
                                              "bgm_mode": "ducking", "bgm_mood": "auto"}}))
    monkeypatch.setenv("STARWISH_REQUEST_FILE", str(request))
    p = subprocess.run([sys.executable, "harness.py", "--manual"], cwd=package, capture_output=True, text=True)
    assert p.returncode != 0 and "bgm_mood" in p.stderr
