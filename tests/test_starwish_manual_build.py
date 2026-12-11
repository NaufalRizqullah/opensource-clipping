import json
import subprocess
import sys

import pytest

from starwish.build_manual import build_manual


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
    params = manifest["inputs"]["params"]
    assert params["required"] == ["ranges"] and "clips" not in params["properties"]
    assert params["properties"]["ranges"]["maxItems"] == 3
    assert params["properties"]["dynamic_split"]["default"] is False
    assert params["properties"]["subtitle_mode"]["default"] == "karaoke"
    assert params["properties"]["subtitle_mode"]["enum"] == ["karaoke", "plain", "off"]
    assert params["properties"]["silence_trim"]["enum"] == [False]
    assert params["properties"]["hook_v2"]["enum"] == [False]
    assert params["properties"]["broll"]["properties"]["placement"]["enum"] == ["center"]
    for name in ("dynamic_split.py", "visual_layout.py"):
        assert (package / name).is_file()
        assert name in (package / "install_render.sh").read_text(encoding="utf-8")
    install = manifest["workspace"]["install"] + (package / "install_render.sh").read_text(encoding="utf-8")
    for forbidden in ("vllm", "torch", "qwen"):
        assert forbidden not in install.lower()
    assert "faster-whisper" in install and "nvidia-cudnn" in install
    assert not (package / "qwen_worker.py").exists()
    assert not (package / "highlight.py").exists()
    assert (package / "fixtures/color-bars.mp4").is_file()
    with pytest.raises(FileExistsError):
        build_manual(package)


def test_manual_harness_requires_ranges_before_contacting_workspace(package, tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"params": {"youtube_url": "https://youtu.be/mewsIHj4xmw"}}))
    monkeypatch.setenv("STARWISH_REQUEST_FILE", str(request))
    p = subprocess.run([sys.executable, "harness.py", "--manual"], cwd=package, capture_output=True, text=True)
    assert p.returncode != 0 and "requires one to three explicit ranges" in p.stderr
