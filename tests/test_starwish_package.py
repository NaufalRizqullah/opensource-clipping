"""Check the actual three offline package profiles. No Starwish account or installer required."""

import json
import re
import shutil
import subprocess
import sys

from jsonschema import Draft202012Validator
import pytest
import yaml

from extension.agent.starwish.build_manual import build_manual
from extension.agent.starwish.build_providers import build_providers
from extension.agent.starwish.prepare_core import GENERATED, SOURCE, TOOLS, build_full, check_package


@pytest.fixture(scope="module", params=("full", "manual", "providers"))
def profile(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("profiles") / request.param
    if request.param == "full":
        build_full(path)
    elif request.param == "manual":
        build_manual(path)
    else:
        build_providers(path, {"litellm": ["openai/example"], "gemini": ["flash"]})
    return path


def manifest(path):
    return yaml.safe_load((path / "agent.yaml").read_text(encoding="utf-8"))


def test_upload_allowlist_filters_late_files(profile, tmp_path):
    # Git wildmatch exercises the deny-all rule and the nested test fixture.
    target = tmp_path / "copy"
    shutil.copytree(profile, target)
    expected = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
    expected.remove(".starwishignore")
    assert set(GENERATED) <= expected and "fixtures/color-bars.mp4" in expected
    for filename in ("youtube_cookies.txt", ".env", "private.pem", "debug.log", "fixtures/notes.txt"):
        (target / filename).write_text("dummy", encoding="utf-8")
    rules = (target / ".starwishignore").read_text(encoding="utf-8")
    assert rules.startswith("*\n")
    if shutil.which("git"):
        subprocess.run(["git", "init", "--quiet"], cwd=target, check=True)
        files = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-from=.starwishignore"], cwd=target, text=True)
        assert set(files.splitlines()) == expected


def test_profile_contract(profile, monkeypatch):
    monkeypatch.syspath_prepend(str(SOURCE))
    from clip_ranges import REUSE_SETTINGS

    doc = manifest(profile)
    assert doc["version"] == "0.57.3"
    schema = doc["inputs"]["params"]
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for test in doc["tests"]:
        validator.validate(test["params"])
        if "input" in test:
            assert (profile / test["input"]).is_file()
    ranges = {"ranges": [{"start": 0, "end": 4}]}
    validator.validate(ranges)
    validator.validate({"reuse": True, "subtitle_mode": "plain"})
    reuse, = [item["then"] for item in schema["allOf"] if "propertyNames" in item.get("then", {})]
    assert set(reuse["propertyNames"]["enum"]) == REUSE_SETTINGS | {"reuse"}
    for invalid in (dict(ranges, clips=1), dict(ranges, subtitle_source="auto", use_dlp_subs=True),
                    dict(ranges, url="https://youtu.be/mewsIHj4xmw", youtube_url="https://youtu.be/mewsIHj4xmw"),
                    dict(ranges, source="youtube"), {"reuse": True, "clips": 1},
                    {"reuse": True, "ai_provider": "qwen"}, {"reuse": True, **ranges}):
        assert not validator.is_valid(invalid), invalid
    if profile.name == "manual":
        assert not validator.is_valid({})
        assert "ai_provider" not in schema["properties"]
    else:
        validator.validate({})
        validator.validate({"ai_provider": "qwen"})
        for invalid in ({"gemini_model": "flash"}, {"ai_provider": "gemini", "litellm_max_tokens": 400},
                        {"ai_provider": "vllm"}, {"ai_provider": "gemini", "gemini_model": "other"}):
            assert not validator.is_valid(invalid)
        assert validator.is_valid({"ai_provider": "gemini", "gemini_model": "flash"}) == (profile.name == "providers")
        assert validator.is_valid({"ai_provider": "litellm", "litellm_max_tokens": 512}) == (profile.name == "providers")


def test_workspace_installs_and_runs_with_private_wheels(profile):
    setup = (profile / "install_render.sh").read_text(encoding="utf-8")
    target = "/opt/osc-render-deps"
    install = f"--target {target} -r requirements-workspace.txt"
    assert setup.index(install) < setup.index(f"export PYTHONPATH={target}") < setup.index("import mediapipe")
    assert "--break-system-packages" not in setup
    assert "--ignore-installed" not in setup
    check = profile / "install_qwen.sh"
    if check.exists():
        assert f"PYTHONPATH={target} python3 " in check.read_text(encoding="utf-8")
    # Both the local worker and the provider relay use this interpreter prefix.
    subprocess.run(
        [sys.executable, "-IBS", "-c",
         "import sys; sys.path.insert(0, '.'); import harness; "
         f"assert 'PYTHONPATH={target}' in harness.WORKSPACE_PYTHON.split(); "
         "assert harness.WORKSPACE_COMMAND.startswith(harness.WORKSPACE_PYTHON)"],
        cwd=profile, check=True,
    )


def test_linux_entrypoints_and_locked_installs(profile):
    doc = manifest(profile)
    for tool in TOOLS:
        raw = (profile / tool).read_bytes()
        assert raw.startswith(b"#!/usr/bin/python3\n") and b"\r" not in raw
    scripts = [(profile / name).read_text() for name in ("install_render.sh", "install_check.sh")]
    scripts.extend(s["install"] for s in doc["tools"])
    scripts.extend([doc["workspace"]["install"], doc["harness"].get("install", "")])
    if (profile / "install_qwen.sh").exists():
        scripts.append((profile / "install_qwen.sh").read_text())
    assert "sh install_check.sh " in doc["workspace"]["install"]
    installs = [line for s in scripts for line in s.splitlines() if "pip install" in line]
    assert len(installs) == (5 if profile.name == "providers" else 4)
    for line in installs:
        assert "--require-hashes" in line and "--only-binary=:all:" in line
        lock = profile / line.split(" -r ")[1]
        entries = lock.read_text(encoding="ascii").replace("\\\n", "").splitlines()
        requirements = [row for row in entries if row and not row.startswith("#")]
        assert requirements
        for row in requirements:
            assert re.fullmatch(r"[\w.\[\]-]+==[\w.]+(?:\s+--hash=sha256:[a-f0-9]{64})+", row)
    assert "credentials" not in doc["workspace"]
    youtube, public = doc["tools"]
    assert youtube["credentials"] == {"OSC_YOUTUBE_COOKIES": {"kind": "file"}}
    assert "credentials" not in public
    if profile.name == "providers":
        assert "provider_routes.json" in doc["private"]
        assert json.loads((profile / "provider_routes.json").read_text())["models"]["gemini"] == ["flash"]


@pytest.mark.parametrize("name", ["speaker_core.py", "speaker_core.sha256", "requirements-youtube.txt", "requirements-workspace.txt",
                                  "install_check.sh", ".starwishignore", "youtube_download.py"])
def test_preflight_rejects_incomplete_or_changed_build(tmp_path, name):
    package = tmp_path / "full"
    build_full(package)
    file = package / name
    if name == "speaker_core.py" or name == "requirements-youtube.txt":
        file.unlink()
    elif name in TOOLS or name.endswith(".sh"):
        file.write_bytes(file.read_bytes().replace(b"\n", b"\r\n"))
    else:
        file.write_bytes(b"modified\n")
    with pytest.raises(ValueError):
        check_package(package)


def test_release_guard_is_separate_from_dev(tmp_path):
    package = tmp_path / "full"
    build_full(package)
    doc = manifest(package)
    for price, duration, issue in [("TODO", "10m", "price"), (10, "TODO", "max_response_time"),
                                    (10, "0s", "max_response_time"), (9, "15m", "price")]:
        doc.update(price=price, max_response_time=duration)
        (package / "agent.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
        with pytest.raises(ValueError, match=issue):
            check_package(package, release=True)
    doc.update(price=100, max_response_time="15m")
    (package / "agent.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    check_package(package, release=True)
