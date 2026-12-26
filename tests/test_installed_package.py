"""Distribution checks. Build and install only from the local uv cache."""

import ast
from email.parser import BytesParser
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import venv
from zipfile import ZipFile

import pytest


ROOT = Path(__file__).resolve().parents[1]
CORE = [ROOT / "main.py", *sorted((ROOT / "clipping").rglob("*.py"))]
PROFILES = sorted((ROOT / "clipping/providers/profiles").glob("*.json"))
PAYLOAD = [*CORE, *PROFILES]
FORBIDDEN = {
    "web", "fastapi", "uvicorn", "extension", "scripts", "starwish", "youtube_tracker",
    "facebook_uploader", "youtube_uploader", "googleapiclient", "google_auth_oauthlib",
}


def test_core_import_boundary():
    for path in CORE:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            else:
                continue
            assert not FORBIDDEN.intersection(n.split(".")[0] for n in names), path


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("Install uv and cache the build backend to run the wheel checks")
    work = tmp_path_factory.mktemp("installed")
    assert not work.resolve().is_relative_to(ROOT)
    env = dict(os.environ, UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never", PYTHONUTF8="1",
               PYTHONNOUSERSITE="1", PYTHON_DOTENV_DISABLED="1", PYTHONDONTWRITEBYTECODE="1",
               MPLCONFIGDIR=str(work / "mpl"), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1")
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)
    return build_wheel(ROOT, work, env), env


def build_wheel(source, work, env):
    subprocess.run(["uv", "build", "--offline", "--no-config", "--wheel", "--python", sys.executable,
                    "--out-dir", str(work), str(source)], check=True, cwd=work, env=env, timeout=120)
    package, = work.glob("*.whl")
    return package


def test_direct_wheel_ignores_local_files(wheel, tmp_path):
    # A direct wheel build can use different inclusion rules from an sdist.
    source = tmp_path / "source"
    for path in [*PAYLOAD, ROOT / "pyproject.toml", ROOT / "README.md", ROOT / "LICENSE"]:
        dest = source / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    for name in ("clipping/.env", "clipping/studio/cache.db", "clipping/local/plugin.py",
                 "extension/demo.py", "outputs/test.mp4"):
        dest = source / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"synthetic data")
    with ZipFile(build_wheel(source, tmp_path, wheel[1])) as built, ZipFile(wheel[0]) as clean:
        assert set(built.namelist()) == set(clean.namelist())


def test_wheel_allowlist_and_dependencies(wheel):
    with ZipFile(wheel[0]) as archive:
        files = archive.namelist()
        payload = {n for n in files if ".dist-info/" not in n}
        assert payload == {p.relative_to(ROOT).as_posix() for p in PAYLOAD}
        assert "clipping/studio.py" in payload and "clipping/studio/core.py" in payload
        assert "clipping/providers/validation.py" in payload
        assert any(n.endswith(".dist-info/licenses/LICENSE") for n in files)
        metadata = BytesParser().parsebytes(archive.read(next(n for n in files if n.endswith("/METADATA"))))
        assert metadata["License-Expression"] == "MIT"
        deps = {re.split(r"[ (<>=;!~\[]", d, 1)[0] for d in metadata.get_all("Requires-Dist")}
        assert not deps & {"fastapi", "uvicorn", "google-api-python-client", "google-auth",
                           "google-auth-httplib2", "google-auth-oauthlib"}
        assert {"render", "runtime", "litellm"} <= set(metadata.get_all("Provides-Extra"))


@pytest.mark.parametrize("profile", ["base", "render"])
def test_clean_consumer(wheel, tmp_path, profile):
    if profile == "render" and os.environ.get("OSC_TEST_RENDER") != "1":
        pytest.skip("Set OSC_TEST_RENDER=1 with cached media dependencies, ffmpeg and ffprobe")
    package, env = wheel
    spec = str(package)
    extra = []
    if profile == "render":
        assert shutil.which("ffmpeg") and shutil.which("ffprobe")
        spec += "[render]"
        extra = ["-c", str(ROOT / "requirements/constraints-wheel-test.txt")]
    target = tmp_path / "venv"
    venv.EnvBuilder(with_pip=False).create(target)
    scripts = target / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    cli = scripts / ("clipping.exe" if os.name == "nt" else "clipping")
    subprocess.run(["uv", "pip", "install", "--offline", "--no-config", "--only-binary", ":all:",
                    "--python", str(python), *extra, spec], env=env, cwd=tmp_path, check=True, timeout=180)
    work = tmp_path / "external consumer"
    work.mkdir()
    help_text = subprocess.check_output([str(cli), "--help"], cwd=work, env=env, timeout=30)
    assert b"--url" in help_text and not list(work.iterdir())
    args = ["--render"] if profile == "render" else []
    subprocess.run([str(python), "-I", "-B", "-X", "utf8", str(ROOT / "tests/installed_consumer.py"), *args],
                   cwd=work, env=env, check=True, timeout=180)
