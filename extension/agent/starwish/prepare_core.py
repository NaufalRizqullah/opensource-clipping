"""Stage the checkout's shared modules for the isolated Starwish runtimes."""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


SOURCE = Path(__file__).resolve().parent / "opensource-clipping"
PROJECT_ROOT = SOURCE.parents[3]
CORE = PROJECT_ROOT / "clipping"
MODULES = ("contracts", "subtitle_core", "hook_core", "trim_core", "broll_core", "voiceover_core",
           "thumbnail_core", "framing_core", "watermark_core", "render_layout_core", "video_effects_core",
           "typography_core", "speaker_core", "replay_core")
GENERATED = tuple(f"{name}.{ext}" for name in MODULES for ext in ("py", "sha256"))
TOOLS = ("youtube_download.py", "public_download.py")
FIXTURE = "fixtures/color-bars.mp4"


def core_files():
    for name in MODULES:
        module = f"{name}.py"
        data = (CORE / module).read_bytes().replace(b"\r\n", b"\n")
        yield module, data
        digest = hashlib.sha256(data).hexdigest()
        yield f"{name}.sha256", f"{digest}  {module}\n".encode("ascii")


def prepare_core(destination: Path):
    for filename, data in core_files():
        target = destination / filename
        if target.is_symlink():
            raise ValueError(f"Refusing to write through a link: {filename}")
        target.write_bytes(data)


def full_files():
    rules = (SOURCE / ".starwishignore").read_text(encoding="utf-8").splitlines()
    return [line[1:] for line in rules if line.startswith("!") and not line.endswith("/")]


def ignore_rules(files):
    # Deny by default, including files added AFTER building a package.
    rules = ["*"]
    for name in files:
        if name == FIXTURE:
            rules.extend(["!fixtures/", "fixtures/*"])
        elif not re.fullmatch(r"[A-Za-z0-9_-]+\.(?:py|sh|sha256|txt|json|md|yaml)|LICENSE", name):
            raise ValueError(f"Invalid package path: {name}")
        rules.append("!" + name)
    return "\n".join(rules) + "\n"


def stage_package(destination, files, *, generated=()):
    if destination.resolve().is_relative_to(SOURCE):
        raise ValueError("Choose a new directory outside the agent source.")
    names = list(dict.fromkeys([*files, *GENERATED, *generated]))
    rules = ignore_rules(names)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / ".starwishignore").write_bytes(rules.encode("utf-8"))
    prepare_core(destination)
    for name in files:
        if name in GENERATED or name in generated:
            continue
        source, target = SOURCE / name, destination / name
        if source.is_symlink() or not source.resolve().is_relative_to(SOURCE):
            raise ValueError(f"Unexpected link in agent source: {name}")
        target.parent.mkdir(exist_ok=True)
        if name in TOOLS:
            target.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
        else:
            shutil.copyfile(source, target)


def check_release(manifest):
    price, duration = manifest.get("price"), manifest.get("max_response_time")
    if type(price) is not int or price < 10:
        raise ValueError("Set price after measuring real job costs before release.")
    valid = isinstance(duration, str) and re.fullmatch(r"(?:[0-9]+h)?(?:[0-9]+m)?(?:[0-9]+s)?", duration)
    if not valid or not re.search("[1-9]", duration):
        raise ValueError("Set max_response_time after measuring real jobs before release.")


def check_package(directory, *, release=False):
    """Offline preflight for a package built from this checkout, without Starwish or credentials."""
    import yaml

    manifest = yaml.safe_load((directory / "agent.yaml").read_text(encoding="utf-8"))
    if release:
        check_release(manifest)
    if manifest["harness"]["run"].endswith(" --manual"):
        if __package__:
            from .build_manual import PACKAGE_FILES
        else:
            from build_manual import PACKAGE_FILES
        names = [*PACKAGE_FILES, *GENERATED, "agent.yaml", "prompt.md"]
    else:
        names = full_files()
        if "provider_routes.json" in manifest["private"]:
            names.append("provider_routes.json")
        if "litellm" in manifest["inputs"]["params"]["properties"]["ai_provider"]["enum"]:
            names.append("requirements-litellm.txt")
    rules = (directory / ".starwishignore").read_text(encoding="utf-8")
    if rules.splitlines() != ignore_rules(names).splitlines() or not set(GENERATED).issubset(names):
        raise ValueError("Invalid or incomplete package allowlist.")
    for name in names:
        path = directory / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f"Missing or unsafe package file: {name}")
        if (name in TOOLS or name.endswith(".sh")) and b"\r" in path.read_bytes():
            raise ValueError(f"Linux requires LF line endings: {name}")
        if name.startswith("requirements-") and name.endswith(".txt"):
            root = SOURCE.parent if name == "requirements-litellm.txt" else SOURCE
            if path.read_bytes() != (root / name).read_bytes():
                raise ValueError(f"Dependency lock differs from this checkout: {name}")
    for name, data in core_files():
        if (directory / name).read_bytes() != data:
            raise ValueError(f"Stale or modified core file: {name}")
    # Only import reviewed package files. In the source folder studio_core can
    # otherwise load clipping/ from the repository and hide missing dependencies.
    with tempfile.TemporaryDirectory(prefix="osc-harness-check-") as temp:
        for name in names:
            if name.endswith((".py", ".sha256")):
                data = (directory / name).read_bytes()
                if name not in GENERATED:
                    expected = (SOURCE / name).read_bytes().replace(b"\r\n", b"\n")
                    if data.replace(b"\r\n", b"\n") != expected:
                        raise ValueError(f"Package file differs from this checkout: {name}")
                (Path(temp) / name).write_bytes(data)
        subprocess.run([sys.executable, "-IBS", "-c",
                        "import sys; sys.path.insert(0, '.'); import harness; harness.requested_video({}); "
                        "import agent_adapter; agent_adapter.request_for('source.mp4', 1)"],
                       cwd=temp, check=True)


def build_full(destination, *, release=False):
    stage_package(destination, full_files())
    check_package(destination, release=release)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="Build the full agent in a new directory.")
    mode.add_argument("--check", type=Path, help="Check an existing local package without uploading.")
    parser.add_argument("--release", action="store_true", help="Require final price and time limit.")
    args = parser.parse_args()
    try:
        if args.output:
            build_full(args.output, release=args.release)
        else:
            if not args.check:
                prepare_core(SOURCE)
            check_package(args.check or SOURCE, release=args.release)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print("Local package checks passed.")


if __name__ == "__main__":
    main()
