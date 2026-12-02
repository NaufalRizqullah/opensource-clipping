"""Assemble the manual-only Starwish agent in a new directory for a private dev run."""

import argparse
from pathlib import Path
import shutil

import yaml


SOURCE = Path(__file__).resolve().parent / "opensource-clipping"
PACKAGE_FILES = (
    "LICENSE", "harness.py", "youtube_download.py", "workspace_job.py", "media_parts.py",
    "caption_sources.py", "caption_timing.py", "clip_ranges.py", "render.py",
    "install_render.sh", "fixtures/color-bars.mp4",
)
INSTALL = """\
set -eu
sh install_render.sh
python3 -m pip install --no-cache-dir --only-binary=:all: --no-deps --target /opt/osc-render-cuda \\
  'nvidia-cublas-cu12==12.8.4.1' 'nvidia-cudnn-cu12==9.10.2.21' \\
  'nvidia-cuda-runtime-cu12==12.8.90' 'nvidia-cuda-nvrtc-cu12==12.8.93'
ln -s /opt/osc-render-cuda/nvidia /opt/osc-nvidia
"""


def build_manual(destination: Path):
    manifest = yaml.safe_load((SOURCE / "agent.yaml").read_text(encoding="utf-8"))
    manifest["description"] = "Render one to three supplied intervals with source audio, subtitles and titled thumbnails."
    manifest["harness"]["run"] = "python3 harness.py --manual"
    manifest["workspace"]["install"] = INSTALL
    params = manifest["inputs"]["params"]
    params["required"] = ["ranges"]
    del params["properties"]["clips"]
    ranges = params["properties"]["ranges"]
    ranges["description"] = "One to three explicit source intervals in output order."
    ranges["items"]["properties"]["title"]["description"] = "Title to print on this clip's thumbnail."
    manifest["outputs"]["description"] = "Each range produces a portrait MP4 and a JPEG. Speech cues produce a clip-relative SRT."
    manifest["tests"] = [case for case in manifest["tests"] if "ranges" in case.get("params", {})]
    destination.mkdir(parents=True, exist_ok=False)
    for name in PACKAGE_FILES:
        target = destination / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(SOURCE / name, target)
    (destination / "agent.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n",
    )
    (destination / "prompt.md").write_text(
        "Render the supplied ranges in request order. Use the supplied titles and subtitle presets. "
        "Use YouTube captions when available and transcribe with Whisper otherwise.\n",
        encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new path outside the agent source tree")
    build_manual(parser.parse_args().destination)
