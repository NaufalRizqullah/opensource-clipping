"""Load the small Studio modules shared by the checkout and the Starwish workspace."""

from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


_AGENT = Path(__file__).resolve().parent
# Installed workspaces contain clipping/ beside this module. During development
# clipping/ lives at the repo root. Never search the job's working directory.
ROOT = _AGENT
if (not (_AGENT / "clipping").is_dir()
        and _AGENT.parts[-4:] == ("extension", "agent", "starwish", "opensource-clipping")
        and (_AGENT.parents[3] / "clipping" / "studio.py").is_file()):
    ROOT = _AGENT.parents[3]
_MODULES = frozenset({"audio_bgm", "edge_glow", "ffmpeg_utils", "visual_layout"})


def _load(name, path):
    spec = spec_from_file_location(f"_osc_studio_{name}", path)
    if spec is None or spec.loader is None or not path.is_file():
        raise ImportError(f"Missing Studio module {name}. Check the workspace core installation.")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def studio_module(name):
    """Import only a known leaf module, once per process, without loading clipping/studio.py."""
    if name not in _MODULES:
        raise ValueError("Unsupported Studio module.")
    return _load(name, ROOT / "clipping" / "studio" / f"{name}.py")


# Prefer the live source in the checkout. Isolated tools use packaged files.
_CORE = ROOT / "clipping" if ROOT != _AGENT else _AGENT


@cache
def replay_module():
    return _load("replay_core", _CORE / "replay_core.py")


@cache
def subtitle_module():
    return _load("subtitle_core", _CORE / "subtitle_core.py")


@cache
def hook_module():
    return _load("hook_core", _CORE / "hook_core.py")


@cache
def trim_module():
    return _load("trim_core", _CORE / "trim_core.py")


@cache
def broll_module():
    return _load("broll_core", _CORE / "broll_core.py")


@cache
def voiceover_module():
    return _load("voiceover_core", _CORE / "voiceover_core.py")


@cache
def thumbnail_module():
    return _load("thumbnail_core", _CORE / "thumbnail_core.py")


@cache
def framing_module():
    return _load("framing_core", _CORE / "framing_core.py")


@cache
def watermark_module():
    return _load("watermark_core", _CORE / "watermark_core.py")


@cache
def render_layout_module():
    return _load("render_layout_core", _CORE / "render_layout_core.py")


@cache
def video_effects_module():
    return _load("video_effects_core", _CORE / "video_effects_core.py")


@cache
def typography_module():
    return _load("typography_core", _CORE / "typography_core.py")


@cache
def speaker_module():
    return _load("speaker_core", _CORE / "speaker_core.py")
