"""Opt-in Studio video filters for the manual and automatic workspaces."""

import math
from pathlib import Path
import runpy


EFFECT_SETTINGS = ("video_sharpen", "edge_glow", "edge_glow_mode")
GLOW_MODES = ("smooth", "default", "full")
SHARPEN = "unsharp=5:5:0.5:5:5:0.0"


def validate_effects(params):
    for flag in ("video_sharpen", "edge_glow"):
        if flag in params and type(params[flag]) is not bool:
            raise ValueError(f"{flag} must be a boolean.")
    if params.get("edge_glow_mode", "smooth") not in GLOW_MODES:
        raise ValueError("edge_glow_mode must be default, smooth or full.")


def effect_settings(video_sharpen, edge_glow, edge_glow_mode):
    settings = dict(video_sharpen=video_sharpen, edge_glow=edge_glow, edge_glow_mode=edge_glow_mode)
    validate_effects(settings)
    return settings if video_sharpen or edge_glow or edge_glow_mode != "smooth" else {}


def glow_overlay(stage, width, height, length, mode):
    """Cache matching loops only inside this job. Full mode follows the edited timeline."""
    frames = max(1, math.ceil(length * 30 - 1e-7))
    count = frames if mode == "full" else min(300, frames)
    overlay = stage / f"glow-{width}x{height}-{mode}-{count}.mp4"
    if not overlay.exists():
        # Studio is a compatibility module in the checkout, not an importable package.
        agent = Path(__file__).resolve().parent
        root = agent if (agent / "clipping").is_dir() else agent.parents[1]
        studio = runpy.run_path(str(root / "clipping" / "studio" / "edge_glow.py"))
        # The generator truncates duration * fps to int. Avoid losing the final frame.
        studio["generate_edge_glow_video"](
            str(overlay), width, height, duration=math.nextafter(count / 30, math.inf),
            fps=30, glow_speed=0.15, opacity=0.45, seamless_loop=mode == "smooth",
        )
    return overlay, count, frames > count


def glow_filter(input_index):
    # Screen uses black as its neutral color. In YUV it would brighten the
    # picture and tint even the center because neutral chroma is 128.
    return (f",format=gbrp[scene];[{input_index}:v:0]setpts=PTS-STARTPTS,format=gbrp[glow];"
            "[scene][glow]blend=all_mode=screen,format=yuv420p")
