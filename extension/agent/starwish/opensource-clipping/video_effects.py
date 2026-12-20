"""Opt-in Studio video filters for the manual and automatic workspaces."""

from studio_core import studio_module, video_effects_module


EFFECT_SETTINGS = ("video_sharpen", "edge_glow", "edge_glow_mode")
_core = video_effects_module()
GLOW_MODES = _core.GLOW_MODES
SHARPEN = _core.SHARPEN
glow_filter = _core.glow_filter
hook_cut_filter = _core.hook_cut_filter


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
    plan = _core.glow_plan(length, mode)
    overlay = stage / f"glow-{width}x{height}-{mode}-{plan.frames}.mp4"
    if not overlay.exists():
        plan.generate(studio_module("edge_glow").generate_edge_glow_video, overlay, width, height)
    return overlay, plan.frames, plan.loop
