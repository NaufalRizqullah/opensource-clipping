"""Frame-based video effects shared by Studio and the isolated Starwish renderer."""

import math
from typing import NamedTuple


FPS = 30
GLOW_MODES = ("smooth", "default", "full")
SHARPEN = "unsharp=5:5:0.5:5:5:0.0"
SCREEN_BLEND = "blend=all_mode=screen"
# Studio assembles transport-stream segments before applying the final overlay.
STUDIO_TIME_BASE = "1/90000"


class GlowPlan(NamedTuple):
    frames: int
    loop: bool
    seamless: bool

    def generate(self, generator, path, width, height):
        # The Studio generator uses int(duration * fps), which can lose a frame.
        duration = math.nextafter(self.frames / FPS, math.inf)
        generator(str(path), width, height, duration=duration, fps=FPS,
                  glow_speed=0.15, opacity=0.45, seamless_loop=self.seamless)


def glow_plan(seconds, mode):
    """Cover the last partial frame. Only repeat the ten-second modes."""
    total = max(1, math.ceil(seconds * FPS - 1e-7))
    frames = total if mode == "full" else min(10 * FPS, total)
    return GlowPlan(frames, total > frames, mode == "smooth")


def glow_filter(input_index):
    """Blend in RGB so black on an ambient overlay leaves the center neutral."""
    return (f",format=gbrp[scene];[{input_index}:v:0]setpts=PTS-STARTPTS,format=gbrp[glow];"
            f"[scene][glow]{SCREEN_BLEND},format=yuv420p")


def studio_glow_filter(width, height):
    """Match both clocks so blend preserves the original frame durations and A/V offset."""
    return (f"[1:v]scale={width}:{height},settb={STUDIO_TIME_BASE}[glow];"
            f"[0:v]settb={STUDIO_TIME_BASE}[scene];"
            f"[scene][glow]{SCREEN_BLEND}:shortest=1[v_out]")


def hook_cut_filter(frames):
    """Shift chroma over the last four frames of a single teaser, without padding."""
    return f"chromashift=cbh=4:crh=-4:enable='gte(n,{max(0, frames - 4)})'"


def transition_filter(width, height, algo, crop_ratio=None):
    """Fit a transition asset to the output canvas, optionally center-cropping first."""
    scale = f"scale={width}:{height}:flags={algo},setsar=1"
    if crop_ratio is None:
        return scale
    w, h = crop_ratio
    return f"crop=ih*{w}/{h}:ih:(iw-ih*{w}/{h})/2:0,{scale}"
