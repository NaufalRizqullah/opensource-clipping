"""Studio quality controls for MP4 exports."""

from dataclasses import dataclass, fields
from pathlib import Path
import re
import runpy


ENCODERS = ("cpu", "nvenc")
PRESETS = ("auto", "ultrafast", "superfast", "veryfast", "faster", "fast",
           "medium", "slow", "slower", "veryslow")
SCALE_ALGOS = ("auto", "lanczos", "bicubic", "bilinear", "area")


@dataclass(frozen=True)
class VideoQuality:
    video_crf: int = 20
    video_preset: str = "auto"
    video_bitrate: str = "off"
    video_scale_algo: str = "auto"
    video_encoder: str = "cpu"

    def __post_init__(self):
        if self.video_encoder not in ENCODERS:
            raise ValueError("video_encoder must be cpu or nvenc.")
        if type(self.video_crf) is not int or not 0 <= self.video_crf <= 51:
            raise ValueError("video_crf must be an integer from 0 to 51.")
        if self.video_preset not in PRESETS:
            raise ValueError("video_preset must be a supported libx264 preset or auto.")
        if self.video_scale_algo not in SCALE_ALGOS:
            raise ValueError("video_scale_algo must be auto, lanczos, bicubic, bilinear or area.")
        if not isinstance(self.video_bitrate, str) or not re.fullmatch(
                r"off|auto|[1-9][0-9]{0,2}M|[1-9][0-9]{0,5}k", self.video_bitrate):
            raise ValueError("video_bitrate must be off, auto, or a rate such as 8M or 1500k.")
        if self.video_crf == 0 and self.video_bitrate != "off":
            raise ValueError("Lossless video_crf 0 requires video_bitrate off.")

    def scale_filter(self, width, height):
        flags = "" if self.video_scale_algo == "auto" else f":flags={self.video_scale_algo}"
        return f"scale={width}:{height}{flags},setsar=1"

    def maxrate(self, render_height):
        if self.video_bitrate == "off":
            return None
        if self.video_bitrate != "auto":
            return self.video_bitrate
        # Use Studio's resolution table without probing or switching to a GPU encoder.
        agent = Path(__file__).resolve().parent
        root = agent if (agent / "clipping").is_dir() else agent.parents[1]
        studio = runpy.run_path(str(root / "clipping" / "studio" / "ffmpeg_utils.py"))
        return studio["_get_auto_bitrate"](render_height)

    @property
    def preset(self):
        return "veryfast" if self.video_preset == "auto" else self.video_preset

    def encoder_args(self, maxrate, *, nvenc=False):
        if nvenc:
            # Studio's fast NVENC preset and CQ target. Keep x264-only flags
            # for CPU fallback and apply the same optional bitrate ceiling.
            args = ["-preset", "p1", "-rc", "vbr", "-cq", "23", "-b:v", "0"]
        else:
            args = ["-preset", self.preset, "-crf", str(self.video_crf)]
        if maxrate:
            buffer = f"{2 * int(maxrate[:-1])}{maxrate[-1]}"
            args.extend(["-maxrate", maxrate, "-bufsize", buffer])
        return args


QUALITY_SETTINGS = tuple(f.name for f in fields(VideoQuality))


def quality_overrides(params):
    """Validate only supplied keys so reuse can inherit the others per clip."""
    explicit = {key: params[key] for key in QUALITY_SETTINGS if key in params}
    VideoQuality(**explicit)
    return explicit
