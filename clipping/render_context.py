"""Per-job settings for render helpers that do not receive the full config."""

from contextvars import ContextVar
import os


video_scale_algo = ContextVar("video_scale_algo", default=None)


def scratch_path(cfg, filename: str) -> str:
    """Legacy callers can keep using relative names."""
    return os.path.join(getattr(cfg, "scratch_dir", ""), filename)
