"""Compatibility entry point for extension.uploader.youtube.generate_youtube_token."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from extension.uploader.youtube import generate_youtube_token as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
