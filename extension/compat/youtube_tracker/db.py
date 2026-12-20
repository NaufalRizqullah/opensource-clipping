"""Compatibility entry point for extension.other.youtube_tracker.db."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from extension.other.youtube_tracker import db as _implementation

sys.modules[__name__] = _implementation
