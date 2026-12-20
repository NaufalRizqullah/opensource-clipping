"""Compatibility entry point for extension.uploader.youtube.uploader."""

import sys

from extension.uploader.youtube import uploader as _implementation

sys.modules[__name__] = _implementation
