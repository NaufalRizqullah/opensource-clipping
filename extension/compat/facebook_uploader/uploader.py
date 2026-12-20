"""Compatibility entry point for extension.uploader.facebook.uploader."""

import sys

from extension.uploader.facebook import uploader as _implementation

sys.modules[__name__] = _implementation
