"""Legacy import for extension.uploader.youtube."""

from . import uploader

upload_manifest_to_youtube = uploader.upload_manifest_to_youtube

__all__ = ["upload_manifest_to_youtube"]
