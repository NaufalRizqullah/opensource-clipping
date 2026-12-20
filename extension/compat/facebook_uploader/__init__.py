"""Legacy import for extension.uploader.facebook."""

from . import uploader

upload_manifest_to_facebook = uploader.upload_manifest_to_facebook

__all__ = ["upload_manifest_to_facebook"]
