# clipping — AI Auto-Clipper & Teaser Generator
from .contracts import (
    Clip, ClipError, ClipFailure, ClipProgress, ClipRequest, ClipResult, ExecutionContext,
)
from .service import ClippingEngine

__all__ = [
    "Clip", "ClipError", "ClipFailure", "ClipProgress", "ClipRequest",
    "ClipResult", "ClippingEngine", "ExecutionContext",
]
