"""RetinaFace (det_10g) drop-in detector module entry point."""

from __future__ import annotations

from .module import RetinaFaceModule

MODULE_CLASS = RetinaFaceModule

__all__ = ["MODULE_CLASS", "RetinaFaceModule"]
