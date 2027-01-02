"""RetinaFace drop-in detector module package."""

from __future__ import annotations

from .module import RetinaFaceModule

MODULE_CLASS = RetinaFaceModule

__all__ = ["MODULE_CLASS", "RetinaFaceModule"]
