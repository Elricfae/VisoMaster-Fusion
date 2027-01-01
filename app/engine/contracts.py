"""Declarative module specification, parameter schema, and execution contracts.

All drop-in modules under ``modules/`` subclass ``BaseModule`` defined here.
This module has zero Qt imports so pipelines can execute headlessly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

if TYPE_CHECKING:
    from app.engine.backends import BackendRuntime


@dataclass(frozen=True)
class BoolParam:
    """Boolean toggle parameter rendered as a checkbox."""

    key: str
    label: str
    default: bool = False
    tooltip: str = ""
    visible_when: tuple[str, Any] | None = None
    group: str | None = None


@dataclass(frozen=True)
class IntParam:
    """Bounded integer parameter rendered as a slider paired with a spinbox."""

    key: str
    label: str
    default: int = 0
    min_value: int = 0
    max_value: int = 100
    step: int = 1
    tooltip: str = ""
    visible_when: tuple[str, Any] | None = None
    group: str | None = None


@dataclass(frozen=True)
class FloatParam:
    """Bounded floating-point parameter rendered as a slider + double spinbox."""

    key: str
    label: str
    default: float = 0.0
    min_value: float = 0.0
    max_value: float = 1.0
    step: float = 0.05
    decimals: int = 2
    tooltip: str = ""
    visible_when: tuple[str, Any] | None = None
    group: str | None = None


@dataclass(frozen=True)
class ChoiceParam:
    """Fixed-choice parameter rendered as a dropdown combo box."""

    key: str
    label: str
    default: str
    choices: tuple[str, ...]
    tooltip: str = ""
    visible_when: tuple[str, Any] | None = None
    group: str | None = None


@dataclass(frozen=True)
class ColorParam:
    """Hex color parameter rendered as a clickable color swatch."""

    key: str
    label: str
    default: str = "#ffffff"
    tooltip: str = ""
    visible_when: tuple[str, Any] | None = None
    group: str | None = None


@dataclass(frozen=True)
class TextParam:
    """Free-form text parameter rendered as a line edit."""

    key: str
    label: str
    default: str = ""
    placeholder: str = ""
    tooltip: str = ""
    visible_when: tuple[str, Any] | None = None
    group: str | None = None


@dataclass(frozen=True)
class AssetParam:
    """External file or face-set reference parameter rendered with a picker button."""

    key: str
    label: str
    asset_kind: str = "file"
    default: str = ""
    tooltip: str = ""
    visible_when: tuple[str, Any] | None = None
    group: str | None = None


ParamSpec = (
    BoolParam
    | IntParam
    | FloatParam
    | ChoiceParam
    | ColorParam
    | TextParam
    | AssetParam
)


@dataclass(frozen=True)
class ModelAsset:
    """External weight file required by a module under ``model_assets/``."""

    relative_path: str
    download_url: str = ""
    sha256: str = ""
    license_note: str = ""


@dataclass(frozen=True)
class ModuleSpec:
    """Static metadata describing a drop-in pipeline module."""

    id: str
    name: str
    category: str
    scope: Literal["global", "person"] = "global"
    requires: tuple[str, ...] = ("frame",)
    provides: tuple[str, ...] = ()
    supported_backends: tuple[str, ...] = ("onnx_cpu", "torch_cpu")
    assets: tuple[ModelAsset, ...] = ()
    version: str = "1.0.0"
    custom_widget_entry: str | None = None


@dataclass
class DetectedFaceData:
    """Per-face runtime state passed sequentially across pipeline stages."""

    bbox_xyxy: np.ndarray
    score: float
    landmarks_5: np.ndarray | None = None
    embedding: np.ndarray | None = None
    matched_person_id: str | None = None
    swapped_crop: np.ndarray | None = None
    face_mask: np.ndarray | None = None


@dataclass
class PipelineContext:
    """Mutable per-frame container flowing through Global and per-Person stages."""

    frame_rgb: np.ndarray
    frame_index: int = 0
    faces: list[DetectedFaceData] = field(default_factory=list)
    capabilities: set[str] = field(default_factory=lambda: {"frame"})
    active_face_index: int | None = None
    extras: dict[str, Any] = field(default_factory=dict)


class BaseModule(ABC):
    """Abstract base class implemented by every auto-discovered module."""

    spec: ClassVar[ModuleSpec]
    params: ClassVar[tuple[ParamSpec, ...]] = ()

    @classmethod
    def get_default_params(cls) -> dict[str, Any]:
        """Return a fresh dictionary of default values for every declared parameter."""
        return {param_spec.key: param_spec.default for param_spec in cls.params}

    @classmethod
    def resolve_params(cls, raw_params: Mapping[str, Any]) -> dict[str, Any]:
        """Fill missing keys with defaults and clamp numeric values within schema bounds."""
        resolved_values: dict[str, Any] = {}
        for param_spec in cls.params:
            raw_value = raw_params.get(param_spec.key, param_spec.default)
            if isinstance(param_spec, BoolParam):
                resolved_values[param_spec.key] = bool(raw_value)
            elif isinstance(param_spec, IntParam):
                clamped_int = max(
                    param_spec.min_value, min(param_spec.max_value, int(raw_value))
                )
                resolved_values[param_spec.key] = clamped_int
            elif isinstance(param_spec, FloatParam):
                clamped_float = max(
                    param_spec.min_value, min(param_spec.max_value, float(raw_value))
                )
                resolved_values[param_spec.key] = clamped_float
            elif isinstance(param_spec, ChoiceParam):
                choice_text = str(raw_value)
                resolved_values[param_spec.key] = (
                    choice_text
                    if choice_text in param_spec.choices
                    else param_spec.default
                )
            else:
                resolved_values[param_spec.key] = str(raw_value)
        return resolved_values

    def load(self, runtime: BackendRuntime) -> None:
        """Load model weights or initialize runtime resources (override when needed)."""

    @abstractmethod
    def process(
        self, context: PipelineContext, param_values: Mapping[str, Any]
    ) -> PipelineContext:
        """Transform ``context`` using validated ``param_values`` and return it."""

    def unload(self) -> None:
        """Release GPU memory, ONNX sessions, or other handles (override when needed)."""
