"""Zero-weight frame adjustment stage for cross-platform verification & grading."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from app.engine.contracts import (
    BaseModule,
    BoolParam,
    FloatParam,
    ModuleSpec,
    ParamSpec,
    PipelineContext,
)


def _draw_detection_overlay(
    frame_rgb: np.ndarray, context: PipelineContext
) -> np.ndarray:
    """Draw lightweight face boxes and 5-point landmarks directly onto ``frame_rgb``."""
    if not context.faces:
        return frame_rgb

    annotated = frame_rgb.copy()
    frame_height, frame_width = annotated.shape[:2]

    for face_data in context.faces:
        x1, y1, x2, y2 = (int(round(coord)) for coord in face_data.bbox_xyxy)
        x1 = max(0, min(frame_width - 1, x1))
        x2 = max(0, min(frame_width - 1, x2))
        y1 = max(0, min(frame_height - 1, y1))
        y2 = max(0, min(frame_height - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        # Draw a crisp 2-pixel cyan rectangle without requiring OpenCV.
        box_color = np.array([64, 196, 224], dtype=np.uint8)
        annotated[y1 : min(y1 + 2, frame_height), x1 : x2 + 1] = box_color
        annotated[max(y2 - 1, 0) : y2 + 1, x1 : x2 + 1] = box_color
        annotated[y1 : y2 + 1, x1 : min(x1 + 2, frame_width)] = box_color
        annotated[y1 : y2 + 1, max(x2 - 1, 0) : x2 + 1] = box_color

        if face_data.landmarks_5 is not None:
            kps_color = np.array([255, 210, 64], dtype=np.uint8)
            for point_x, point_y in face_data.landmarks_5:
                px = int(round(float(point_x)))
                py = int(round(float(point_y)))
                y_start, y_end = max(0, py - 2), min(frame_height, py + 3)
                x_start, x_end = max(0, px - 2), min(frame_width, px + 3)
                annotated[y_start:y_end, x_start:x_end] = kps_color

    return annotated


class BasicColorAdjustModule(BaseModule):
    """Simple NumPy brightness/contrast/saturation + optional face-box overlay."""

    spec: ClassVar[ModuleSpec] = ModuleSpec(
        id="basic-adjust",
        name="Basic Color Adjust",
        category="Color & FX",
        scope="global",
        requires=("frame",),
        provides=(),
        supported_backends=("torch_cpu", "onnx_cpu"),
        version="1.0.0",
    )

    params: ClassVar[tuple[ParamSpec, ...]] = (
        FloatParam(
            key="brightness",
            label="Brightness",
            default=0.0,
            min_value=-1.0,
            max_value=1.0,
            step=0.02,
            tooltip="Additive brightness offset applied to the RGB frame.",
        ),
        FloatParam(
            key="contrast",
            label="Contrast",
            default=1.0,
            min_value=0.2,
            max_value=2.5,
            step=0.05,
            tooltip="Contrast multiplier centered around mid-gray.",
        ),
        FloatParam(
            key="saturation",
            label="Saturation",
            default=1.0,
            min_value=0.0,
            max_value=2.5,
            step=0.05,
            tooltip="Color saturation multiplier (0 = grayscale).",
        ),
        BoolParam(
            key="draw_face_boxes",
            label="Show Face Overlay",
            default=True,
            tooltip="Draw detected face boxes and 5-pt landmarks when present.",
        ),
    )

    def process(
        self, context: PipelineContext, param_values: Mapping[str, Any]
    ) -> PipelineContext:
        """Apply brightness, contrast, saturation, and optional detection overlay."""
        brightness = float(param_values["brightness"])
        contrast = float(param_values["contrast"])
        saturation = float(param_values["saturation"])
        draw_face_boxes = bool(param_values["draw_face_boxes"])

        # Work in normalized float32 [0.0, 1.0] to avoid uint8 overflow during grading.
        working_float = context.frame_rgb.astype(np.float32) / 255.0
        if brightness != 0.0 or contrast != 1.0:
            working_float = ((working_float - 0.5) * contrast) + 0.5 + brightness

        if saturation != 1.0:
            luma = (
                working_float[..., 0:1] * 0.299
                + working_float[..., 1:2] * 0.587
                + working_float[..., 2:3] * 0.114
            )
            working_float = luma + (working_float - luma) * saturation

        graded_rgb = np.clip(working_float * 255.0, 0.0, 255.0).astype(np.uint8)
        if draw_face_boxes and context.faces:
            graded_rgb = _draw_detection_overlay(graded_rgb, context)

        context.frame_rgb = graded_rgb
        return context
