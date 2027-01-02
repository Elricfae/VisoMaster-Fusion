"""Declarative specification and parameter schema for RetinaFace (det_10g)."""

from __future__ import annotations

from app.engine.contracts import (
    BoolParam,
    ChoiceParam,
    FloatParam,
    IntParam,
    ModuleSpec,
    ParamSpec,
)

from .models import MODULE_MODELS

MODULE_SPEC = ModuleSpec(
    id="retinaface",
    name="RetinaFace (det_10g)",
    category="Detection",
    scope="global",
    requires=("frame",),
    provides=("faces", "landmarks_5"),
    supported_backends=(
        "trt_rtx",
        "tensorrt",
        "onnx_cuda",
        "onnx_coreml",
        "onnx_cpu",
    ),
    assets=MODULE_MODELS,
    version="1.2.0",
)

MODULE_PARAMS: tuple[ParamSpec, ...] = (
    FloatParam(
        key="score_threshold",
        label="Confidence Threshold",
        default=0.5,
        min_value=0.1,
        max_value=0.95,
        step=0.05,
        tooltip="Minimum detection confidence score required to keep a face.",
    ),
    ChoiceParam(
        key="input_size",
        label="Detector Size",
        default="640",
        choices=("512", "640"),
        tooltip="Square inference resolution (640 is more accurate on small faces).",
    ),
    IntParam(
        key="max_faces",
        label="Max Faces",
        default=5,
        min_value=1,
        max_value=20,
        step=1,
        tooltip="Maximum number of top-scoring faces returned per frame.",
    ),
    FloatParam(
        key="nms_iou_threshold",
        label="NMS IoU Threshold",
        default=0.4,
        min_value=0.1,
        max_value=0.9,
        step=0.05,
        tooltip="Overlap threshold for suppressing duplicate face boxes.",
    ),
    BoolParam(
        key="keypoint_aware_nms",
        label="Keypoint-Aware NMS",
        default=True,
        tooltip="Keep overlapping/embracing faces whose 5-point landmarks are clearly separated.",
    ),
    BoolParam(
        key="auto_rotation",
        label="Auto Rotation (0/90/180/270°)",
        default=False,
        tooltip="Detect rotated or upside-down faces across 4 orientations.",
    ),
    IntParam(
        key="min_face_pixels",
        label="Min Face Size (px)",
        default=16,
        min_value=8,
        max_value=128,
        step=4,
        tooltip="Ignore tiny detections smaller than this minimum dimension.",
    ),
    BoolParam(
        key="large_face_pad_retry",
        label="Close-Up Portrait Retry",
        default=True,
        tooltip="Retry with 25% border padding when close-up portraits exceed stride-32 anchors.",
    ),
)
