"""Declarative specification and parameter schema for Inswapper ArcFace (w600k_r50)."""

from __future__ import annotations

from app.engine.contracts import ChoiceParam, ModuleSpec, ParamSpec

from .models import MODULE_MODELS

MODULE_SPEC = ModuleSpec(
    id="inswapper-arcface",
    name="Inswapper ArcFace (w600k_r50)",
    category="Recognition",
    scope="global",
    requires=("frame", "faces", "landmarks_5"),
    provides=("embeddings",),
    supported_backends=(
        "trt_rtx",
        "tensorrt",
        "onnx_cuda",
        "onnx_coreml",
        "onnx_cpu",
    ),
    assets=MODULE_MODELS,
    version="1.0.0",
)

MODULE_PARAMS: tuple[ParamSpec, ...] = (
    ChoiceParam(
        key="alignment_mode",
        label="Alignment Mode",
        default="Auto",
        choices=("Auto", "Opal", "Optimal"),
        tooltip=(
            "Auto uses frontal arcface112 normally and switches to 5-template "
            "yaw alignment above 45 deg to prevent side-profile embedding flips."
        ),
    ),
)
