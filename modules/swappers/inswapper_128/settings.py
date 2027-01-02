"""Declarative specification and parameter schema for Inswapper 128."""

from __future__ import annotations

from app.engine.contracts import (
    BoolParam,
    ChoiceParam,
    FloatParam,
    ModuleSpec,
    ParamSpec,
)

from .models import MODULE_MODELS

MODULE_SPEC = ModuleSpec(
    id="inswapper-128",
    name="Inswapper 128",
    category="Swapping",
    scope="person",
    requires=("frame", "faces", "landmarks_5", "embeddings"),
    provides=("swapped_face", "face_mask"),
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
    ChoiceParam(
        key="swap_resolution",
        label="Swap Resolution",
        default="Auto",
        choices=("Auto", "128", "256", "384", "512"),
        tooltip=(
            "Auto chooses 128–512 based on face scale in frame; higher resolutions "
            "use sub-pixel tiling (2x2, 3x3, 4x4) for sharper detail."
        ),
    ),
    ChoiceParam(
        key="alignment_interpolation",
        label="Alignment Interpolation",
        default="bilinear",
        choices=("bilinear", "bicubic"),
        tooltip="Interpolation mode used when warping the 512x512 aligned face crop.",
    ),
    FloatParam(
        key="swap_strength",
        label="Swap Strength",
        default=1.0,
        min_value=0.0,
        max_value=5.0,
        step=0.25,
        tooltip="0.0–1.0 blends swapped and target faces; >1.0 runs iterative multi-pass refinement.",
    ),
    BoolParam(
        key="strength_mode_2",
        label="Strength Mode 2 (Drift + Color Lock)",
        default=False,
        tooltip="Apply sub-pixel drift correction and masked LAB AdaIN between multi-pass iterations (>1.0 strength).",
    ),
    FloatParam(
        key="pre_swap_sharpness",
        label="Pre-Swap Sharpness",
        default=1.0,
        min_value=0.0,
        max_value=2.0,
        step=0.05,
        tooltip="Adjust aligned face sharpness before running Inswapper (1.0 = neutral).",
    ),
    BoolParam(
        key="likeness_enabled",
        label="Face Likeness",
        default=False,
        tooltip="Interpolate or extrapolate identity latent relative to target face.",
    ),
    FloatParam(
        key="likeness_factor",
        label="Likeness Factor",
        default=0.0,
        min_value=-1.0,
        max_value=3.0,
        step=0.05,
        visible_when=("likeness_enabled", True),
        tooltip="Negative moves toward target face; positive exaggerates source identity.",
    ),
    FloatParam(
        key="likeness_strength",
        label="Likeness Overdrive",
        default=1.0,
        min_value=0.5,
        max_value=1.5,
        step=0.05,
        visible_when=("likeness_enabled", True),
        tooltip="Scale identity latent norm energy (1.0 = neutral).",
    ),
    FloatParam(
        key="border_feather",
        label="Border Feather",
        default=0.15,
        min_value=0.00,
        max_value=0.35,
        step=0.01,
        tooltip="Soft inward edge feathering for the default swap blending mask.",
    ),
    BoolParam(
        key="border_mask_advanced",
        label="Custom 4-Edge Border Mask",
        default=False,
        tooltip="Enable independent top, bottom, left, and right border fade sliders.",
    ),
    FloatParam(
        key="border_top",
        label="Border Top (%)",
        default=10.0,
        min_value=0.0,
        max_value=45.0,
        step=1.0,
        decimals=1,
        visible_when=("border_mask_advanced", True),
    ),
    FloatParam(
        key="border_bottom",
        label="Border Bottom (%)",
        default=10.0,
        min_value=0.0,
        max_value=45.0,
        step=1.0,
        decimals=1,
        visible_when=("border_mask_advanced", True),
    ),
    FloatParam(
        key="border_left",
        label="Border Left (%)",
        default=10.0,
        min_value=0.0,
        max_value=45.0,
        step=1.0,
        decimals=1,
        visible_when=("border_mask_advanced", True),
    ),
    FloatParam(
        key="border_right",
        label="Border Right (%)",
        default=10.0,
        min_value=0.0,
        max_value=45.0,
        step=1.0,
        decimals=1,
        visible_when=("border_mask_advanced", True),
    ),
    FloatParam(
        key="border_blur",
        label="Border Blur (%)",
        default=10.0,
        min_value=0.0,
        max_value=45.0,
        step=1.0,
        decimals=1,
        visible_when=("border_mask_advanced", True),
    ),
)
