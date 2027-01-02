"""Self-contained model asset declarations for Inswapper ArcFace (w600k_r50)."""

from __future__ import annotations

from app.engine.contracts import ModelAsset

W600K_R50_ASSET = ModelAsset(
    id="w600k_r50",
    relative_path="w600k_r50.onnx",
    download_url=(
        "https://github.com/visomaster/visomaster-assets/releases/"
        "download/v0.1.0/w600k_r50.onnx"
    ),
    sha256="4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    license_note="InsightFace WebFace600K ResNet-50 ArcFace recognizer (non-commercial research).",
    # Hybrid legacy routing: classic TRT FP16 + CUDA Graph -> CUDA fallback.
    trt_allowed_precisions=("FP16", "BF16", "FP32"),
    trt_default_precision="FP16",
    trt_default_opt_level=5,
    trt_profile_min_shapes="input.1:1x3x112x112",
    trt_profile_opt_shapes="input.1:1x3x112x112",
    trt_profile_max_shapes="input.1:1x3x112x112",
    trt_grouped_launch=True,
    trt_rtx_enabled=False,
    trt_rtx_fixed_dims=(("None", 1),),
)

MODULE_MODELS: tuple[ModelAsset, ...] = (W600K_R50_ASSET,)
