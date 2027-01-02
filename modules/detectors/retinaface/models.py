"""Self-contained model asset declarations for the RetinaFace detector module."""

from __future__ import annotations

from app.engine.contracts import ModelAsset

DET_10G_ASSET = ModelAsset(
    id="det_10g",
    relative_path="det_10g.onnx",
    download_url=(
        "https://github.com/visomaster/visomaster-assets/releases/"
        "download/v0.1.0/det_10g.onnx"
    ),
    sha256="5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    license_note="InsightFace SCRFD/RetinaFace det_10g weights (non-commercial research).",
    # Hybrid legacy routing: classic TRT FP16 (512..640 dynamic profile) -> CUDA fallback.
    trt_allowed_precisions=("FP16", "FP32"),
    trt_default_precision="FP16",
    trt_default_opt_level=5,
    trt_is_dynamic=True,
    trt_profile_min_shapes="input.1:1x3x512x512",
    trt_profile_opt_shapes="input.1:1x3x640x640",
    trt_profile_max_shapes="input.1:1x3x640x640",
    trt_rtx_enabled=False,
)

MODULE_MODELS: tuple[ModelAsset, ...] = (DET_10G_ASSET,)
