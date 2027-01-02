"""Self-contained model asset declarations for Inswapper 128."""

from __future__ import annotations

from app.engine.contracts import ModelAsset

INSWAPPER_128_ASSET = ModelAsset(
    id="inswapper_128",
    relative_path="inswapper_128.fp16.onnx",
    download_url=(
        "https://github.com/visomaster/visomaster-assets/releases/"
        "download/v0.1.0/inswapper_128.fp16.onnx"
    ),
    sha256="6d51a9278a1f650cffefc18ba53f38bf2769bf4bbff89267822cf72945f8a38b",
    license_note="InsightFace Inswapper 128 weights (non-commercial research).",
    # Classic TRT FP16 produces NaN/corruption on Inswapper128 -> BF16 (sm_80+) / FP32 only;
    # TensorRT-RTX runs the native FP16 graph cleanly with CUDA Graph grouped launches.
    trt_allowed_precisions=("BF16", "FP32"),
    trt_default_precision="BF16",
    trt_default_opt_level=5,
    trt_grouped_launch=True,
    trt_rtx_enabled=True,
    trt_rtx_precision="FP16",
    trt_rtx_grouped_launch=True,
)

MODULE_MODELS: tuple[ModelAsset, ...] = (INSWAPPER_128_ASSET,)
