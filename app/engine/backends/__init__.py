"""Modular inference backend package (CPU, CUDA + IOBinding, TensorRT, TensorRT-RTX, CoreML)."""

from __future__ import annotations

from app.engine.backends.asset_loader import (
    AssetStatus,
    download_asset,
    inspect_asset,
    verify_sha256,
)
from app.engine.backends.cuda_sync import (
    blocking_stream_sync,
    clear_pinned_staging_buffers,
    copy_many_to_cpu,
    copy_to_cpu,
    download_frame_to_cpu,
    download_hwc_tensor_to_cpu,
    upload_frame_to_gpu,
)
from app.engine.backends.devices import (
    GpuDeviceInfo,
    clamp_gpu_id,
    list_available_gpus,
    list_selectable_providers,
)
from app.engine.backends.gpu_memory import (
    get_gpu_device_name,
    query_gpu_memory_mb,
    query_torch_vram_mb,
    supports_trt_bf16,
)
from app.engine.backends.iobinding import (
    OnnxSessionHandle,
    dispose_session_handle,
    get_session_io_names,
    ort_inference_gate,
    request_ort_arena_shrink,
    run_onnx_batched_slices_gpu,
    run_onnx_gpu_inputs_to_cpu,
    run_onnx_numpy,
    run_onnx_torch_cuda,
    safe_empty_cuda_cache,
)
from app.engine.backends.runtime import PROVIDER_PRIORITY, BackendRuntime

__all__ = [
    "AssetStatus",
    "BackendRuntime",
    "GpuDeviceInfo",
    "OnnxSessionHandle",
    "PROVIDER_PRIORITY",
    "blocking_stream_sync",
    "clamp_gpu_id",
    "clear_pinned_staging_buffers",
    "copy_many_to_cpu",
    "copy_to_cpu",
    "dispose_session_handle",
    "download_asset",
    "download_frame_to_cpu",
    "download_hwc_tensor_to_cpu",
    "get_gpu_device_name",
    "get_session_io_names",
    "inspect_asset",
    "list_available_gpus",
    "list_selectable_providers",
    "ort_inference_gate",
    "query_gpu_memory_mb",
    "query_torch_vram_mb",
    "request_ort_arena_shrink",
    "run_onnx_batched_slices_gpu",
    "run_onnx_gpu_inputs_to_cpu",
    "run_onnx_numpy",
    "run_onnx_torch_cuda",
    "safe_empty_cuda_cache",
    "supports_trt_bf16",
    "upload_frame_to_gpu",
    "verify_sha256",
]
