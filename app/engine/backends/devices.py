"""Cross-platform GPU device enumeration, safe ordinal clamping, and provider filtering."""

from __future__ import annotations

import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass

from app.engine.backends.dll_bootstrap import register_windows_nvidia_dll_dirs

_GPU_CACHE_LOCK = threading.Lock()
_GPU_CACHE: list[GpuDeviceInfo] | None = None


@dataclass(frozen=True)
class GpuDeviceInfo:
    """One selectable compute device displayed in the Settings GPU dropdown."""

    device_id: int
    name: str
    vram_gb: float | None
    backend: str
    label: str


def list_available_gpus() -> list[GpuDeviceInfo]:
    """Enumerate available GPU devices once per process (falling back cleanly to CPU)."""
    global _GPU_CACHE
    with _GPU_CACHE_LOCK:
        if _GPU_CACHE is not None:
            return list(_GPU_CACHE)

    register_windows_nvidia_dll_dirs()
    devices: list[GpuDeviceInfo] = []

    try:
        import torch

        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                vram_gb = props.total_memory / float(1024**3)
                devices.append(
                    GpuDeviceInfo(
                        device_id=idx,
                        name=str(props.name),
                        vram_gb=vram_gb,
                        backend="cuda",
                        label=f"GPU {idx}: {props.name} ({vram_gb:.1f} GB)",
                    )
                )
        elif (
            sys.platform == "darwin"
            and getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            devices.append(
                GpuDeviceInfo(
                    device_id=0,
                    name="Apple Silicon GPU",
                    vram_gb=None,
                    backend="mps",
                    label="GPU 0: Apple Silicon (MPS / CoreML)",
                )
            )
    except Exception:
        pass

    if not devices:
        devices.append(
            GpuDeviceInfo(
                device_id=0,
                name="CPU",
                vram_gb=None,
                backend="cpu",
                label="CPU Only (No GPU detected)",
            )
        )

    with _GPU_CACHE_LOCK:
        _GPU_CACHE = devices
    return list(devices)


def clamp_gpu_id(gpu_id: int) -> int:
    """Clamp ``gpu_id`` into the valid range of available CUDA GPUs (or ``0``)."""
    cuda_gpus = [dev for dev in list_available_gpus() if dev.backend == "cuda"]
    if not cuda_gpus:
        return 0
    return max(0, min(len(cuda_gpus) - 1, int(gpu_id)))


def list_selectable_providers(
    available_backends: Sequence[str],
) -> list[tuple[str, str]]:
    """Return ``(label, provider_key)`` options genuinely supported on this host."""
    available = set(available_backends)
    options: list[tuple[str, str]] = [("Auto (Fastest Available)", "auto")]

    if "trt_rtx" in available:
        options.append(("TensorRT-RTX", "trt_rtx"))
    if "tensorrt" in available:
        options.append(("TensorRT", "tensorrt"))
    if "onnx_cuda" in available or "torch_cuda" in available:
        options.append(("CUDA", "cuda"))
    if sys.platform == "darwin" and (
        "onnx_coreml" in available or "torch_mps" in available
    ):
        options.append(("CoreML (macOS)", "coreml"))

    options.append(("CPU Only", "cpu"))
    return options
