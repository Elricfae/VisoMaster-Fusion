"""Cross-platform inference backend detection, DLL bootstrap, and session creation.

Registers Windows NVIDIA/TensorRT DLL folders cleanly before ONNX Runtime loads,
supports user-selectable execution providers (defaulting to CUDA on NVIDIA hosts
for fast startup), and degrades gracefully to CoreML/MPS/CPU on macOS and Linux.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import site
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.core.models import AppSettings
from app.core.paths import get_model_assets_dir

logger = logging.getLogger(__name__)

# Ordered from fastest hardware-accelerated provider down to universal CPU fallback.
PROVIDER_PRIORITY: tuple[str, ...] = (
    "trt_rtx",
    "tensorrt",
    "onnx_cuda",
    "torch_cuda",
    "onnx_coreml",
    "torch_mps",
    "onnx_cpu",
    "torch_cpu",
)

# Maps normalized backend keys onto ONNX Runtime provider identifiers.
_ONNX_PROVIDER_MAP: dict[str, str] = {
    "trt_rtx": "NvTensorRTRTXExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "onnx_cuda": "CUDAExecutionProvider",
    "onnx_coreml": "CoreMLExecutionProvider",
    "onnx_cpu": "CPUExecutionProvider",
}

# Relative site-packages subdirectories containing CUDA / cuDNN / TensorRT DLLs on Windows.
_WINDOWS_DLL_SUBDIRS: tuple[str, ...] = (
    "tensorrt_libs",
    "nvidia/cudnn/bin",
    "nvidia/cublas/bin",
    "nvidia/cuda_nvrtc/bin",
    "nvidia/cuda_runtime/bin",
    "nvidia/cufft/bin",
    "nvidia/curand/bin",
    "nvidia/cusolver/bin",
    "nvidia/cusparse/bin",
    "torch/lib",
)

_BOOTSTRAP_LOCK = threading.Lock()
_DLL_DIRS_REGISTERED = False
_TRT_RTX_REGISTERED = False
# Retain os.add_dll_directory() handles so Python never removes them via GC.
_DLL_DIR_HANDLES: list[Any] = []


def _register_windows_nvidia_dll_dirs() -> None:
    """Register NVIDIA/TensorRT site-packages DLL folders once on Windows."""
    global _DLL_DIRS_REGISTERED
    if sys.platform != "win32":
        return
    with _BOOTSTRAP_LOCK:
        if _DLL_DIRS_REGISTERED:
            return
        _DLL_DIRS_REGISTERED = True

        candidate_roots: list[Path] = []
        try:
            for site_path in site.getsitepackages():
                candidate_roots.append(Path(site_path))
        except Exception:
            pass
        venv_site = Path(sys.prefix) / "Lib" / "site-packages"
        if venv_site not in candidate_roots:
            candidate_roots.append(venv_site)

        existing_path_entries = set(os.environ.get("PATH", "").split(os.pathsep))
        prepended_entries: list[str] = []

        for root_dir in candidate_roots:
            if not root_dir.is_dir():
                continue
            for rel_subdir in _WINDOWS_DLL_SUBDIRS:
                dll_dir = root_dir / rel_subdir
                if not dll_dir.is_dir():
                    continue
                dll_dir_text = str(dll_dir)
                try:
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(dll_dir_text))
                except OSError:
                    pass
                if dll_dir_text not in existing_path_entries:
                    prepended_entries.append(dll_dir_text)
                    existing_path_entries.add(dll_dir_text)

        if prepended_entries:
            os.environ["PATH"] = os.pathsep.join(
                [*prepended_entries, os.environ.get("PATH", "")]
            )

        try:
            import onnxruntime as ort

            preload_fn = getattr(ort, "preload_dlls", None)
            if callable(preload_fn):
                preload_fn()
        except Exception:
            pass


def _register_trt_rtx_plugin_if_needed() -> bool:
    """Lazily register the optional TensorRT-RTX ONNX Runtime plugin once per process."""
    global _TRT_RTX_REGISTERED
    with _BOOTSTRAP_LOCK:
        if _TRT_RTX_REGISTERED:
            return True
        try:
            if importlib.util.find_spec("onnxruntime_ep_nv_tensorrt_rtx") is None:
                return False
            import onnxruntime as ort
            import onnxruntime_ep_nv_tensorrt_rtx as trt_rtx_plugin

            register_fn = getattr(ort, "register_execution_provider_library", None)
            if not callable(register_fn):
                return False
            register_fn(
                "NvTensorRTRTXExecutionProvider", trt_rtx_plugin.get_library_path()
            )
            _TRT_RTX_REGISTERED = True
            return True
        except Exception as exc:
            logger.warning("Could not register TensorRT-RTX plugin: %s", exc)
            return False


class BackendRuntime:
    """Selects execution providers, resolves model asset paths, and manages VRAM."""

    VALID_PREFERENCES: tuple[str, ...] = (
        "cuda",
        "auto",
        "trt_rtx",
        "tensorrt",
        "coreml",
        "cpu",
    )

    def __init__(
        self,
        gpu_id: int = 0,
        model_assets_dir: Path | None = None,
        preferred_provider: str = "cuda",
        intra_op_threads: int = 0,
        inter_op_threads: int = 0,
    ) -> None:
        self.gpu_id = int(gpu_id)
        self.intra_op_threads = max(0, int(intra_op_threads))
        self.inter_op_threads = max(0, int(inter_op_threads))
        self.model_assets_dir = (
            Path(model_assets_dir)
            if model_assets_dir is not None
            else get_model_assets_dir()
        )
        self._preferred_provider = (
            preferred_provider
            if preferred_provider in self.VALID_PREFERENCES
            else "cuda"
        )
        self._available_backends: tuple[str, ...] | None = None

    def apply_settings(self, app_settings: AppSettings) -> None:
        """Apply updated provider, GPU ID, and ONNX Runtime thread limits live."""
        self.gpu_id = max(0, int(app_settings.gpu_id))
        self.intra_op_threads = max(0, int(app_settings.ort_intra_op_threads))
        self.inter_op_threads = max(0, int(app_settings.ort_inter_op_threads))
        self.set_preferred_provider(app_settings.execution_provider)

    @property
    def preferred_provider(self) -> str:
        """Return the active execution provider preference name."""
        return self._preferred_provider

    def set_preferred_provider(self, provider_name: str) -> None:
        """Update execution provider preference and reset cached provider probe."""
        if provider_name not in self.VALID_PREFERENCES:
            raise ValueError(f"Unsupported execution provider: {provider_name!r}")
        self._preferred_provider = provider_name
        self._available_backends = None

    def detect_available_backends(self) -> tuple[str, ...]:
        """Probe installed runtimes once and return available backends in priority order."""
        if self._available_backends is not None:
            return self._available_backends

        _register_windows_nvidia_dll_dirs()
        detected: set[str] = set()

        try:
            import onnxruntime as ort

            ort_providers = set(ort.get_available_providers())
            for backend_key, ort_provider_name in _ONNX_PROVIDER_MAP.items():
                if ort_provider_name in ort_providers:
                    detected.add(backend_key)
            if importlib.util.find_spec("onnxruntime_ep_nv_tensorrt_rtx") is not None:
                detected.add("trt_rtx")
        except ImportError:
            logger.warning("onnxruntime is not installed; ONNX backends unavailable.")
        except Exception as exc:
            logger.warning("Failed to probe onnxruntime providers: %s", exc)

        try:
            import torch

            detected.add("torch_cpu")
            if torch.cuda.is_available():
                detected.add("torch_cuda")
            elif (
                getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()
            ):
                detected.add("torch_mps")
        except ImportError:
            logger.warning("torch is not installed; PyTorch backends unavailable.")
        except Exception as exc:
            logger.warning("Failed to probe torch backends: %s", exc)

        self._available_backends = tuple(
            backend for backend in PROVIDER_PRIORITY if backend in detected
        )
        return self._available_backends

    def select_backend(self, supported_backends: Sequence[str]) -> str | None:
        """Pick the highest-priority available backend allowed by preference and module."""
        available = self.detect_available_backends()
        ordered_candidates = self._ordered_backends_for_preference(available)
        supported_set = set(supported_backends)
        for candidate in ordered_candidates:
            if candidate in supported_set:
                return candidate
        return None

    def _ordered_backends_for_preference(self, available: tuple[str, ...]) -> list[str]:
        """Filter and order detected backends according to ``self._preferred_provider``."""
        pref = self._preferred_provider
        priority: tuple[str, ...]
        if pref == "cpu":
            return [b for b in ("onnx_cpu", "torch_cpu") if b in available]
        if pref == "cuda":
            # Prioritize CUDA directly so TensorRT DLL probing / engine builds stay opt-in.
            priority = (
                "onnx_cuda",
                "torch_cuda",
                "onnx_coreml",
                "torch_mps",
                "onnx_cpu",
                "torch_cpu",
            )
            return [b for b in priority if b in available]
        if pref == "trt_rtx":
            priority = ("trt_rtx", "onnx_cuda", "torch_cuda", "onnx_cpu", "torch_cpu")
            return [b for b in priority if b in available]
        if pref == "tensorrt":
            priority = ("tensorrt", "onnx_cuda", "torch_cuda", "onnx_cpu", "torch_cpu")
            return [b for b in priority if b in available]
        if pref == "coreml":
            priority = ("onnx_coreml", "torch_mps", "onnx_cpu", "torch_cpu")
            return [b for b in priority if b in available]
        return list(available)

    def resolve_asset_path(self, relative_path: str) -> Path:
        """Resolve a weight file path relative to ``model_assets/``."""
        return self.model_assets_dir / relative_path

    def create_onnx_session(
        self, model_path: Path, supported_backends: Sequence[str]
    ) -> Any:
        """Create an ONNX Runtime ``InferenceSession`` honoring provider preference."""
        _register_windows_nvidia_dll_dirs()
        import onnxruntime as ort

        session_options = ort.SessionOptions()
        session_options.log_severity_level = 3
        if self.intra_op_threads > 0:
            session_options.intra_op_num_threads = self.intra_op_threads
        if self.inter_op_threads > 0:
            session_options.inter_op_num_threads = self.inter_op_threads

        available = self.detect_available_backends()
        ordered_backends = self._ordered_backends_for_preference(available)
        provider_chain: list[str | tuple[str, dict[str, Any]]] = []

        for backend_key in ordered_backends:
            if backend_key not in supported_backends:
                continue
            if backend_key == "trt_rtx" and not _register_trt_rtx_plugin_if_needed():
                continue
            ort_name = _ONNX_PROVIDER_MAP.get(backend_key)
            if ort_name is None:
                continue
            if ort_name in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
                provider_chain.append((ort_name, {"device_id": self.gpu_id}))
            else:
                provider_chain.append(ort_name)

        if "CPUExecutionProvider" not in [
            item if isinstance(item, str) else item[0] for item in provider_chain
        ]:
            provider_chain.append("CPUExecutionProvider")

        try:
            return ort.InferenceSession(
                str(model_path),
                sess_options=session_options,
                providers=provider_chain,
            )
        except Exception as exc:
            logger.warning(
                "Accelerated ONNX session failed for %s (%s); falling back to CPU.",
                model_path.name,
                exc,
            )
            return ort.InferenceSession(
                str(model_path),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )

    def clear_gpu_cache(self) -> None:
        """Release cached CUDA memory blocks back to the driver when CUDA is present."""
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
