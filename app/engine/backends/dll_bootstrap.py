"""Windows NVIDIA, CUDA, cuDNN, and TensorRT DLL search path bootstrap."""

from __future__ import annotations

import os
import site
import sys
import threading
from pathlib import Path
from typing import Any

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
# Retain os.add_dll_directory() handles so Python never removes them via GC.
_DLL_DIR_HANDLES: list[Any] = []


def register_windows_nvidia_dll_dirs() -> None:
    """Register NVIDIA/TensorRT site-packages DLL folders once per process on Windows."""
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

            set_sev = getattr(ort, "set_default_logger_severity", None)
            if callable(set_sev):
                set_sev(3)
            preload_fn = getattr(ort, "preload_dlls", None)
            if callable(preload_fn):
                preload_fn()
        except Exception:
            pass
