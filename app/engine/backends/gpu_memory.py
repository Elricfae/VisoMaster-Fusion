"""In-process NVML GPU memory reader and hardware capability helpers.

Querying NVML (``nvml.dll`` / ``libnvidia-ml.so.1``) directly via ``ctypes``
reports exact system-wide physical VRAM usage without initializing a CUDA
context or spawning ``nvidia-smi`` every tick.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import subprocess
import sys
import threading
from typing import Any

_NVML_SUCCESS = 0
_BYTES_PER_MIB = 1024 * 1024


class _NvmlMemoryV1(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


_NVML_MEMORY_V2_VERSION = ctypes.sizeof(_NvmlMemoryV2) | (2 << 24)
_NVIDIA_SMI_MISSING = False


def get_cuda_pci_bus_id(gpu_id: int) -> str | None:
    """Return the PCI bus ID (``dddd:bb:dd.0``) when CUDA is already initialized."""
    try:
        import torch

        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return None
        props = torch.cuda.get_device_properties(gpu_id)
        dom = getattr(props, "pci_domain_id", None)
        bus = getattr(props, "pci_bus_id", None)
        dev = getattr(props, "pci_device_id", None)
        if isinstance(dom, int) and isinstance(bus, int) and isinstance(dev, int):
            if dom > 0xFFFF:
                return f"{dom:08x}:{bus:02x}:{dev:02x}.0"
            return f"{dom:04x}:{bus:02x}:{dev:02x}.0"
    except Exception:
        pass
    return None


def resolve_cuda_visible_device_token(gpu_id: int) -> str | None:
    """Return the ``CUDA_VISIBLE_DEVICES`` entry for logical ``gpu_id``, if set."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return None
    tokens = [tok.strip() for tok in raw.split(",")]
    try:
        idx = int(gpu_id)
    except (TypeError, ValueError):
        return None
    if 0 <= idx < len(tokens) and tokens[idx]:
        return tokens[idx]
    return None


def _load_nvml_library() -> ctypes.CDLL | None:
    """Load the platform NVML shared library without third-party packages."""
    candidates: list[str]
    if os.name == "nt":
        candidates = [
            "nvml.dll",
            os.path.join(
                os.environ.get("SystemRoot", r"C:\Windows"),
                "System32",
                "nvml.dll",
            ),
            os.path.join(
                os.environ.get("ProgramFiles", r"C:\Program Files"),
                "NVIDIA Corporation",
                "NVSMI",
                "nvml.dll",
            ),
        ]
    elif sys.platform.startswith("linux"):
        candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
    else:
        return None

    for candidate in candidates:
        try:
            return ctypes.CDLL(candidate)
        except OSError:
            continue
    return None


def _get_symbol(lib: Any, *names: str) -> Any:
    for name in names:
        fn = getattr(lib, name, None)
        if fn is not None:
            return fn
    return None


class _NvmlMemoryReader:
    """Thread-safe lazy NVML reader with handle caching and clean shutdown."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lib: Any = None
        self._initialized = False
        self._unavailable = False
        self._atexit_registered = False
        self._handles: dict[tuple[int, str | None, str], ctypes.c_void_p] = {}

        self._nvml_init: Any = None
        self._nvml_shutdown: Any = None
        self._get_handle_by_index: Any = None
        self._get_handle_by_pci_bus_id: Any = None
        self._get_handle_by_uuid: Any = None
        self._get_memory_info_v2: Any = None
        self._get_memory_info_v1: Any = None
        self._get_name: Any = None

    def _bind_symbols(self, lib: Any) -> bool:
        nvml_init = _get_symbol(lib, "nvmlInit_v2", "nvmlInit")
        nvml_shutdown = _get_symbol(lib, "nvmlShutdown")
        get_by_index = _get_symbol(
            lib, "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex"
        )
        get_by_pci = _get_symbol(
            lib, "nvmlDeviceGetHandleByPciBusId_v2", "nvmlDeviceGetHandleByPciBusId"
        )
        get_by_uuid = _get_symbol(lib, "nvmlDeviceGetHandleByUUID")
        get_mem_v2 = _get_symbol(lib, "nvmlDeviceGetMemoryInfo_v2")
        get_mem_v1 = _get_symbol(lib, "nvmlDeviceGetMemoryInfo")
        get_name = _get_symbol(lib, "nvmlDeviceGetName")

        if (
            nvml_init is None
            or nvml_shutdown is None
            or get_by_index is None
            or (get_mem_v2 is None and get_mem_v1 is None)
        ):
            return False

        nvml_init.argtypes = []
        nvml_init.restype = ctypes.c_int

        nvml_shutdown.argtypes = []
        nvml_shutdown.restype = ctypes.c_int

        get_by_index.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        get_by_index.restype = ctypes.c_int

        if get_by_pci is not None:
            get_by_pci.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            get_by_pci.restype = ctypes.c_int

        if get_by_uuid is not None:
            get_by_uuid.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            get_by_uuid.restype = ctypes.c_int

        if get_mem_v2 is not None:
            get_mem_v2.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV2)]
            get_mem_v2.restype = ctypes.c_int

        if get_mem_v1 is not None:
            get_mem_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV1)]
            get_mem_v1.restype = ctypes.c_int

        if get_name is not None:
            get_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
            get_name.restype = ctypes.c_int

        self._nvml_init = nvml_init
        self._nvml_shutdown = nvml_shutdown
        self._get_handle_by_index = get_by_index
        self._get_handle_by_pci_bus_id = get_by_pci
        self._get_handle_by_uuid = get_by_uuid
        self._get_memory_info_v2 = get_mem_v2
        self._get_memory_info_v1 = get_mem_v1
        self._get_name = get_name
        return True

    def _ensure_initialized(self) -> bool:
        if self._initialized:
            return True
        if self._unavailable:
            return False

        lib = _load_nvml_library()
        if lib is None or not self._bind_symbols(lib):
            self._unavailable = True
            return False

        try:
            rc = int(self._nvml_init())
        except Exception:
            rc = -1

        if rc != _NVML_SUCCESS:
            self._unavailable = True
            return False

        self._lib = lib
        self._initialized = True
        if not self._atexit_registered:
            atexit.register(self.shutdown)
            self._atexit_registered = True
        return True

    def _resolve_handle(
        self, gpu_id: int, pci_bus_id: str | None
    ) -> ctypes.c_void_p | None:
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        cache_key = (int(gpu_id), pci_bus_id, cuda_visible)
        cached = self._handles.get(cache_key)
        if cached is not None:
            return cached

        handle = ctypes.c_void_p()

        if pci_bus_id and self._get_handle_by_pci_bus_id is not None:
            try:
                rc = int(
                    self._get_handle_by_pci_bus_id(
                        pci_bus_id.encode("ascii"), ctypes.byref(handle)
                    )
                )
                if rc == _NVML_SUCCESS and handle.value:
                    self._handles[cache_key] = handle
                    return handle
            except Exception:
                pass

        token = resolve_cuda_visible_device_token(gpu_id)
        if token is not None:
            if (
                token.startswith(("GPU-", "MIG-"))
                and self._get_handle_by_uuid is not None
            ):
                try:
                    rc = int(
                        self._get_handle_by_uuid(
                            token.encode("ascii"), ctypes.byref(handle)
                        )
                    )
                    if rc == _NVML_SUCCESS and handle.value:
                        self._handles[cache_key] = handle
                        return handle
                except Exception:
                    pass
            elif token.isdigit():
                try:
                    rc = int(
                        self._get_handle_by_index(int(token), ctypes.byref(handle))
                    )
                    if rc == _NVML_SUCCESS and handle.value:
                        self._handles[cache_key] = handle
                        return handle
                except Exception:
                    pass

        try:
            rc = int(self._get_handle_by_index(int(gpu_id), ctypes.byref(handle)))
            if rc == _NVML_SUCCESS and handle.value:
                self._handles[cache_key] = handle
                return handle
        except Exception:
            pass

        return None

    def _read_handle_memory(self, handle: ctypes.c_void_p) -> tuple[int, int] | None:
        if self._get_memory_info_v2 is not None:
            try:
                mem_v2 = _NvmlMemoryV2()
                mem_v2.version = _NVML_MEMORY_V2_VERSION
                rc = int(self._get_memory_info_v2(handle, ctypes.byref(mem_v2)))
                if rc == _NVML_SUCCESS and mem_v2.total > 0:
                    total_mb = int(mem_v2.total) // _BYTES_PER_MIB
                    used_mb = int(mem_v2.used) // _BYTES_PER_MIB
                    return used_mb, total_mb
            except Exception:
                pass

        if self._get_memory_info_v1 is not None:
            try:
                mem_v1 = _NvmlMemoryV1()
                rc = int(self._get_memory_info_v1(handle, ctypes.byref(mem_v1)))
                if rc == _NVML_SUCCESS and mem_v1.total > 0:
                    total_mb = int(mem_v1.total) // _BYTES_PER_MIB
                    used_mb = int(mem_v1.used) // _BYTES_PER_MIB
                    return used_mb, total_mb
            except Exception:
                pass

        return None

    def query(
        self, gpu_id: int, pci_bus_id: str | None = None
    ) -> tuple[int, int] | None:
        """Return ``(used_MiB, total_MiB)`` or ``None`` if NVML is unavailable."""
        with self._lock:
            if not self._ensure_initialized():
                return None

            for attempt in range(2):
                handle = self._resolve_handle(gpu_id, pci_bus_id)
                if handle is None:
                    return None
                result = self._read_handle_memory(handle)
                if result is not None:
                    return result
                self._handles.clear()
                if attempt == 0:
                    continue
            return None

    def device_name(self, gpu_id: int, pci_bus_id: str | None = None) -> str | None:
        """Return the NVIDIA GPU product name via NVML without initializing CUDA."""
        with self._lock:
            if not self._ensure_initialized() or self._get_name is None:
                return None
            handle = self._resolve_handle(gpu_id, pci_bus_id)
            if handle is None:
                return None
            buf = ctypes.create_string_buffer(128)
            try:
                rc = int(self._get_name(handle, buf, len(buf)))
                if rc == _NVML_SUCCESS:
                    return buf.value.decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            return None

    def shutdown(self) -> None:
        with self._lock:
            self._handles.clear()
            if self._initialized and self._nvml_shutdown is not None:
                try:
                    self._nvml_shutdown()
                except Exception:
                    pass
            self._initialized = False


_NVML_READER = _NvmlMemoryReader()


def query_nvml_gpu_memory(
    gpu_id: int = 0, pci_bus_id: str | None = None
) -> tuple[int, int] | None:
    """Query system-wide physical GPU VRAM ``(used_MiB, total_MiB)`` via NVML."""
    return _NVML_READER.query(gpu_id, pci_bus_id=pci_bus_id)


def _query_nvidia_smi_memory(gpu_id: int) -> tuple[int, int] | None:
    """Bounded subprocess fallback when NVML DLL is unavailable."""
    global _NVIDIA_SMI_MISSING
    if _NVIDIA_SMI_MISSING or sys.platform == "darwin":
        return None
    try:
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={int(gpu_id)}",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
            creationflags=flags,
        )
        if proc.returncode != 0:
            return None
        line = proc.stdout.strip().splitlines()[0]
        used_str, total_str = [part.strip() for part in line.split(",", 1)]
        return int(float(used_str)), int(float(total_str))
    except FileNotFoundError:
        _NVIDIA_SMI_MISSING = True
        return None
    except Exception:
        return None


def _query_unified_memory_mb() -> tuple[int, int]:
    """Return ``(used_MiB, total_MiB)`` system memory on macOS unified memory."""
    try:
        import psutil

        mem = psutil.virtual_memory()
        return int(mem.total - mem.available) // _BYTES_PER_MIB, int(
            mem.total
        ) // _BYTES_PER_MIB
    except Exception:
        return 0, 0


def query_gpu_memory_mb(gpu_id: int = 0) -> tuple[int, int]:
    """Return ``(used_MiB, total_MiB)`` without lazily initializing CUDA.

    Fallback order:
      1. In-process NVML (exact physical VRAM on Windows/Linux).
      2. Bounded ``nvidia-smi`` query if NVML could not be loaded.
      3. ``torch.cuda.mem_get_info`` (only when CUDA is already initialized).
      4. macOS unified memory via ``psutil``.
    """
    if sys.platform == "darwin":
        return _query_unified_memory_mb()

    pci_bus_id = get_cuda_pci_bus_id(gpu_id)
    nvml_result = _NVML_READER.query(gpu_id, pci_bus_id=pci_bus_id)
    if nvml_result is not None:
        return nvml_result

    smi_result = _query_nvidia_smi_memory(gpu_id)
    if smi_result is not None:
        return smi_result

    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            free_bytes, total_bytes = torch.cuda.mem_get_info(gpu_id)
            used_mb = int(total_bytes - free_bytes) // _BYTES_PER_MIB
            total_mb = int(total_bytes) // _BYTES_PER_MIB
            return max(0, used_mb), max(0, total_mb)
    except Exception:
        pass

    return 0, 0


def query_torch_vram_mb(gpu_id: int = 0) -> tuple[int, int]:
    """Return ``(allocated_MiB, reserved_MiB)`` for PyTorch's CUDA allocator.

    Returns ``(0, 0)`` without initializing CUDA when CUDA is inactive.
    """
    try:
        import torch

        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            return 0, 0
        allocated = int(torch.cuda.memory_allocated(gpu_id)) // _BYTES_PER_MIB
        reserved = int(torch.cuda.memory_reserved(gpu_id)) // _BYTES_PER_MIB
        return allocated, reserved
    except Exception:
        return 0, 0


def get_gpu_device_name(gpu_id: int = 0) -> str:
    """Return a display name for ``gpu_id`` without triggering CUDA initialization."""
    if sys.platform == "darwin":
        return "Apple Unified Memory"

    pci_bus_id = get_cuda_pci_bus_id(gpu_id)
    name = _NVML_READER.device_name(gpu_id, pci_bus_id=pci_bus_id)
    if name:
        return name

    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return str(torch.cuda.get_device_name(gpu_id))
    except Exception:
        pass

    return f"GPU {gpu_id}"


def supports_trt_bf16(gpu_id: int = 0) -> bool:
    """Return ``True`` when ``gpu_id`` is NVIDIA Ampere or newer (sm_80+)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, _minor = torch.cuda.get_device_capability(gpu_id)
        return int(major) >= 8
    except Exception:
        return False
