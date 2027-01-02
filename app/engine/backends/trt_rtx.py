"""TensorRT-RTX ONNX Runtime execution provider loader, CUDA Graph wrapper, and cache manager.

Stores per-model compiled caches under ``root/RT-Engines/RTX/<model_key>/``,
enforces the Ampere+ (``sm_80+``) hardware guard, attaches a dedicated CUDA
stream with async EP mode, enables CUDA Graph grouped launches for whitelisted
fixed-shape models, and uses pinned non-spinning readbacks for non-grouped runs.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import logging
import os
import re
import threading
import weakref
from collections.abc import Callable, Mapping
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

from app.core.console import log_info, log_warn
from app.core.events import EventBus
from app.core.paths import get_rtx_engine_dir
from app.engine.backends import cuda_sync, grouped_launch
from app.engine.backends.gpu_memory import supports_trt_bf16
from app.engine.backends.iobinding import ort_inference_gate
from app.engine.contracts import ModelAsset

logger = logging.getLogger(__name__)

EP_NAME = "NvTensorRTRTXExecutionProvider"
_FP16_COPY_PATTERN = re.compile(r"fp16_\d+_\d+\.onnx$")

_REGISTER_LOCK = threading.Lock()
_REGISTERED = False

_OUTPUT_TYPES: dict[str, tuple[str, str]] = {
    "tensor(float)": ("float32", "float32"),
    "tensor(float16)": ("float16", "float16"),
    "tensor(int64)": ("int64", "int64"),
    "tensor(int32)": ("int32", "int32"),
}


def is_installed() -> bool:
    """Return ``True`` if the TensorRT-RTX ORT plugin package and API are available."""
    try:
        if importlib.util.find_spec("onnxruntime_ep_nv_tensorrt_rtx") is None:
            return False
        import onnxruntime as ort
    except (ImportError, ValueError):
        return False
    return hasattr(ort, "register_execution_provider_library")


def register_plugin() -> bool:
    """Register the TensorRT-RTX execution provider DLL once per process."""
    global _REGISTERED
    with _REGISTER_LOCK:
        if _REGISTERED:
            return True
        try:
            if not is_installed():
                return False
            import onnxruntime as ort
            import onnxruntime_ep_nv_tensorrt_rtx as plugin

            ort.register_execution_provider_library(EP_NAME, plugin.get_library_path())
            _REGISTERED = True
            return True
        except Exception as exc:
            log_warn("TRT-RTX", f"Could not register TensorRT-RTX plugin: {exc}")
            return False


def _cuda_luid(gpu_id: int) -> str | None:
    """Return the Windows CUDA LUID string formatted identically to ONNX Runtime."""
    if os.name != "nt":
        return None
    device, mask = ctypes.c_int(), ctypes.c_uint()
    luid = ctypes.create_string_buffer(8)
    try:
        driver = ctypes.WinDLL("nvcuda.dll")
        if (
            driver.cuInit(0)
            or driver.cuDeviceGet(ctypes.byref(device), gpu_id)
            or driver.cuDeviceGetLuid(luid, ctypes.byref(mask), device)
        ):
            return None
    except (OSError, AttributeError):
        return None
    return str(int.from_bytes(luid.raw, "little"))


def _cuda_gpus() -> list[dict[str, str | None]]:
    """Collect CUDA LUID / PCI bus ID metadata for each visible PyTorch CUDA GPU."""
    import torch

    gpus: list[dict[str, str | None]] = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        gpus.append({"LUID": _cuda_luid(idx), "pci_bus_id": pci})
    return gpus


def _match_device(
    devices: list[Any], gpus: list[dict[str, str | None]], gpu_id: int
) -> Any:
    """Match ``gpu_id`` to its corresponding TensorRT-RTX EP device descriptor."""
    if 0 <= gpu_id < len(gpus):
        if len(devices) == len(gpus) == 1:
            return devices[0]
        for key, value in gpus[gpu_id].items():
            found = [d for d in devices if d.device.metadata.get(key) == value]
            twins = [gpu for gpu in gpus if gpu[key] == value]
            if value is not None and len(found) == len(twins) == 1:
                return found[0]
    raise RuntimeError(
        f"TensorRT-RTX does not support GPU {gpu_id} or could not uniquely match it."
    )


def get_rtx_device(gpu_id: int) -> Any:
    """Locate the ORT EP device for ``NvTensorRTRTXExecutionProvider`` on ``gpu_id``."""
    import onnxruntime as ort

    if not hasattr(ort, "get_ep_devices"):
        return None
    devices = [d for d in ort.get_ep_devices() if d.ep_name == EP_NAME]
    if not devices:
        raise RuntimeError("No TensorRT-RTX execution provider devices reported.")
    return _match_device(devices, _cuda_gpus(), gpu_id)


@lru_cache(maxsize=8)
def can_use(gpu_id: int) -> bool:
    """Return ``True`` when TensorRT-RTX loads cleanly on an Ampere+ (sm_80+) GPU."""
    try:
        if not is_installed():
            return False
        if not supports_trt_bf16(gpu_id):
            return False
        if not register_plugin():
            return False
        import onnxruntime as ort

        if hasattr(ort, "get_ep_devices"):
            get_rtx_device(gpu_id)
        return True
    except Exception as exc:
        log_warn("TRT-RTX", f"Unavailable on GPU {gpu_id}: {exc}")
        return False


def needs_cache_build(cache_dir: Path) -> bool:
    """Return ``True`` until TensorRT-RTX has written its runtime cache file."""
    try:
        return not any(entry.name.startswith(EP_NAME) for entry in cache_dir.iterdir())
    except OSError:
        return True


def _is_mostly_fp16(model_path: Path) -> bool:
    """Inspect ONNX initializers (without loading external data) for FP16 weights."""
    try:
        import onnx

        model = onnx.load(str(model_path), load_external_data=False)
        fp16_bytes = 0
        fp32_bytes = 0
        for init in model.graph.initializer:
            elem_count = 1
            for dim in init.dims:
                elem_count *= max(1, int(dim))
            if init.data_type == onnx.TensorProto.FLOAT16:
                fp16_bytes += elem_count * 2
            elif init.data_type == onnx.TensorProto.FLOAT:
                fp32_bytes += elem_count * 4
        return fp16_bytes > fp32_bytes
    except Exception:
        return False


def _prepare_model_for_rtx(
    model_path: Path, cache_dir: Path, precision: str
) -> Path:
    """Return an FP16-converted cached copy if needed, or ``model_path`` directly."""
    if precision.strip().upper() != "FP16":
        return model_path
    if _is_mostly_fp16(model_path):
        return model_path

    stat = model_path.stat()
    copy_path = cache_dir / f"fp16_{stat.st_size}_{int(stat.st_mtime)}.onnx"
    if copy_path.is_file():
        return copy_path

    try:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16

        log_info("TRT-RTX", f"Converting {model_path.name} to FP16 for TRT-RTX cache...")
        model = onnx.load(str(model_path))
        converted = convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=["Resize", "GridSample", "Range", "CumSum"],
        )
        tmp_path = (
            cache_dir / f"{copy_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            onnx.save(converted, str(tmp_path))
            os.replace(tmp_path, copy_path)
        finally:
            with contextlib.suppress(OSError):
                if tmp_path.exists():
                    tmp_path.unlink()

        for sibling in cache_dir.iterdir():
            if sibling != copy_path and _FP16_COPY_PATTERN.fullmatch(sibling.name):
                with contextlib.suppress(OSError):
                    sibling.unlink()
        return copy_path
    except Exception as exc:
        log_warn(
            "TRT-RTX",
            f"FP16 conversion skipped for {model_path.name} ({exc}); using original ONNX.",
        )
        return model_path


def _rtx_profile_options(model_path: Path, asset: ModelAsset) -> dict[str, str]:
    """Translate ``trt_profile_*`` asset fields into ``nv_profile_*`` for dynamic inputs."""
    raw = {
        "nv_profile_min_shapes": asset.trt_profile_min_shapes,
        "nv_profile_opt_shapes": asset.trt_profile_opt_shapes,
        "nv_profile_max_shapes": asset.trt_profile_max_shapes,
    }
    raw = {k: v for k, v in raw.items() if v}
    if not raw:
        return {}

    dynamic_inputs: set[str] | None = None
    try:
        import onnx

        graph = onnx.load(str(model_path), load_external_data=False).graph
        dynamic_inputs = {
            inp.name
            for inp in graph.input
            if any(
                not d.HasField("dim_value") or d.dim_value <= 0
                for d in inp.type.tensor_type.shape.dim
            )
        }
    except Exception:
        dynamic_inputs = None

    translated: dict[str, str] = {}
    for dst_key, spec_str in raw.items():
        if dynamic_inputs is None:
            translated[dst_key] = spec_str
            continue
        kept = [
            entry
            for entry in spec_str.split(",")
            if ":" in entry and entry.split(":", 1)[0].strip() in dynamic_inputs
        ]
        if kept:
            translated[dst_key] = ",".join(kept)
    return translated


def _own_output_memory(session: Any, gpu_id: int) -> Any:
    """Wrap ``session.io_binding`` so fixed outputs allocate private Torch CUDA buffers."""
    try:
        import numpy as np
        import onnxruntime as ort
        import torch

        if not torch.cuda.is_available():
            return session
    except Exception:
        return session

    fixed: dict[str, tuple[tuple[int, ...], str, str]] = {
        output.name: (tuple(output.shape), *_OUTPUT_TYPES[output.type])
        for output in session.get_outputs()
        if output.type in _OUTPUT_TYPES
        and all(isinstance(size, int) and size > 0 for size in output.shape)
    }

    class _OwnedBinding(ort.IOBinding):  # type: ignore[misc]
        def __init__(self, bound_session: Any) -> None:
            super().__init__(bound_session)
            self._buffers: dict[str, Any] = {}

        def bind_output(
            self,
            name: str,
            device_type: str = "cpu",
            device_id: int = 0,
            element_type: Any = None,
            shape: Any = None,
            buffer_ptr: Any = None,
        ) -> None:
            if buffer_ptr is None and device_type == "cuda" and name in fixed:
                fixed_shape, torch_dtype_name, numpy_dtype_name = fixed[name]
                buf = torch.empty(
                    fixed_shape,
                    dtype=getattr(torch, torch_dtype_name),
                    device=f"cuda:{gpu_id}",
                )
                self._buffers[name] = buf
                element_type = getattr(np, numpy_dtype_name)
                shape = fixed_shape
                buffer_ptr = int(buf.data_ptr())
            else:
                self._buffers[name] = None
            super().bind_output(
                name, device_type, device_id, element_type, shape, buffer_ptr
            )

        def clear_binding_outputs(self) -> None:
            super().clear_binding_outputs()
            self._buffers.clear()

        def copy_outputs_to_cpu(self) -> list[Any]:
            buffers = list(self._buffers.values())
            if not buffers or any(buf is None for buf in buffers):
                return list(super().copy_outputs_to_cpu())
            return [cuda_sync.copy_to_cpu(buf).numpy() for buf in buffers]

    session_ref = weakref.ref(session)
    session.io_binding = lambda: _OwnedBinding(session_ref())
    return session


def create_trt_rtx_session(
    model_path: Path,
    asset: ModelAsset,
    gpu_id: int,
    *,
    configure_options: Callable[[Any, bool], None],
    cuda_options: Mapping[str, Any],
    event_bus: EventBus | None = None,
) -> tuple[Any, Any, bool]:
    """Create a TensorRT-RTX session cached under ``RT-Engines/RTX/``.

    Returns ``(session, ort_stream, uses_cuda_graph)``.
    """
    import onnxruntime as ort

    if not register_plugin():
        raise RuntimeError("TensorRT-RTX execution provider plugin is not registered.")

    cache_dir = get_rtx_engine_dir(asset.cache_key)
    building_cache = needs_cache_build(cache_dir)
    if building_cache:
        log_info(
            "TRT-RTX",
            f"Building TRT-RTX runtime cache for {asset.cache_key} ({asset.trt_rtx_precision})...",
        )
        if event_bus is not None:
            event_bus.emit(
                "engine.rtx_prepare_started",
                {"model_id": asset.cache_key, "model_name": model_path.name},
            )

    ort_stream: Any = None
    stream_handle: str | None = None
    try:
        ort_stream = grouped_launch.own_stream(gpu_id)
        stream_handle = str(int(ort_stream.cuda_stream))
    except Exception as exc:
        log_warn("TRT-RTX", f"Could not allocate dedicated stream for {asset.cache_key}: {exc}")
        ort_stream = None
        stream_handle = None

    try:
        effective_model_path = _prepare_model_for_rtx(
            model_path, cache_dir, asset.trt_rtx_precision
        )
        grouped = bool(asset.trt_rtx_grouped_launch) and stream_handle is not None

        base_ep_options: dict[str, str] = {
            "nv_runtime_cache_path": str(cache_dir),
            "enable_cuda_graph": "1" if grouped else "0",
            "nv_persistent_context_memory": "1",
        }
        base_ep_options.update(_rtx_profile_options(effective_model_path, asset))

        cuda_str_opts = {key: str(val) for key, val in cuda_options.items()}
        if stream_handle is not None:
            base_ep_options["user_compute_stream"] = stream_handle
            cuda_str_opts["user_compute_stream"] = stream_handle

        device = get_rtx_device(gpu_id) if hasattr(ort, "get_ep_devices") else None

        def _open_session(with_graph: bool) -> Any:
            ep_options = dict(base_ep_options)
            ep_options["enable_cuda_graph"] = "1" if with_graph else "0"
            sess_opts = ort.SessionOptions()
            configure_options(sess_opts, stream_handle is not None)
            for dim_name, dim_value in asset.trt_rtx_fixed_dims:
                sess_opts.add_free_dimension_override_by_name(dim_name, int(dim_value))

            if (
                device is not None
                and hasattr(sess_opts, "add_provider_for_devices")
                and hasattr(sess_opts, "add_provider")
            ):
                sess_opts.add_provider_for_devices([device], ep_options)
                sess_opts.add_provider("CUDAExecutionProvider", cuda_str_opts)
                sess = ort.InferenceSession(
                    str(effective_model_path), sess_options=sess_opts
                )
            else:
                sess = ort.InferenceSession(
                    str(effective_model_path),
                    sess_options=sess_opts,
                    providers=[
                        (EP_NAME, ep_options),
                        ("CUDAExecutionProvider", dict(cuda_options)),
                        "CPUExecutionProvider",
                    ],
                )
            if EP_NAME not in sess.get_providers():
                raise RuntimeError(
                    f"TensorRT-RTX did not activate for {asset.cache_key}; "
                    f"active providers: {sess.get_providers()}"
                )
            return sess

        if grouped and stream_handle is not None:
            try:
                grouped_sess = grouped_launch.group_launches(
                    _open_session(with_graph=True),
                    gpu_id,
                    int(stream_handle),
                    alone=partial(ort_inference_gate, exclusive=True),
                    open_plain=lambda: _open_session(with_graph=False),
                )
                return grouped_sess, ort_stream, True
            except Exception as exc:
                log_warn(
                    "TRT-RTX",
                    f"{asset.cache_key} CUDA Graph capture failed ({exc}); "
                    "retrying without CUDA Graph.",
                )

        plain_sess = _own_output_memory(_open_session(with_graph=False), gpu_id)
        return plain_sess, ort_stream, False
    finally:
        if building_cache and event_bus is not None:
            event_bus.emit(
                "engine.rtx_prepare_finished",
                {"model_id": asset.cache_key, "model_name": model_path.name},
            )
